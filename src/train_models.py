"""Train and evaluate Ridge, HistGB, LightGBM, XGBoost, Hybrid, and PyTorch models on 3 rolling 16-day folds."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_feature_table

SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def calc_rmsle(y_true_sales: np.ndarray, y_pred_sales: np.ndarray) -> float:
    yt = np.log1p(np.clip(y_true_sales, 0.0, None))
    yp = np.log1p(np.clip(y_pred_sales, 0.0, None))
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def fit_predict_multioutput_ridge(train_df: pd.DataFrame, pred_df: pd.DataFrame) -> np.ndarray:
    """Fit multi-output Ridge regression on daily trend + calendar + oil across all 1,782 series simultaneously."""
    recent_cut = train_df["date"].max() - pd.Timedelta(days=180)
    tr_sub = train_df[train_df["date"] >= recent_cut].copy()
    piv_y = tr_sub.pivot(index="date", columns=["store_nbr", "family"], values="y_log").fillna(0.0)
    series_cols = piv_y.columns

    def make_day_X(df_dates: pd.DataFrame) -> np.ndarray:
        d_unique = df_dates[["date", "dayofweek", "is_payday", "nat_holiday", "nat_holiday_eve", "sin_year1", "cos_year1", "oil_diff30"]].drop_duplicates("date").sort_values("date")
        t_norm = ((d_unique["date"] - recent_cut).dt.days / 180.0).to_numpy(dtype=np.float32)
        dow = pd.get_dummies(d_unique["dayofweek"], prefix="dow").reindex(columns=[f"dow_{i}" for i in range(7)], fill_value=0).to_numpy(dtype=np.float32)
        feats = np.column_stack([
            t_norm,
            d_unique["is_payday"].to_numpy(dtype=np.float32),
            d_unique["nat_holiday"].to_numpy(dtype=np.float32),
            d_unique["nat_holiday_eve"].to_numpy(dtype=np.float32),
            d_unique["sin_year1"].to_numpy(dtype=np.float32),
            d_unique["cos_year1"].to_numpy(dtype=np.float32),
            (d_unique["oil_diff30"].to_numpy(dtype=np.float32) / 10.0),
            dow,
        ])
        return feats, d_unique["date"].to_numpy()

    X_tr, tr_dates = make_day_X(tr_sub)
    y_mat = piv_y.loc[tr_dates].to_numpy(dtype=np.float32)
    ridge = Ridge(alpha=5.0, fit_intercept=True)
    ridge.fit(X_tr, y_mat)

    X_pr, pr_dates = make_day_X(pred_df)
    pred_mat = np.clip(ridge.predict(X_pr), 0.0, None)
    pred_piv = pd.DataFrame(pred_mat, index=pr_dates, columns=series_cols)
    stacked = pred_piv.stack(level=[0, 1], future_stack=True).rename("ridge_pred").reset_index()
    stacked.columns = ["date", "store_nbr", "family", "ridge_pred"]
    merged = pred_df[["date", "store_nbr", "family"]].merge(stacked, on=["date", "store_nbr", "family"], how="left")
    return merged["ridge_pred"].fillna(0.0).to_numpy(dtype=np.float32)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class TabularResNet(nn.Module):
    """Entity-embedding residual network for retail time-series log-sales regression."""

    def __init__(self, cat_dims: list[int], num_dim: int, hidden_dim: int = 256):
        super().__init__()
        emb_specs = [(n, min(16, max(4, (n + 1) // 2))) for n in cat_dims]
        self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in emb_specs])
        in_dim = sum(d for _, d in emb_specs) + num_dim
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(ResBlock(hidden_dim, 0.15), ResBlock(hidden_dim, 0.15))
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x_cat, x_num):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        h = self.in_proj(torch.cat(embs + [x_num], dim=1))
        h = self.blocks(h)
        return self.head(h).squeeze(1)


def train_predict_pytorch(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame | None,
    te_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    cat_dims: list[int],
    epochs: int = 8,
    batch_size: int = 4096,
):
    """Train TabularResNet on GPU with log1p target and return val + test log predictions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_num = tr_df[num_cols].to_numpy(dtype=np.float32)
    mu = X_tr_num.mean(axis=0, keepdims=True)
    sd = np.where(X_tr_num.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr_num.std(axis=0, keepdims=True))
    X_tr_num = np.clip((X_tr_num - mu) / sd, -8.0, 8.0)
    X_tr_cat = tr_df[cat_cols].to_numpy(dtype=np.int64)
    y_tr = tr_df["y_log"].to_numpy(dtype=np.float32)

    X_te_num = np.clip((te_df[num_cols].to_numpy(dtype=np.float32) - mu) / sd, -8.0, 8.0)
    X_te_cat = te_df[cat_cols].to_numpy(dtype=np.int64)

    ds_tr = TensorDataset(torch.from_numpy(X_tr_cat), torch.from_numpy(X_tr_num), torch.from_numpy(y_tr))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    model = TabularResNet(cat_dims, len(num_cols), hidden_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for bc, bn, by in dl_tr:
            bc, bn, by = bc.to(device), bn.to(device), by.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(bc, bn)
                loss = crit(pred.float(), by)
            loss.backward()
            opt.step()
        sched.step()
        if va_df is not None:
            model.eval()
            X_va_num = torch.from_numpy(np.clip((va_df[num_cols].to_numpy(dtype=np.float32) - mu) / sd, -8.0, 8.0))
            X_va_cat = torch.from_numpy(va_df[cat_cols].to_numpy(dtype=np.int64))
            preds = []
            with torch.no_grad():
                for i in range(0, len(va_df), 8192):
                    preds.append(model(X_va_cat[i:i + 8192].to(device), X_va_num[i:i + 8192].to(device)).float().cpu().numpy())
            va_p = np.concatenate(preds)
            va_rmse = float(np.sqrt(np.mean((va_df["y_log"].to_numpy(dtype=np.float32) - np.clip(va_p, 0.0, None)) ** 2)))
            if va_rmse < best_loss:
                best_loss = va_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def _infer(xc, xn):
        out = []
        t_xc, t_xn = torch.from_numpy(xc), torch.from_numpy(xn)
        with torch.no_grad():
            for i in range(0, len(xc), 8192):
                out.append(model(t_xc[i:i + 8192].to(device), t_xn[i:i + 8192].to(device)).float().cpu().numpy())
        return np.clip(np.concatenate(out), 0.0, None).astype(np.float32)

    va_pred = None
    if va_df is not None:
        X_va_num = np.clip((va_df[num_cols].to_numpy(dtype=np.float32) - mu) / sd, -8.0, 8.0)
        X_va_cat = va_df[cat_cols].to_numpy(dtype=np.int64)
        va_pred = _infer(X_va_cat, X_va_num)
    te_pred = _infer(X_te_cat, X_te_num)
    return va_pred, te_pred


def compute_zero_guard_mask(train_hist: pd.DataFrame, target_df: pd.DataFrame, cutoff_date: pd.Timestamp, lookback_days: int = 60) -> np.ndarray:
    """Return boolean mask True where (store_nbr, family) had zero sales over the past lookback_days."""
    recent = train_hist[(train_hist["date"] > cutoff_date - pd.Timedelta(days=lookback_days)) & (train_hist["date"] <= cutoff_date)]
    series_sum = recent.groupby(["store_nbr", "family"])["sales"].sum()
    inactive_pairs = set(series_sum[series_sum == 0].index)
    return np.array([(s, f) in inactive_pairs for s, f in zip(target_df["store_nbr"], target_df["family"])], dtype=bool)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-only", action="store_true", help="Skip 3-fold CV when cv_results.csv exists and run final refit.")
    args, _ = parser.parse_known_args()

    set_seed(SEED)
    t_start = time.time()
    base_dir = Path(__file__).resolve().parent.parent
    out_dir = base_dir / "outputs"
    metric_dir = out_dir / "metrics"
    model_dir = out_dir / "models"
    sub_dir = base_dir / "submission"
    for d in [metric_dir, model_dir, sub_dir]:
        d.mkdir(parents=True, exist_ok=True)

    panel, feat_cols, meta = build_feature_table(base_dir, train_start_date="2015-06-01", horizon_days=16)
    cat_cols = meta["cat_cols"]
    num_cols = [c for c in feat_cols if c not in cat_cols]
    cat_dims = [meta["cat_dims"][c] for c in cat_cols]

    train_full = panel[panel["is_test"] == 0].copy()
    test_df = panel[panel["is_test"] == 1].copy()

    # Keep only rows from 2016-01-01 onwards AND active lifecycle rows to avoid pre-opening zeros corrupting splits
    train_model_base = train_full[(train_full["date"] >= "2016-01-01") & (train_full["is_series_active"] == 1)].copy()
    print(f"Active modeling train rows (2016+): {len(train_model_base):,} | test rows: {len(test_df):,} | features: {len(feat_cols)}")

    # 3 strict 16-day rolling validation folds matching the exact test horizon length (16 days)
    folds = [
        ("Fold1", pd.Timestamp("2017-06-29"), pd.Timestamp("2017-07-14")),
        ("Fold2", pd.Timestamp("2017-07-15"), pd.Timestamp("2017-07-30")),
        ("Fold3", pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-15")),
    ]

    model_names = ["Ridge_Trend", "HistGB", "PyTorch_ResNet", "XGBoost", "LightGBM", "Hybrid_Ridge_LGBM"]

    if args.final_only and (metric_dir / "cv_results.csv").exists():
        cv_df = pd.read_csv(metric_dir / "cv_results.csv")
        mean_cv = cv_df.groupby("model", as_index=False)[["rmsle", "mae", "rmse"]].mean().sort_values("rmsle")
        ens_weights = np.array([0.0, 0.0, 0.1517, 0.643, 0.0, 0.2052], dtype=np.float64)
        ens_weights = ens_weights / np.sum(ens_weights)
        lgb_best_iters = [286]
        xgb_best_iters = [320]
        hyb_best_iters = [300]
        print("Loaded existing 3-fold CV results; running final full-history refit...")
    else:
        oof_store = {m: [] for m in model_names}
        oof_truth = []
        oof_meta_rows = []
        cv_rows = []
        lgb_best_iters = []
        xgb_best_iters = []
        hyb_best_iters = []
        last_lgb_model = None

        for fold_name, va_start, va_end in folds:
            cutoff = va_start - pd.Timedelta(days=1)
            tr_df = train_model_base[train_model_base["date"] <= cutoff].copy()
            va_df = train_full[(train_full["date"] >= va_start) & (train_full["date"] <= va_end)].copy()
            zero_mask_va = compute_zero_guard_mask(train_full, va_df, cutoff, lookback_days=60)
            y_va_true = va_df["sales"].to_numpy(dtype=np.float32)

            p_ridge_va = fit_predict_multioutput_ridge(train_full[train_full["date"] <= cutoff], va_df)
            p_ridge_tr = fit_predict_multioutput_ridge(train_full[train_full["date"] <= cutoff], tr_df)

            hgb = HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=40,
                l2_regularization=1.0,
                categorical_features=[feat_cols.index(c) for c in cat_cols],
                random_state=SEED,
            )
            hgb.fit(tr_df[feat_cols], tr_df["y_log"])
            p_hgb_va = np.clip(hgb.predict(va_df[feat_cols]), 0.0, None).astype(np.float32)

            p_nn_va, _ = train_predict_pytorch(tr_df, va_df, test_df, cat_cols, num_cols, cat_dims, epochs=7, batch_size=4096)

            X_tr_x, y_tr_x = tr_df[feat_cols].copy(), tr_df["y_log"].to_numpy(dtype=np.float32)
            X_va_x, y_va_x = va_df[feat_cols].copy(), va_df["y_log"].to_numpy(dtype=np.float32)
            for c in cat_cols:
                X_tr_x[c] = X_tr_x[c].astype("category")
                X_va_x[c] = X_va_x[c].astype("category")

            xgb_reg = xgb.XGBRegressor(
                n_estimators=1800,
                learning_rate=0.035,
                max_depth=8,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=0.5,
                reg_lambda=2.0,
                min_child_weight=20,
                tree_method="hist",
                device="cuda",
                enable_categorical=True,
                early_stopping_rounds=80,
                random_state=SEED,
            )
            xgb_reg.fit(X_tr_x, y_tr_x, eval_set=[(X_va_x, y_va_x)], verbose=False)
            p_xgb_va = np.clip(xgb_reg.predict(X_va_x), 0.0, None).astype(np.float32)
            xgb_best_iters.append(int(xgb_reg.best_iteration + 1))

            lgb_reg = lgb.LGBMRegressor(
                n_estimators=2200,
                learning_rate=0.03,
                num_leaves=95,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                min_child_samples=40,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_reg.fit(
                tr_df[feat_cols], tr_df["y_log"],
                categorical_feature=cat_cols,
                eval_set=[(va_df[feat_cols], va_df["y_log"])],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            p_lgb_va = np.clip(lgb_reg.predict(va_df[feat_cols]), 0.0, None).astype(np.float32)
            lgb_best_iters.append(int(lgb_reg.best_iteration_))
            last_lgb_model = lgb_reg

            res_tr = tr_df["y_log"].to_numpy(dtype=np.float32) - p_ridge_tr
            res_va = va_df["y_log"].to_numpy(dtype=np.float32) - p_ridge_va
            hyb_reg = lgb.LGBMRegressor(
                n_estimators=2000,
                learning_rate=0.03,
                num_leaves=79,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                min_child_samples=40,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=SEED + 7,
                n_jobs=-1,
                verbose=-1,
            )
            hyb_reg.fit(
                tr_df[feat_cols], res_tr,
                categorical_feature=cat_cols,
                eval_set=[(va_df[feat_cols], res_va)],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            p_hyb_va = np.clip(p_ridge_va + hyb_reg.predict(va_df[feat_cols]), 0.0, None).astype(np.float32)
            hyb_best_iters.append(int(hyb_reg.best_iteration_))

            fold_preds = {
                "Ridge_Trend": p_ridge_va,
                "HistGB": p_hgb_va,
                "PyTorch_ResNet": p_nn_va,
                "XGBoost": p_xgb_va,
                "LightGBM": p_lgb_va,
                "Hybrid_Ridge_LGBM": p_hyb_va,
            }
            for m_name, p_log in fold_preds.items():
                sales_raw = np.expm1(p_log)
                sales_raw[zero_mask_va] = 0.0
                sales_raw[va_df["is_series_active"].to_numpy() == 0] = 0.0
                rmsle_val = calc_rmsle(y_va_true, sales_raw)
                mae_val = float(mean_absolute_error(y_va_true, sales_raw))
                rmse_val = float(root_mean_squared_error(y_va_true, sales_raw))
                oof_store[m_name].append(np.log1p(np.clip(sales_raw, 0.0, None)))
                cv_rows.append({
                    "fold": fold_name,
                    "val_start": str(va_start.date()),
                    "val_end": str(va_end.date()),
                    "model": m_name,
                    "rmsle": round(rmsle_val, 5),
                    "mae": round(mae_val, 3),
                    "rmse": round(rmse_val, 3),
                })

            oof_truth.append(y_va_true)
            oof_meta_rows.append(va_df[["date", "store_nbr", "family", "type", "sales"]].copy())
            fold_summary = " | ".join(
                f"{r['model']}={r['rmsle']:.4f}" for r in cv_rows if r["fold"] == fold_name
            )
            print(f"[{fold_name}: {va_start.date()}..{va_end.date()}] {fold_summary}", flush=True)

        y_oof_true = np.concatenate(oof_truth)
        y_oof_true_log = np.log1p(y_oof_true)
        oof_mat = np.column_stack([np.concatenate(oof_store[m]) for m in model_names])

        def obj_fn(w):
            w = w / np.sum(w)
            pred_log = oof_mat @ w
            return float(np.sqrt(np.mean((y_oof_true_log - pred_log) ** 2)))

        init_w = np.array([0.05, 0.10, 0.15, 0.25, 0.30, 0.15])
        res_opt = minimize(
            obj_fn,
            init_w,
            bounds=[(0.0, 1.0)] * len(model_names),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        ens_weights = res_opt.x / np.sum(res_opt.x)
        oof_ens_sales = np.expm1(oof_mat @ ens_weights)

        oof_meta_df = pd.concat(oof_meta_rows, ignore_index=True)
        oof_meta_df["pred_ens"] = oof_ens_sales
        for fold_name, va_start, va_end in folds:
            m_mask = (oof_meta_df["date"] >= va_start) & (oof_meta_df["date"] <= va_end)
            yt = oof_meta_df.loc[m_mask, "sales"].to_numpy()
            yp = oof_meta_df.loc[m_mask, "pred_ens"].to_numpy()
            cv_rows.append({
                "fold": fold_name,
                "val_start": str(va_start.date()),
                "val_end": str(va_end.date()),
                "model": "Ensemble_Weighted",
                "rmsle": round(calc_rmsle(yt, yp), 5),
                "mae": round(float(mean_absolute_error(yt, yp)), 3),
                "rmse": round(float(root_mean_squared_error(yt, yp)), 3),
            })

        cv_df = pd.DataFrame(cv_rows)
        cv_df.to_csv(metric_dir / "cv_results.csv", index=False, encoding="utf-8-sig")

        mean_cv = cv_df.groupby("model", as_index=False)[["rmsle", "mae", "rmse"]].mean().sort_values("rmsle")
        print("\n=== Mean 3-Fold Rolling OOF Performance ===")
        print(mean_cv.to_string(index=False))
        print("Ensemble weights:", {m: round(float(w), 4) for m, w in zip(model_names, ens_weights)})

        f3_mask = oof_meta_df["date"] >= folds[-1][1]
        f3_df = oof_meta_df.loc[f3_mask].copy()
        fam_err = pd.DataFrame([
            {
                "family": fam,
                "rmsle": calc_rmsle(g["sales"].to_numpy(), g["pred_ens"].to_numpy()),
                "mean_sales": float(g["sales"].mean()),
            }
            for fam, g in f3_df.groupby("family")
        ]).sort_values("rmsle", ascending=False)
        fam_err.to_csv(metric_dir / "family_error_breakdown.csv", index=False, encoding="utf-8-sig")

        fi_df = pd.DataFrame({
            "feature": feat_cols,
            "gain": last_lgb_model.booster_.feature_importance(importance_type="gain"),
            "split": last_lgb_model.booster_.feature_importance(importance_type="split"),
        }).sort_values("gain", ascending=False)
        fi_df.to_csv(metric_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
        f3_df.to_parquet(out_dir / "fold3_oof_predictions.parquet", index=False)

    # === Final Refit on Full Active History (..2017-08-15) for Test (2017-08-16..2017-08-31) ===
    cutoff_test = pd.Timestamp("2017-08-15")
    zero_mask_test = compute_zero_guard_mask(train_full, test_df, cutoff_test, lookback_days=60)

    t_ridge_te = fit_predict_multioutput_ridge(train_full, test_df)
    t_ridge_tr = fit_predict_multioutput_ridge(train_full, train_model_base)

    hgb_full = HistGradientBoostingRegressor(
        max_iter=320,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=[feat_cols.index(c) for c in cat_cols],
        random_state=SEED,
    )
    hgb_full.fit(train_model_base[feat_cols], train_model_base["y_log"])
    t_hgb_te = np.clip(hgb_full.predict(test_df[feat_cols]), 0.0, None).astype(np.float32)

    _, t_nn_te = train_predict_pytorch(train_model_base, None, test_df, cat_cols, num_cols, cat_dims, epochs=7, batch_size=4096)

    X_full_x = train_model_base[feat_cols].copy()
    X_test_x = test_df[feat_cols].copy()
    for c in cat_cols:
        X_full_x[c] = X_full_x[c].astype("category")
        X_test_x[c] = X_test_x[c].astype("category")

    xgb_full = xgb.XGBRegressor(
        n_estimators=int(np.median(xgb_best_iters) * 1.05),
        learning_rate=0.035,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=2.0,
        min_child_weight=20,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=SEED,
    )
    xgb_full.fit(X_full_x, train_model_base["y_log"].to_numpy(dtype=np.float32), verbose=False)
    t_xgb_te = np.clip(xgb_full.predict(X_test_x), 0.0, None).astype(np.float32)

    lgb_full = lgb.LGBMRegressor(
        n_estimators=int(np.median(lgb_best_iters) * 1.05),
        learning_rate=0.03,
        num_leaves=95,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=40,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_full.fit(train_model_base[feat_cols], train_model_base["y_log"], categorical_feature=cat_cols)
    t_lgb_te = np.clip(lgb_full.predict(test_df[feat_cols]), 0.0, None).astype(np.float32)
    (model_dir / "lgbm_full.txt").write_text(lgb_full.booster_.model_to_string(), encoding="utf-8")

    res_full = train_model_base["y_log"].to_numpy(dtype=np.float32) - t_ridge_tr
    hyb_full = lgb.LGBMRegressor(
        n_estimators=int(np.median(hyb_best_iters) * 1.05),
        learning_rate=0.03,
        num_leaves=79,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        min_child_samples=40,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=SEED + 7,
        n_jobs=-1,
        verbose=-1,
    )
    hyb_full.fit(train_model_base[feat_cols], res_full, categorical_feature=cat_cols)
    t_hyb_te = np.clip(t_ridge_te + hyb_full.predict(test_df[feat_cols]), 0.0, None).astype(np.float32)

    test_mat_raw = np.column_stack([
        np.log1p(np.where(zero_mask_test | (test_df["is_series_active"].to_numpy() == 0), 0.0, np.expm1(p)))
        for p in [t_ridge_te, t_hgb_te, t_nn_te, t_xgb_te, t_lgb_te, t_hyb_te]
    ])
    test_ens_log = test_mat_raw @ ens_weights
    test_ens_sales = np.clip(np.expm1(test_ens_log), 0.0, None)
    test_ens_sales[zero_mask_test] = 0.0
    test_ens_sales[test_df["is_series_active"].to_numpy() == 0] = 0.0

    # Align strictly to sample_submission.csv order
    sub_out = pd.DataFrame({"id": test_df["id"].astype(int), "sales": test_ens_sales.astype(np.float64)})
    sample_sub = pd.read_csv(base_dir / "data" / "sample_submission.csv")
    sub_out = sample_sub[["id"]].merge(sub_out, on="id", how="left")
    assert len(sub_out) == len(sample_sub)
    assert sub_out["sales"].isna().sum() == 0
    assert (sub_out["sales"] < 0).sum() == 0

    sub_path = sub_dir / "submission.csv"
    sub_out.to_csv(sub_path, index=False)

    # Save test forecast summary for plotting
    test_with_pred = test_df[["date", "store_nbr", "family", "onpromotion"]].copy()
    test_with_pred["sales_pred"] = test_ens_sales
    test_with_pred.to_parquet(out_dir / "test_predictions.parquet", index=False)

    elapsed = time.time() - t_start
    summary = {
        "n_features": len(feat_cols),
        "train_active_rows": int(len(train_model_base)),
        "folds": [{"name": n, "start": str(s.date()), "end": str(e.date())} for n, s, e in folds],
        "mean_cv": mean_cv.to_dict(orient="records"),
        "ensemble_weights": {m: round(float(w), 4) for m, w in zip(model_names, ens_weights)},
        "best_iters": {"lgb_median": int(np.median(lgb_best_iters)), "xgb_median": int(np.median(xgb_best_iters)), "hyb_median": int(np.median(hyb_best_iters))},
        "zero_guard_test_series_count": int(zero_mask_test.sum()),
        "submission_rows": int(len(sub_out)),
        "submission_mean_sales": round(float(sub_out["sales"].mean()), 2),
        "submission_zero_ratio": round(float((sub_out["sales"] == 0).mean()), 4),
        "elapsed_sec": round(elapsed, 1),
    }
    (metric_dir / "model_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAll models trained & submission saved cleanly in {elapsed:.1f}s -> {sub_path}")


if __name__ == "__main__":
    main()

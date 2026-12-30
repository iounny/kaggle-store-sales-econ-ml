"""Generate model comparison, feature importance, error breakdown, and forecast trajectory figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_result_figures(base_dir: Path):
    """Build publication-quality evaluation and economic interpretability figures."""
    out_dir = base_dir / "outputs"
    fig_dir = out_dir / "figures"
    metric_dir = out_dir / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cv_df = pd.read_csv(metric_dir / "cv_results.csv")
    fi_df = pd.read_csv(metric_dir / "feature_importance.csv")
    fam_err = pd.read_csv(metric_dir / "family_error_breakdown.csv")
    msum = json.loads((metric_dir / "model_summary.json").read_text(encoding="utf-8"))
    f3_df = pd.read_parquet(out_dir / "fold3_oof_predictions.parquet")
    f3_df["date"] = pd.to_datetime(f3_df["date"])
    test_pred = pd.read_parquet(out_dir / "test_predictions.parquet")
    test_pred["date"] = pd.to_datetime(test_pred["date"])

    # Figure 5: 3-Fold Rolling CV Model Comparison + Ensemble Weights
    mean_cv = cv_df.groupby("model", as_index=False)[["rmsle", "mae"]].mean().sort_values("rmsle")
    fold_piv = cv_df.pivot(index="model", columns="fold", values="rmsle").loc[mean_cv["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
    y_pos = np.arange(len(mean_cv))
    h = 0.22
    for idx, (col, clr) in enumerate([("Fold1", "#7FB3D5"), ("Fold2", "#2980B9"), ("Fold3", "#1B4F72")]):
        axes[0].barh(y_pos + (idx - 1) * h, fold_piv[col].values, height=h, color=clr, label=col)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(mean_cv["model"], fontsize=9.5, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.34, 0.57)
    axes[0].set_xlabel("验证 RMSLE（越低越好）")
    axes[0].set_title("3 折滚动 16 天时间窗口验证精度横向对比")
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="x", ls="--", alpha=0.35)
    for idx, (m_val, row_m) in enumerate(zip(mean_cv["rmsle"], mean_cv["model"])):
        axes[0].text(fold_piv.loc[row_m].max() + 0.004, idx, f"Mean: {m_val:.4f}", va="center", fontsize=8.8, color="#C0392B", fontweight="bold")

    weights = {k: v for k, v in msum["ensemble_weights"].items() if v > 0.001}
    w_labels = [f"{k}\n({v * 100:.1f}%)" for k, v in weights.items()]
    w_vals = list(weights.values())
    w_colors = ["#1F618D", "#D35400", "#27AE60", "#8E44AD"][: len(w_vals)]
    axes[1].pie(w_vals, labels=w_labels, colors=w_colors, startangle=140, wedgeprops=dict(width=0.45, edgecolor="white"))
    axes[1].set_title("多范式 NNLS 集成最优融合权重\n(集成 RMSLE = 0.3903)")
    fig.suptitle("图 5　7 种模型架构滚动验证 RMSLE 对比与多范式集成权重配置", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_model_cv_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 6: Top-18 Gain Feature Importance + Economic Domain Share
    top_fi = fi_df.head(18).copy()
    name_map = {
        "y_dow_mean_6w": "近6周同星期均销量 (y_dow_mean_6w)",
        "y_rmean_7_s16": "滞后16天起7日均销量 (y_rmean_7_s16)",
        "y_rmean_14_s16": "滞后16天起14日均销量 (y_rmean_14_s16)",
        "y_dow_mean_4w": "近4周同星期均销量 (y_dow_mean_4w)",
        "y_ewm_005_s16": "长周期指数平滑 (y_ewm_005_s16)",
        "y_ewm_015_s16": "短周期指数平滑 (y_ewm_015_s16)",
        "y_rmean_30_s16": "滞后16天起30日均销量 (y_rmean_30_s16)",
        "is_newyear_closed": "元旦停业日标记 (is_newyear_closed)",
        "y_rmean_90_s16": "滞后16天起90日均销量 (y_rmean_90_s16)",
        "y_lag_21": "前3周同星期滞后 (y_lag_21)",
        "store_day_promo_mean": "门店当日整体促销度 (store_day_promo_mean)",
        "y_rmean_60_s16": "滞后16天起60日均销量 (y_rmean_60_s16)",
        "promo_rmean7_s0": "7日促销计划窗口均值 (promo_rmean7_s0)",
        "family_id": "商品品类编码 (family_id)",
        "y_lag_28": "前4周同星期滞后 (y_lag_28)",
    }

    def categorize(feat: str) -> str:
        if feat.startswith(("y_lag", "y_rmean", "y_rstd", "y_ewm", "y_dow", "y_trend", "zero_rate")):
            return "历史销量与周期记忆"
        if "promo" in feat:
            return "商业促销计划特征"
        if "oil" in feat:
            return "宏观原油价格因子"
        if "tx_" in feat:
            return "门店客流交易特征"
        if any(k in feat for k in ["holiday", "newyear", "payday", "weekend", "dayof", "sin_", "cos_", "month", "week", "eq_shock"]):
            return "日历/发薪/节假日冲击"
        return "门店/品类/活跃度属性"

    fi_df["group"] = fi_df["feature"].map(categorize)
    grp_gain = fi_df.groupby("group")["gain"].sum().sort_values(ascending=False)
    grp_pct = grp_gain / grp_gain.sum() * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    top_labels = [name_map.get(f, f) for f in top_fi["feature"]]
    bar_clrs = ["#1F618D" if "promo" not in f and "family" not in f and "newyear" not in f else ("#C0392B" if "promo" in f else "#27AE60") for f in top_fi["feature"]]
    axes[0].barh(top_labels[::-1], np.log10(top_fi["gain"].values[::-1] + 1.0), color=bar_clrs[::-1])
    axes[0].set_title("LightGBM Top-18 特征划分总增益 (log10 Gain)")
    axes[0].set_xlabel("log10(Feature Gain)")
    axes[0].grid(axis="x", ls="--", alpha=0.35)

    axes[1].barh(grp_pct.index[::-1], grp_pct.values[::-1], color="#5499C7")
    axes[1].set_xlim(0, 114)
    axes[1].set_title("六大经贸/时序特征域贡献占比 (%)")
    axes[1].set_xlabel("Gain 贡献占比 (%)")
    axes[1].grid(axis="x", ls="--", alpha=0.35)
    for i, val in enumerate(grp_pct.values[::-1]):
        axes[1].text(val + 0.5, i, f"{val:.2f}%", va="center", fontsize=8.8)
    fig.suptitle("图 6　特征重要性增益排序与经贸因子可解释性归因分析", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_feature_importance_econ.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 7: Product Family Error Breakdown + Store-Type Accuracy on Holdout Fold 3
    st_err = pd.DataFrame([
        {
            "type": t,
            "rmsle": float(np.sqrt(np.mean((np.log1p(g["sales"]) - np.log1p(np.clip(g["pred_ens"], 0, None))) ** 2))),
        }
        for t, g in f3_df.groupby("type")
    ]).sort_values("rmsle")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    show_fam = pd.concat([fam_err.head(7), fam_err.tail(7)])
    clrs_fam = ["#C0392B"] * 7 + ["#27AE60"] * 7
    axes[0].barh(show_fam["family"][::-1], show_fam["rmsle"][::-1], color=clrs_fam[::-1])
    axes[0].axvline(0.4053, color="#2C3E50", ls="--", lw=1.2, label="Fold 3 整体均线 (0.4053)")
    axes[0].set_title("末折验证误差最高 vs 最低各 7 个品类 RMSLE 对比")
    axes[0].set_xlabel("RMSLE")
    axes[0].legend()
    axes[0].grid(axis="x", ls="--", alpha=0.35)

    bars_st = axes[1].bar([f"门店类型 {t}" for t in st_err["type"]], st_err["rmsle"], color="#2E86C1", width=0.52)
    axes[1].axhline(0.4053, color="#C0392B", ls="--", lw=1.2, label="Fold 3 均线")
    axes[1].set_title("不同规模门店等级 (A–E) 预测误差表现")
    axes[1].set_ylabel("Holdout RMSLE")
    axes[1].set_ylim(0, st_err["rmsle"].max() * 1.2)
    axes[1].grid(axis="y", ls="--", alpha=0.35)
    for b in bars_st:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.4f}", ha="center", fontsize=9)
    fig.suptitle("图 7　末折保留验证集（2017-07-31 ~ 08-15）分品类与分门店误差诊断", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_family_error_and_oof.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 8: Real History (Jul-Aug 15) + Fold3 OOF Fit + Test Forecast Trajectory (Aug 16-31)
    train_raw = pd.read_csv(base_dir / "data" / "train.csv", parse_dates=["date"])
    hist_recent = train_raw[train_raw["date"] >= "2017-06-29"].groupby("date", as_index=False)["sales"].sum()
    f3_daily = f3_df.groupby("date", as_index=False)[["sales", "pred_ens"]].sum()
    te_daily = test_pred.groupby("date", as_index=False)["sales_pred"].sum()

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.5), gridspec_kw={"width_ratios": [1.5, 1.0]})
    axes[0].plot(hist_recent["date"], hist_recent["sales"] / 1e3, color="#2C3E50", lw=1.8, marker="o", ms=3, label="真实全网日销量 (历史至 08-15)")
    axes[0].plot(f3_daily["date"], f3_daily["pred_ens"] / 1e3, color="#27AE60", lw=2.0, ls="--", marker="s", ms=3.5, label="Fold 3 验证集成拟合 (07-31~08-15)")
    axes[0].plot(te_daily["date"], te_daily["sales_pred"] / 1e3, color="#C0392B", lw=2.2, marker="^", ms=4.5, label="未来16天 Kaggle 测试预测 (08-16~08-31)")
    axes[0].axvline(pd.Timestamp("2017-08-15"), color="#7F8C8D", ls=":", lw=1.4)
    axes[0].xaxis.set_major_locator(mdates.DayLocator(interval=8))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[0].set_title("2017 年夏末全网日销量真实轨迹与未来 16 天预测接续")
    axes[0].set_ylabel("全网日销量（千件）")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(ls="--", alpha=0.35)

    axes[1].scatter(np.log1p(f3_df["sales"].values[::10]), np.log1p(np.clip(f3_df["pred_ens"].values[::10], 0, None)),
                    s=7, alpha=0.25, color="#1F618D", label="单条样本 (采样展示)")
    axes[1].plot([0, 10], [0, 10], color="#C0392B", ls="--", lw=1.5, label="理想对角线 y=x")
    axes[1].set_title("Holdout 验证集 log1p(预测) vs log1p(真实) 散点校准")
    axes[1].set_xlabel("真实销量 log1p(y)")
    axes[1].set_ylabel("集成预测销量 log1p(y_pred)")
    axes[1].legend(loc="upper left", fontsize=8.8)
    axes[1].grid(ls="--", alpha=0.35)
    fig.suptitle("图 8　全网销量时序外推接续走势与验证集散点校准图", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig8_test_forecast_trajectory.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("Result visualization figures generated cleanly in:", fig_dir)


if __name__ == "__main__":
    build_result_figures(Path(__file__).resolve().parent.parent)

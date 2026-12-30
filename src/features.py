"""Leak-free time-series, macroeconomic, holiday, and promotion feature engineering."""

from pathlib import Path
import numpy as np
import pandas as pd


def _build_holiday_flags(dates: pd.Series, stores: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    """Create store-level exact holiday flags matching National, Regional, and Local rules."""
    cal_dates = pd.DataFrame({"date": sorted(dates.unique())})
    hol = holidays.copy()
    hol = hol[~hol["transferred"].astype(bool)].copy()
    hol["is_workday"] = (hol["type"] == "Work Day").astype(np.int8)
    hol["is_real_holiday"] = (hol["type"] != "Work Day").astype(np.int8)
    hol["is_event"] = (hol["type"] == "Event").astype(np.int8)
    hol["is_additional"] = (hol["type"] == "Additional").astype(np.int8)

    nat = (
        hol[hol["locale"] == "National"]
        .groupby("date", as_index=False)[["is_workday", "is_real_holiday", "is_event", "is_additional"]]
        .max()
        .rename(columns={
            "is_workday": "nat_workday",
            "is_real_holiday": "nat_holiday",
            "is_event": "nat_event",
            "is_additional": "nat_additional",
        })
    )
    cal_df = cal_dates.merge(nat, on="date", how="left").fillna(0)
    cal_df["nat_holiday_eve"] = cal_df["nat_holiday"].shift(-1, fill_value=0)
    cal_df["nat_holiday_after"] = cal_df["nat_holiday"].shift(1, fill_value=0)

    reg = (
        hol[hol["locale"] == "Regional"]
        .groupby(["date", "locale_name"], as_index=False)["is_real_holiday"]
        .max()
        .rename(columns={"locale_name": "state", "is_real_holiday": "reg_holiday"})
    )
    loc = (
        hol[hol["locale"] == "Local"]
        .groupby(["date", "locale_name"], as_index=False)["is_real_holiday"]
        .max()
        .rename(columns={"locale_name": "city", "is_real_holiday": "loc_holiday"})
    )
    return cal_df, reg, loc


def build_feature_table(
    base_dir: Path,
    train_start_date: str = "2015-06-01",
    horizon_days: int = 16,
) -> tuple[pd.DataFrame, list[str], dict]:
    """Construct unified panel from train+test with zero future target leakage."""
    data_dir = base_dir / "data"
    train = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    test = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(data_dir / "stores.csv")
    oil = pd.read_csv(data_dir / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])
    tx = pd.read_csv(data_dir / "transactions.csv", parse_dates=["date"])

    # Keep history earlier than train_start_date for 365-day & rolling lags, filter output after computing lags
    hist_start = pd.Timestamp(train_start_date) - pd.Timedelta(days=400)
    train = train[train["date"] >= hist_start].copy()

    train["is_test"] = np.int8(0)
    test["is_test"] = np.int8(1)
    test["sales"] = np.nan

    # Store-family lifetime opening info on full history before filtering
    first_sale = (
        train.loc[train["sales"] > 0]
        .groupby(["store_nbr", "family"], as_index=False)["date"]
        .min()
        .rename(columns={"date": "first_sale_date"})
    )

    df = pd.concat([train, test], ignore_index=True)
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df = df.merge(stores, on="store_nbr", how="left")
    df = df.merge(first_sale, on=["store_nbr", "family"], how="left")

    df["is_series_active"] = (df["date"] >= df["first_sale_date"].fillna(pd.Timestamp("2099-01-01"))).astype(np.int8)
    df["days_since_active"] = np.maximum(
        0, (df["date"] - df["first_sale_date"].fillna(df["date"])).dt.days
    ).astype(np.int16)

    # Encode target on log1p scale for direct RMSLE optimization
    df["y_log"] = np.log1p(df["sales"].clip(lower=0)).astype(np.float32)

    # Macroeconomic oil features (full calendar interpolation)
    cal = pd.DataFrame({"date": pd.date_range(df["date"].min(), df["date"].max(), freq="D")})
    oil_full = cal.merge(oil, on="date", how="left")
    oil_full["oil_interp"] = oil_full["dcoilwtico"].interpolate(method="linear").bfill().ffill().astype(np.float32)
    oil_full["oil_lag7"] = oil_full["oil_interp"].shift(7).bfill().astype(np.float32)
    oil_full["oil_rmean14"] = oil_full["oil_interp"].rolling(14, min_periods=1).mean().astype(np.float32)
    oil_full["oil_rmean30"] = oil_full["oil_interp"].rolling(30, min_periods=1).mean().astype(np.float32)
    oil_full["oil_diff14"] = (oil_full["oil_interp"] - oil_full["oil_rmean14"]).astype(np.float32)
    oil_full["oil_diff30"] = (oil_full["oil_interp"] - oil_full["oil_rmean30"]).astype(np.float32)
    df = df.merge(
        oil_full[["date", "oil_interp", "oil_lag7", "oil_rmean14", "oil_rmean30", "oil_diff14", "oil_diff30"]],
        on="date",
        how="left",
    )

    # Calendar & economic payday + Ecuador 2016 earthquake shock indicator
    df["year"] = df["date"].dt.year.astype(np.int16)
    df["month"] = df["date"].dt.month.astype(np.int8)
    df["day"] = df["date"].dt.day.astype(np.int8)
    df["dayofweek"] = df["date"].dt.dayofweek.astype(np.int8)
    df["dayofyear"] = df["date"].dt.dayofyear.astype(np.int16)
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(np.int8)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(np.int8)
    df["is_payday"] = ((df["day"] == 15) | df["date"].dt.is_month_end).astype(np.int8)
    df["days_to_payday"] = np.where(df["day"] <= 15, 15 - df["day"], df["date"].dt.days_in_month - df["day"]).astype(np.int8)
    df["time_idx"] = ((df["date"] - pd.Timestamp(train_start_date)).dt.days).astype(np.int16)
    df["is_december"] = (df["month"] == 12).astype(np.int8)
    df["is_newyear_closed"] = ((df["month"] == 1) & (df["day"] == 1)).astype(np.int8)
    df["eq_shock_days"] = np.where(
        (df["date"] >= "2016-04-16") & (df["date"] <= "2016-05-15"),
        (df["date"] - pd.Timestamp("2016-04-16")).dt.days + 1,
        0,
    ).astype(np.int8)

    # Fourier annual seasonality pairs (smooth annual cycle)
    angle = 2.0 * np.pi * df["dayofyear"].astype(np.float32) / 365.25
    df["sin_year1"] = np.sin(angle).astype(np.float32)
    df["cos_year1"] = np.cos(angle).astype(np.float32)
    df["sin_year2"] = np.sin(2.0 * angle).astype(np.float32)
    df["cos_year2"] = np.cos(2.0 * angle).astype(np.float32)

    # Holidays merge
    nat_cal, reg_hol, loc_hol = _build_holiday_flags(df["date"], stores, holidays)
    df = df.merge(nat_cal, on="date", how="left")
    df = df.merge(reg_hol, on=["date", "state"], how="left")
    df = df.merge(loc_hol, on=["date", "city"], how="left")
    for col in ["nat_workday", "nat_holiday", "nat_event", "nat_additional", "nat_holiday_eve", "nat_holiday_after", "reg_holiday", "loc_holiday"]:
        df[col] = df[col].fillna(0).astype(np.int8)
    df["any_holiday"] = ((df["nat_holiday"] + df["reg_holiday"] + df["loc_holiday"]) > 0).astype(np.int8)

    # Known promotion schedule features (onpromotion is provided in both train and test!)
    df["onpromotion"] = df["onpromotion"].fillna(0).astype(np.float32)
    df["log_promo"] = np.log1p(df["onpromotion"]).astype(np.float32)
    grp_sf = df.groupby(["store_nbr", "family"], sort=False)
    for k in [1, 7]:
        df[f"promo_lag{k}"] = grp_sf["log_promo"].shift(k).fillna(0).astype(np.float32)
        df[f"promo_lead{k}"] = grp_sf["log_promo"].shift(-k).fillna(0).astype(np.float32)
    df["promo_rmean7_s0"] = grp_sf["log_promo"].transform(lambda s: s.rolling(7, min_periods=1, center=True).mean()).astype(np.float32)
    df["promo_rmean28_s1"] = grp_sf["log_promo"].transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean()).fillna(0).astype(np.float32)
    df["promo_rel_surge"] = (df["log_promo"] - df["promo_rmean28_s1"]).astype(np.float32)

    # Cross-store & cross-family promotion totals on same day (zero leakage)
    store_day_promo = df.groupby(["date", "store_nbr"])["log_promo"].transform("mean").astype(np.float32)
    fam_day_promo = df.groupby(["date", "family"])["log_promo"].transform("mean").astype(np.float32)
    df["store_day_promo_mean"] = store_day_promo
    df["fam_day_promo_mean"] = fam_day_promo

    # Strictly leak-free target lags & rolling stats (minimum shift = horizon_days = 16)
    base_shift = horizon_days
    for lag in [16, 17, 18, 21, 22, 23, 28, 35, 42, 49, 56, 364, 365]:
        df[f"y_lag_{lag}"] = grp_sf["y_log"].shift(lag).astype(np.float32)

    # Same-weekday 4-week, 6-week, 8-week average (>= 21 days shift -> valid on ALL 16 horizon days!)
    df["y_dow_mean_4w"] = df[["y_lag_21", "y_lag_28", "y_lag_35", "y_lag_42"]].mean(axis=1).astype(np.float32)
    df["y_dow_mean_6w"] = df[["y_lag_21", "y_lag_28", "y_lag_35", "y_lag_42", "y_lag_49", "y_lag_56"]].mean(axis=1).astype(np.float32)
    df["y_dow_std_4w"] = df[["y_lag_21", "y_lag_28", "y_lag_35", "y_lag_42"]].std(axis=1).fillna(0).astype(np.float32)

    # Shifted rolling windows starting from base_shift=16
    s16 = grp_sf["y_log"].shift(base_shift)
    df["y_lag16_raw"] = s16
    for win in [7, 14, 30, 60, 90]:
        df[f"y_rmean_{win}_s16"] = grp_sf["y_log"].transform(
            lambda x, w=win: x.shift(base_shift).rolling(w, min_periods=1).mean()
        ).astype(np.float32)
    for win in [14, 30]:
        df[f"y_rstd_{win}_s16"] = grp_sf["y_log"].transform(
            lambda x, w=win: x.shift(base_shift).rolling(w, min_periods=1).std()
        ).fillna(0).astype(np.float32)
    df["y_ewm_015_s16"] = grp_sf["y_log"].transform(lambda x: x.shift(base_shift).ewm(alpha=0.15, adjust=False).mean()).astype(np.float32)
    df["y_ewm_005_s16"] = grp_sf["y_log"].transform(lambda x: x.shift(base_shift).ewm(alpha=0.05, adjust=False).mean()).astype(np.float32)
    df["zero_rate_30_s16"] = grp_sf["y_log"].transform(
        lambda x: (x.shift(base_shift) == 0).astype(np.float32).rolling(30, min_periods=1).mean()
    ).astype(np.float32)
    df["zero_rate_60_s16"] = grp_sf["y_log"].transform(
        lambda x: (x.shift(base_shift) == 0).astype(np.float32).rolling(60, min_periods=1).mean()
    ).astype(np.float32)
    df["y_trend_14_60"] = (df["y_rmean_14_s16"] - df["y_rmean_60_s16"]).astype(np.float32)

    # Lagged store transaction foot-traffic (>= 16d shift, safe for test)
    tx_cal = df[["date", "store_nbr"]].drop_duplicates().merge(tx, on=["date", "store_nbr"], how="left")
    tx_cal = tx_cal.sort_values(["store_nbr", "date"]).reset_index(drop=True)
    tx_cal["log_tx"] = np.log1p(tx_cal["transactions"].clip(lower=0)).astype(np.float32)
    g_tx = tx_cal.groupby("store_nbr", sort=False)
    tx_cal["tx_lag_16"] = g_tx["log_tx"].shift(16).astype(np.float32)
    tx_cal["tx_lag_21"] = g_tx["log_tx"].shift(21).astype(np.float32)
    tx_cal["tx_lag_28"] = g_tx["log_tx"].shift(28).astype(np.float32)
    tx_cal["tx_rmean30_s16"] = g_tx["log_tx"].transform(lambda x: x.shift(16).rolling(30, min_periods=1).mean()).astype(np.float32)
    df = df.merge(
        tx_cal[["date", "store_nbr", "tx_lag_16", "tx_lag_21", "tx_lag_28", "tx_rmean30_s16"]],
        on=["date", "store_nbr"],
        how="left",
    )

    # Categorical integer encoding for tree & PyTorch embedding models
    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    cat_maps = {}
    for col in cat_cols:
        cats = sorted(df[col].astype(str).unique())
        mapping = {v: i for i, v in enumerate(cats)}
        cat_maps[col] = mapping
        df[f"{col}_id"] = df[col].astype(str).map(mapping).astype(np.int16)

    # Slice back to [train_start_date .. test_end] where all 365-day lags are populated
    df = df[df["date"] >= pd.Timestamp(train_start_date)].copy().reset_index(drop=True)

    # Fill remaining missing lags cleanly with series backward/zero stats
    lag_cols = [c for c in df.columns if c.startswith(("y_lag", "y_rmean", "y_rstd", "y_ewm", "y_dow", "y_trend", "zero_rate", "tx_"))]
    for c in lag_cols:
        df[c] = df[c].fillna(0.0).astype(np.float32)

    feature_cols = [
        "store_nbr_id", "family_id", "city_id", "state_id", "type_id", "cluster_id",
        "is_series_active", "days_since_active",
        "oil_interp", "oil_lag7", "oil_rmean14", "oil_rmean30", "oil_diff14", "oil_diff30",
        "year", "month", "day", "dayofweek", "dayofyear", "weekofyear",
        "is_weekend", "is_payday", "days_to_payday", "time_idx",
        "is_december", "is_newyear_closed", "eq_shock_days",
        "sin_year1", "cos_year1", "sin_year2", "cos_year2",
        "nat_workday", "nat_holiday", "nat_event", "nat_additional",
        "nat_holiday_eve", "nat_holiday_after", "reg_holiday", "loc_holiday", "any_holiday",
        "onpromotion", "log_promo", "promo_lag1", "promo_lag7", "promo_lead1", "promo_lead7",
        "promo_rmean7_s0", "promo_rmean28_s1", "promo_rel_surge",
        "store_day_promo_mean", "fam_day_promo_mean",
        "y_lag_16", "y_lag_17", "y_lag_18", "y_lag_21", "y_lag_22", "y_lag_23",
        "y_lag_28", "y_lag_35", "y_lag_42", "y_lag_49", "y_lag_56", "y_lag_364", "y_lag_365",
        "y_dow_mean_4w", "y_dow_mean_6w", "y_dow_std_4w",
        "y_rmean_7_s16", "y_rmean_14_s16", "y_rmean_30_s16", "y_rmean_60_s16", "y_rmean_90_s16",
        "y_rstd_14_s16", "y_rstd_30_s16", "y_ewm_015_s16", "y_ewm_005_s16",
        "zero_rate_30_s16", "zero_rate_60_s16", "y_trend_14_60",
        "tx_lag_16", "tx_lag_21", "tx_lag_28", "tx_rmean30_s16",
    ]
    meta = {
        "n_features": len(feature_cols),
        "cat_cols": [f"{c}_id" for c in cat_cols],
        "cat_dims": {f"{c}_id": len(v) for c, v in cat_maps.items()},
        "train_start_date": train_start_date,
    }
    return df, feature_cols, meta


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    panel, feat_cols, info = build_feature_table(root)
    print("Feature panel ready:", panel.shape, "| n_features:", len(feat_cols), "| test_rows:", int((panel["is_test"] == 1).sum()))

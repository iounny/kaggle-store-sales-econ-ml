"""Exploratory data analysis and macroeconomic insights for Kaggle Store Sales."""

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


def run_eda(base_dir: Path) -> dict:
    """Compute schema statistics, economic correlations, and EDA visualizations."""
    data_dir = base_dir / "data"
    fig_dir = base_dir / "outputs" / "figures"
    metric_dir = base_dir / "outputs" / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    test = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(data_dir / "stores.csv")
    oil = pd.read_csv(data_dir / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])
    tx = pd.read_csv(data_dir / "transactions.csv", parse_dates=["date"])
    sub = pd.read_csv(data_dir / "sample_submission.csv")

    print("=== Dataset Shapes & Date Ranges ===")
    print(f"train: {train.shape}, {train['date'].min().date()} -> {train['date'].max().date()}")
    print(f"test:  {test.shape},  {test['date'].min().date()} -> {test['date'].max().date()}")
    print(f"stores: {stores.shape}, oil: {oil.shape}, holidays: {holidays.shape}, tx: {tx.shape}, sub: {sub.shape}")
    print(f"missing oil values: {int(oil['dcoilwtico'].isna().sum())} / {len(oil)}")

    # Full calendar oil interpolation
    cal = pd.DataFrame({"date": pd.date_range(train["date"].min(), test["date"].max(), freq="D")})
    oil_full = cal.merge(oil, on="date", how="left")
    oil_full["oil_interp"] = oil_full["dcoilwtico"].interpolate(method="linear").bfill().ffill()

    daily = train.groupby("date", as_index=False).agg(
        total_sales=("sales", "sum"),
        total_promo=("onpromotion", "sum"),
        zero_ratio=("sales", lambda s: float((s == 0).mean())),
    ).merge(oil_full[["date", "oil_interp"]], on="date", how="left")

    # Correlation between daily sales (detrended / level) & oil price
    corr_oil_sales = float(daily["total_sales"].corr(daily["oil_interp"]))
    pre_2015_oil = float(daily.loc[daily["date"] < "2015-01-01", "oil_interp"].mean())
    post_2016_oil = float(daily.loc[daily["date"] >= "2016-01-01", "oil_interp"].mean())

    # Earthquake window impact (2016-04-16 to 2016-05-15 vs prior 30 days)
    eq_pre = float(daily.loc[(daily["date"] >= "2016-03-17") & (daily["date"] <= "2016-04-15"), "total_sales"].mean())
    eq_post = float(daily.loc[(daily["date"] >= "2016-04-16") & (daily["date"] <= "2016-05-15"), "total_sales"].mean())
    eq_pct = (eq_post - eq_pre) / eq_pre * 100.0

    # Payday effect (15th and month end)
    daily["day"] = daily["date"].dt.day
    daily["is_month_end"] = daily["date"].dt.is_month_end
    daily["is_payday"] = (daily["day"] == 15) | daily["is_month_end"]
    payday_mean = float(daily.loc[daily["is_payday"], "total_sales"].mean())
    non_payday_mean = float(daily.loc[~daily["is_payday"], "total_sales"].mean())
    payday_lift = (payday_mean - non_payday_mean) / non_payday_mean * 100.0

    # Promotion impact (on non-zero rows & full rows)
    promo_yes = float(train.loc[train["onpromotion"] > 0, "sales"].mean())
    promo_no = float(train.loc[train["onpromotion"] == 0, "sales"].mean())

    # Figure 1: Macro daily sales + Oil price + 2016 Earthquake shock
    fig, ax1 = plt.subplots(figsize=(13.5, 4.8))
    roll_sales = daily["total_sales"].rolling(14, min_periods=1).mean() / 1e3
    ax1.plot(daily["date"], daily["total_sales"] / 1e3, color="#A9CCE3", lw=0.7, alpha=0.65, label="日总销量 (千件)")
    ax1.plot(daily["date"], roll_sales, color="#1F618D", lw=1.8, label="14日滑动平均销量 (千件)")
    ax1.axvline(pd.Timestamp("2016-04-16"), color="#C0392B", ls="--", lw=1.4)
    ax1.annotate(f"2016-04-16 厄瓜多尔7.8级地震\n(后30日均销量激增 +{eq_pct:.1f}%)", xy=(pd.Timestamp("2016-04-16"), 1180),
                 xytext=(pd.Timestamp("2015-05-01"), 1260),
                 arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
                 fontsize=9, fontweight="bold", color="#922B21",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec="#C0392B", alpha=0.9))
    ax1.set_ylabel("全网日销量（千件）", color="#1F618D", fontsize=10.5)
    ax1.set_ylim(0, daily["total_sales"].max() / 1e3 * 1.15)
    ax1.grid(ls="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(daily["date"], daily["oil_interp"], color="#D35400", lw=1.6, alpha=0.85, label="WTI 原油价格 (USD/桶)")
    ax2.set_ylabel("WTI 原油价格 (USD/桶)", color="#D35400", fontsize=10.5)
    ax2.set_ylim(20, 120)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.8)
    ax1.set_title("图 1　2013–2017 厄瓜多尔连锁商超总销量、国际原油宏观价格与突发地震冲击演化", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_macro_sales_oil_earthquake.png", dpi=220)
    plt.close(fig)

    # Figure 2: Weekly seasonality + Payday effect + Holiday impact
    daily["dow"] = daily["date"].dt.dayofweek
    dow_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    dow_means = daily.groupby("dow")["total_sales"].mean() / 1e3

    nat_holidays = holidays.loc[(holidays["locale"] == "National") & (~holidays["transferred"]), ["date", "type"]].drop_duplicates("date")
    hol_merge = daily.merge(nat_holidays, on="date", how="left")
    hol_merge["type"] = hol_merge["type"].fillna("普通工作日")
    type_means = hol_merge.groupby("type")["total_sales"].mean().sort_values(ascending=False) / 1e3

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    bars0 = axes[0].bar(dow_names, dow_means.values, color=["#5499C7"] * 5 + ["#E67E22", "#D35400"])
    axes[0].set_title("星期消费周期效应 (周末峰值)")
    axes[0].set_ylabel("平均日销量（千件）")
    axes[0].grid(axis="y", ls="--", alpha=0.35)
    for b in bars0:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{b.get_height():.0f}", ha="center", fontsize=8.2)

    bars1 = axes[1].bar(["非发薪日", "发薪日 (15号/月末)"], [non_payday_mean / 1e3, payday_mean / 1e3], color=["#7FB3D5", "#2E86C1"], width=0.5)
    axes[1].set_title(f"公共部门双周发薪效应 (+{payday_lift:.1f}%)")
    axes[1].set_ylabel("平均日销量（千件）")
    axes[1].grid(axis="y", ls="--", alpha=0.35)
    for b in bars1:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{b.get_height():.0f}k", ha="center", fontsize=9)

    axes[2].barh(type_means.index, type_means.values, color="#48C9B0")
    axes[2].invert_yaxis()
    axes[2].set_title("国家级节假日/事件日均销量对比")
    axes[2].set_xlabel("平均日销量（千件）")
    axes[2].grid(axis="x", ls="--", alpha=0.35)
    fig.suptitle("图 2　经贸日历周期特征：周末效应、双周发薪日与节假日脉冲", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_calendar_payday_holiday.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Top-12 Product Families + Store Type Promotion Comparison
    fam_sales = train.groupby("family")["sales"].sum().sort_values(ascending=False).head(12) / 1e6
    train_st = train.merge(stores[["store_nbr", "type"]], on="store_nbr", how="left")
    st_type_stats = train_st.groupby(["type", train_st["onpromotion"] > 0])["sales"].mean().unstack()
    st_type_stats.columns = ["无促销日均销量", "有促销日均销量"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.5))
    axes[0].barh(fam_sales.index[::-1], fam_sales.values[::-1], color="#2C6E9E")
    axes[0].set_title("销量前 12 大商品品类累计销量（百万件）")
    axes[0].set_xlabel("累计销量（百万件）")
    axes[0].grid(axis="x", ls="--", alpha=0.35)

    x_idx = np.arange(len(st_type_stats))
    w = 0.36
    axes[1].bar(x_idx - w / 2, st_type_stats["无促销日均销量"], width=w, color="#85C1E9", label="无促销 (onpromotion=0)")
    axes[1].bar(x_idx + w / 2, st_type_stats["有促销日均销量"], width=w, color="#C0392B", label="有促销 (onpromotion>0)")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels([f"类型 {t}" for t in st_type_stats.index])
    axes[1].set_title("不同门店等级 (A–E) 的促销弹性对比")
    axes[1].set_ylabel("单品日均销量")
    axes[1].legend()
    axes[1].grid(axis="y", ls="--", alpha=0.35)
    fig.suptitle("图 3　商品结构集中度与门店促销弹性经贸分析", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_store_family_elasticity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Store Opening / Active Lifecycle Matrix (detecting zero-sales pre-opening periods)
    store_daily = train.groupby(["store_nbr", "date"])["sales"].sum().unstack(fill_value=0)
    # Resample monthly active (>0) ratio per store for clean visualization
    store_monthly = (train.assign(ym=train["date"].dt.to_period("M").astype(str))
                     .groupby(["store_nbr", "ym"])["sales"].sum().unstack(fill_value=0))
    active_mat = (store_monthly > 0).astype(int)
    late_open_stores = []
    for s_nbr, row in active_mat.iterrows():
        first_active = row.idxmax() if row.max() > 0 else "never"
        if first_active > "2013-02":
            late_open_stores.append({"store_nbr": int(s_nbr), "first_active_month": first_active})

    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    im = ax.imshow(np.log1p(store_monthly.values), aspect="auto", cmap="YlGnBu")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("log(1 + 月总销量)")
    xticks = list(range(0, store_monthly.shape[1], 6))
    ax.set_xticks(xticks)
    ax.set_xticklabels([store_monthly.columns[i] for i in xticks], rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(0, 54, 4))
    ax.set_yticklabels([f"门店 {store_monthly.index[i]}" for i in range(0, 54, 4)], fontsize=8.5)
    ax.set_title("图 4　54 家门店全周期活跃度热力图（揭示新开门店零销量期，避免历史均值污染）", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_zero_sales_lifecycle.png", dpi=220)
    plt.close(fig)

    summary = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "n_stores": int(train["store_nbr"].nunique()),
        "n_families": int(train["family"].nunique()),
        "n_series": int(train["store_nbr"].nunique() * train["family"].nunique()),
        "train_start": str(train["date"].min().date()),
        "train_end": str(train["date"].max().date()),
        "test_start": str(test["date"].min().date()),
        "test_end": str(test["date"].max().date()),
        "zero_sales_ratio": float((train["sales"] == 0).mean()),
        "oil_missing_count": int(oil["dcoilwtico"].isna().sum()),
        "corr_oil_total_sales": round(corr_oil_sales, 4),
        "oil_pre_2015_mean": round(pre_2015_oil, 2),
        "oil_post_2016_mean": round(post_2016_oil, 2),
        "earthquake_pre_mean": round(eq_pre, 1),
        "earthquake_post_mean": round(eq_post, 1),
        "earthquake_lift_pct": round(eq_pct, 2),
        "payday_mean": round(payday_mean, 1),
        "non_payday_mean": round(non_payday_mean, 1),
        "payday_lift_pct": round(payday_lift, 2),
        "promo_yes_mean_sales": round(promo_yes, 2),
        "promo_no_mean_sales": round(promo_no, 2),
        "promo_ratio": round(promo_yes / max(promo_no, 1e-6), 2),
        "top5_families_million": {k: round(float(v), 2) for k, v in fam_sales.head(5).items()},
        "late_open_stores": late_open_stores,
    }
    (metric_dir / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EDA finished! Summary saved:", metric_dir / "eda_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run_eda(Path(__file__).resolve().parent.parent)

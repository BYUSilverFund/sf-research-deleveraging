import datetime as dt
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import sf_quant.data as sfd
import statsmodels.formula.api as smf
from dotenv import load_dotenv

load_dotenv()

os.environ["DATABASE"] = "development"
root_dir = Path(os.getenv("ROOT", "/home/grich27"))
quant_root = Path(os.getenv("PROJECT_ROOT", Path.cwd()))
scripts_folder = quant_root / "research" / "experiments"

# OOS Test Set Window (2019 through end of 2025; change to dt.date(2026, 11, 1) for full span)
start = dt.date(2019, 1, 1)
end = dt.date(2026, 11, 1)

signal_name = "sf_deleveraging_12_oos_2019_2026_long_short"
base_title = "SF De-leveraging XII (OOS 2019-2026, Long-Short)"
target_active_risk = 0.05
results_folder = quant_root / "results" / "experiment_12_oos_2019_2026_long_short"
results_folder.mkdir(parents=True, exist_ok=True)


def save_table_image(df: pd.DataFrame, title: str, filepath: Path, fig_width: float = 10.5):
    fig, ax = plt.subplots(figsize=(fig_width, len(df) * 0.45 + 1.5))
    ax.axis("off")
    ax.axis("tight")
    ax.set_title(title, fontweight="bold", fontsize=11.5, pad=14)

    table = ax.table(
        cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.8)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f0f0f0")

    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


def simulate_with_drift(panel_df: pl.DataFrame, rebal_dates: set[dt.date]) -> pl.DataFrame:
    """
    Simulates active returns and two-way turnover with buy-and-hold total-weight drift
    between rebalance dates (benchmark + unconstrained active overlay).
    """
    prev_total_w: dict[str, float] = {}
    records = []

    for date_val, grp in panel_df.group_by("date", maintain_order=True):
        d = date_val[0]
        barrids = grp["barrid"].to_list()
        w_bench = grp["bench_weight"].to_numpy()
        w_target_act = grp["target_active_weight"].to_numpy()
        fwd_ret = grp["forward_return"].to_numpy()

        w_pre = np.array([prev_total_w.get(b, 0.0) for b in barrids], dtype=np.float64)
        barrid_set = set(barrids)
        dropped_weight = sum(v for b, v in prev_total_w.items() if b not in barrid_set)

        if d in rebal_dates or len(prev_total_w) == 0:
            w_post = w_bench + w_target_act
            turnover = float(np.abs(w_post - w_pre).sum() + abs(dropped_weight))
        else:
            pre_sum = float(w_pre.sum())
            w_post = (w_pre / pre_sum) if pre_sum > 0.0 else w_bench.copy()
            turnover = 0.0

        w_act = w_post - w_bench
        active_ret = float(np.dot(w_act, fwd_ret))

        records.append({
            "date": d,
            "return": active_ret,
            "turnover": turnover,
        })

        # Drift post-trade total weights through the realized return of the holding period
        grown = w_post * (1.0 + fwd_ret)
        total_grown = float(grown.sum())
        if total_grown > 0.0:
            grown /= total_grown
        prev_total_w = {b: float(w) for b, w in zip(barrids, grown) if abs(w) > 1e-12}

    return pl.DataFrame(records).sort("date")


# 1. Load daily MVO active weights
weights_path = scripts_folder / "weights" / signal_name / str(target_active_risk) / "*.parquet"
target_weights = (
    pl.read_parquet(weights_path)
    .filter(pl.col("date").is_between(start, end))
    .select(["date", "barrid", "weight"])
    .sort(["date", "barrid"])
)

# 2. Load assets (cap-weighted benchmark proxy + t+1->t+2 forward returns with gap guards)
assets = (
    sfd.load_assets(
        start=start,
        end=end + dt.timedelta(days=10),
        columns=["date", "barrid", "market_cap", "return"],
        in_universe=True,
    )
    .sort(["barrid", "date"])
    .with_columns([
        (pl.col("return").shift(-2).over("barrid") / 100.0).alias("forward_return"),
        (pl.col("date").shift(-1).over("barrid") - pl.col("date")).dt.total_days().alias("exec_cal_days"),
        (pl.col("date").shift(-2).over("barrid") - pl.col("date").shift(-1).over("barrid")).dt.total_days().alias("fwd_cal_days"),
    ])
    .filter(
        pl.col("date").is_between(start, end)
        & pl.col("forward_return").is_not_null()
        & (pl.col("exec_cal_days") <= 5)
        & (pl.col("fwd_cal_days") <= 5)
    )
    .with_columns(
        (
            pl.col("market_cap").fill_null(0.0)
            / pl.col("market_cap").fill_null(0.0).sum().over("date")
        ).alias("bench_weight")
    )
    .select(["date", "barrid", "bench_weight", "forward_return"])
)

valid_dates_df = (
    target_weights.select("date").unique()
    .join(assets.select("date").unique(), on="date", how="inner")
    .sort("date")
)
dates = valid_dates_df["date"].to_list()
print(f"Long-Short OOS window: {dates[0]} -> {dates[-1]} ({len(dates)} trading days)")

panel = (
    assets.join(valid_dates_df, on="date", how="semi")
    .join(target_weights, on=["date", "barrid"], how="left")
    .with_columns(pl.col("weight").fill_null(0.0).alias("target_active_weight"))
    .sort(["date", "barrid"])
)

# 3. Identify Weekly (first trading day of ISO week) & Monthly (first trading day of month) rebalance dates
date_meta = (
    pl.DataFrame({"date": dates})
    .with_columns([
        pl.col("date").dt.iso_year().alias("iso_year"),
        pl.col("date").dt.week().alias("iso_week"),
        pl.col("date").dt.year().alias("cal_year"),
        pl.col("date").dt.month().alias("cal_month"),
    ])
    .with_columns([
        (
            (pl.col("iso_year") != pl.col("iso_year").shift(1))
            | (pl.col("iso_week") != pl.col("iso_week").shift(1))
        ).fill_null(True).alias("rebal_weekly"),
        (
            (pl.col("cal_year") != pl.col("cal_year").shift(1))
            | (pl.col("cal_month") != pl.col("cal_month").shift(1))
        ).fill_null(True).alias("rebal_monthly"),
    ])
)

# 4. Load FF5 factors (aligned to t+2 to match forward_return)
ff_path = root_dir / "groups" / "grp_quant" / "database" / "research" / "ff5_factors" / "*.parquet"
ff5 = (
    pl.read_parquet(ff_path)
    .filter(pl.col("date").is_between(start, end + dt.timedelta(days=10)))
    .sort("date")
    .with_columns(pl.exclude("date").shift(-2))
)

rebal_configs = [
    ("Daily", set(dates), "#1f77b4"),
    ("Weekly", set(date_meta.filter(pl.col("rebal_weekly"))["date"].to_list()), "#ff7f0e"),
    ("Monthly", set(date_meta.filter(pl.col("rebal_monthly"))["date"].to_list()), "#2ca02c"),
]

summary_rows = []
cum_curves = {}

for freq_label, r_dates, color in rebal_configs:
    freq_slug = freq_label.lower()
    port_rets = simulate_with_drift(panel, r_dates)

    # Cumulative active log return plot
    cum_df = port_rets.select(
        "date", pl.col("return").log1p().cum_sum().mul(100.0).alias("cumulative_return")
    )
    cum_curves[freq_label] = (cum_df.to_pandas(), color)

    plt.figure(figsize=(10, 5))
    plt.plot(
        cum_curves[freq_label][0]["date"],
        cum_curves[freq_label][0]["cumulative_return"],
        color=color,
        linewidth=1.5,
    )
    plt.title(
        f"{base_title} — {freq_label} Rebalance ({target_active_risk:.0%} Target Risk)",
        fontweight="bold",
        pad=15,
    )
    plt.ylabel("Cumulative Active Log Return (%)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(results_folder / f"cumulative_returns_{freq_slug}.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Summary metrics
    ann_ret = float(port_rets["return"].mean() * 252.0)
    ann_vol = float(port_rets["return"].std() * np.sqrt(252.0))
    ir = ann_ret / ann_vol if ann_vol > 0 else np.nan
    wealth = (1.0 + port_rets["return"]).cum_prod()
    max_dd = float(((wealth / wealth.cum_max()) - 1.0).min())
    ann_to = float(port_rets["turnover"].mean() * 252.0)

    row_dict = {
        "Rebalance": freq_label,
        "Mean Active Return": f"{ann_ret:.2%}",
        "Active Volatility": f"{ann_vol:.2%}",
        "Information Ratio": f"{ir:.2f}",
        "Max Drawdown": f"{max_dd:.2%}",
        "Ann. Turnover (2-Way)": f"{ann_to:.1%}",
    }
    summary_rows.append(row_dict)

    save_table_image(
        pd.DataFrame([row_dict]),
        f"{base_title} — {freq_label} Rebalance Results",
        results_folder / f"summary_table_{freq_slug}.png",
        fig_width=11.0,
    )

    # FF5 Regression (Daily %)
    reg_data = (
        port_rets.join(ff5, on="date", how="left")
        .drop_nulls(["return", "mkt_rf", "smb", "hml", "rmw", "cma"])
        .with_columns([
            (pl.col("return") * 100.0).alias("active_return"),
            (pl.col("mkt_rf") * 100.0).alias("mkt_rf"),
            (pl.col("smb") * 100.0).alias("smb"),
            (pl.col("hml") * 100.0).alias("hml"),
            (pl.col("rmw") * 100.0).alias("rmw"),
            (pl.col("cma") * 100.0).alias("cma"),
        ])
    )
    ols_res = smf.ols("active_return ~ mkt_rf + smb + hml + rmw + cma", reg_data.to_pandas()).fit()
    reg_pd = pd.DataFrame({
        "Variable": ols_res.params.index,
        "Coefficient": [f"{v:.4f}" for v in ols_res.params.values],
        "T-stat": [f"{v:.4f}" for v in ols_res.tvalues.values],
    })
    print(f"\n=== Long-Short {freq_label} FF5 Regression (Daily %) ===")
    print(reg_pd.to_string(index=False))
    save_table_image(
        reg_pd,
        f"{base_title} ({freq_label}) — FF5 Regression (Daily %)",
        results_folder / f"regression_table_{freq_slug}.png",
        fig_width=8.0,
    )

# Combined Daily, Weekly & Monthly summary table and overlay chart
combined_summary_pd = pd.DataFrame(summary_rows)
print("\n=== OOS Long-Short Daily, Weekly & Monthly Summary (with Drift) ===")
print(combined_summary_pd.to_string(index=False))
combined_summary_pd.to_csv(results_folder / "summary_daily_weekly_monthly.csv", index=False)
save_table_image(
    combined_summary_pd,
    f"{base_title} — Daily, Weekly & Monthly Results (with Drift)",
    results_folder / "summary_table_combined.png",
    fig_width=11.0,
)

plt.figure(figsize=(10, 5))
for freq_label, (df_pd, color) in cum_curves.items():
    plt.plot(df_pd["date"], df_pd["cumulative_return"], label=f"{freq_label} Rebalance", color=color, linewidth=1.6)
plt.title(f"{base_title} — Daily, Weekly & Monthly Cumulative Active Log Return", fontweight="bold", pad=15)
plt.ylabel("Cumulative Active Log Return (%)")
plt.legend(frameon=True)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(results_folder / "cumulative_returns_combined.png", dpi=300, bbox_inches="tight")
plt.close()

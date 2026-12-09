import datetime as dt
import os
from pathlib import Path

import matplotlib.pyplot as plt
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

# Parameters
start = dt.date(2016, 1, 1)
end = dt.date(2018, 12, 31)
signal_name = "sf_deleveraging_9_floored_net_debt_dd120_ma21_neut_full_univ"
signal_name_title = (
    "SF De-leveraging IX — 120d Barra-Neut Floored Net-Debt DD "
    "(21d Baseline Avg) + Full-Universe Alpha=0 (2016-2018 Train)"
)
target_active_risk = 0.05
results_folder = quant_root / "results" / "experiment_9_train_2016_2018"
results_folder.mkdir(parents=True, exist_ok=True)


def save_table_image(df: pd.DataFrame, title: str, filepath: Path):
    fig, ax = plt.subplots(figsize=(8, len(df) * 0.4 + 1.5))
    ax.axis("off")
    ax.axis("tight")
    ax.set_title(title, fontweight="bold", fontsize=12, pad=15)

    table = ax.table(
        cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f0f0f0")

    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


# 1. Load dynamic MVO active weights
weights_path = scripts_folder / "weights" / signal_name / str(target_active_risk) / "*.parquet"
weights = pl.read_parquet(weights_path)

# 2. Load 1-day forward returns (t+1 -> t+2) with gap guards
returns = (
    sfd.load_assets(
        start=start,
        end=end + dt.timedelta(days=10),
        columns=["date", "barrid", "return"],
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
    .select(["date", "barrid", "forward_return"])
)

# 3. Compute active portfolio returns
portfolio_returns = (
    weights.join(other=returns, on=["date", "barrid"], how="inner")
    .group_by("date")
    .agg(pl.col("forward_return").mul(pl.col("weight")).sum().alias("return"))
    .sort("date")
)

# 4. Plot cumulative active log returns
cumulative_returns = portfolio_returns.select(
    "date", pl.col("return").log1p().cum_sum().mul(100).alias("cumulative_return")
)

cum_rets_pd = cumulative_returns.to_pandas()
plt.figure(figsize=(10, 5))
plt.plot(
    cum_rets_pd["date"],
    cum_rets_pd["cumulative_return"],
    color="#1f77b4",
    linewidth=1.5,
)
plt.title(f"{signal_name_title} — Active MVO ({target_active_risk:.0%} Target Risk)", fontweight="bold", pad=15)
plt.ylabel("Cumulative Active Log Return (%)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(results_folder / "cumulative_returns.png", dpi=300, bbox_inches="tight")
plt.close()

# 5. Summary table (Annualized Active Return, Active Risk, Information Ratio)
summary = portfolio_returns.select(
    pl.col("return").mean().mul(252).alias("mean_return"),
    pl.col("return").std().mul(pl.lit(252).sqrt()).alias("volatility"),
).with_columns(pl.col("mean_return").truediv(pl.col("volatility")).alias("ir"))

summary_pd = summary.to_pandas()
summary_pd["mean_return"] = summary_pd["mean_return"].apply(lambda x: f"{x:.2%}")
summary_pd["volatility"] = summary_pd["volatility"].apply(lambda x: f"{x:.2%}")
summary_pd["ir"] = summary_pd["ir"].apply(lambda x: f"{x:.2f}")
summary_pd.columns = ["Mean Active Return", "Active Volatility", "Information Ratio"]

save_table_image(summary_pd, f"{signal_name_title} — Active MVO Results", results_folder / "summary_table.png")

# 6. Fama-French 5-Factor regression (aligned to t+2 to match forward_return)
ff_path = root_dir / "groups" / "grp_quant" / "database" / "research" / "ff5_factors" / "*.parquet"
ff5 = (
    pl.read_parquet(ff_path)
    .filter(pl.col("date").is_between(start, end + dt.timedelta(days=10)))
    .sort("date")
    .with_columns(pl.exclude("date").shift(-2))
)

regression_data = (
    portfolio_returns.join(other=ff5, on="date", how="left")
    .drop_nulls(["return", "mkt_rf", "smb", "hml", "rmw", "cma"])
    .with_columns(pl.exclude("date").mul(100))
    .rename({"return": "active_return"})
)

formula = "active_return ~ mkt_rf + smb + hml + rmw + cma"
results = smf.ols(formula, regression_data.to_pandas()).fit()

regression_summary = pl.DataFrame(
    {
        "variable": results.params.index,
        "coefficient": results.params.values,
        "tstat": results.tvalues.values,
    }
)

reg_pd = regression_summary.to_pandas()
reg_pd["coefficient"] = reg_pd["coefficient"].apply(lambda x: f"{x:.4f}")
reg_pd["tstat"] = reg_pd["tstat"].apply(lambda x: f"{x:.4f}")
reg_pd.columns = ["Variable", "Coefficient", "T-stat"]

save_table_image(reg_pd, f"{signal_name_title} — FF5 Regression (Daily %)", results_folder / "regression_table.png")

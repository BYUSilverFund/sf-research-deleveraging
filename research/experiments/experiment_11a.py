import datetime as dt
import json
import math
import os
from pathlib import Path

import numpy as np
import polars as pl
import sf_quant.data as sfd
import sf_quant.performance as sfp
from dotenv import load_dotenv
from numba import njit
from sf_backtester import BacktestDynamicConfig, BacktestDynamicRunner, SlurmConfig

load_dotenv()

os.environ["DATABASE"] = "development"
root_dir = Path(os.getenv("ROOT", "/home/grich27"))
quant_root = Path(os.getenv("PROJECT_ROOT", Path.cwd()))
scripts_folder = quant_root / "research" / "experiments"
results_folder = quant_root / "results" / "experiment_11_oos_2019_2026_long_only"
results_folder.mkdir(parents=True, exist_ok=True)

signal_name = "sf_deleveraging_11_oos_2019_2026_long_only"
signal_name_title = (
    "SF De-leveraging XI (OOS 2019-2026, LongOnly)"
)

target_active_risk = 0.05
n_cpus = 8
byu_email = os.getenv("BYU_EMAIL", "grich27@byu.edu")
ic_scale = 0.05

# Causal warmup before OOS start (2019-01-01):
# - warmup_start (2017-11-01): 60d sigma_E + 130d outer baseline shift prior to EMA warmup
# - ema_warmup_start (2018-10-01): ~60 trading days (~6 half-lives) of causal EMA warmup
warmup_start = dt.date(2017, 11, 1)
ema_warmup_start = dt.date(2018, 10, 1)
start = dt.date(2019, 1, 1)
end = dt.date(2026, 11, 1)

# Locked Experiment 10 hyperparameters (zero modifications)
price_filter = 5.0
vol_floor = 0.02

horizon = 120
baseline_window = 21
baseline_half_window = 10  # centers [t-130, t-110] around t-120
baseline_shift = horizon - baseline_half_window  # 110
baseline_min_samples = 15
max_outer_shift_cal_days = 230  # calendar-day guard for t - 130 outer edge

ema_half_life = 10.0  # 10 trading days (~2 weeks)
ema_max_gap_cal_days = 15  # reset EMA if a stock drops out for > 15 calendar days

FIN_REIT_COLS = [
    "USSLOWL_BANKS",
    "USSLOWL_DIVFIN",
    "USSLOWL_INSURNCE",
    "USSLOWL_LIFEINS",
    "USSLOWL_REALEST",
]


@njit
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@njit
def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@njit
def solve_merton_series(
    E_arr: np.ndarray,
    sig_E_arr: np.ndarray,
    D_arr: np.ndarray,
    r_arr: np.ndarray,
    T: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(E_arr)
    V_A_out = np.full(n, np.nan)
    sig_A_out = np.full(n, np.nan)
    conv_out = np.zeros(n, dtype=np.int8)

    v_prev = np.nan
    s_prev = np.nan
    sqrtT = math.sqrt(T)

    for i in range(n):
        E = E_arr[i]
        sig_E = sig_E_arr[i]
        D = D_arr[i]
        r = r_arr[i]

        if (
            np.isnan(E)
            or np.isnan(sig_E)
            or np.isnan(D)
            or np.isnan(r)
            or E <= 0.0
            or sig_E < 0.02
        ):
            v_prev, s_prev = np.nan, np.nan
            continue

        if D <= 1e-6:
            V_A_out[i] = E
            sig_A_out[i] = sig_E
            conv_out[i] = 1
            v_prev, s_prev = E, sig_E
            continue

        disc_D = D * math.exp(-r * T)

        if not np.isnan(v_prev) and v_prev > E and s_prev > 1e-5:
            V = v_prev
            s = s_prev
        else:
            V = E + disc_D
            s = sig_E * (E / V)

        converged = False
        for _ in range(40):
            d1 = (math.log(V / D) + (r + 0.5 * s * s) * T) / (s * sqrtT)
            d2 = d1 - s * sqrtT
            Nd1 = _norm_cdf(d1)
            Nd2 = _norm_cdf(d2)
            nd1 = _norm_pdf(d1)

            f1 = V * Nd1 - disc_D * Nd2 - E
            f2 = (V / E) * Nd1 * s - sig_E

            if max(abs(f1 / E), abs(f2)) < 1e-7:
                converged = True
                break

            j11 = Nd1
            j12 = V * nd1 * sqrtT
            j21 = (s / E) * (Nd1 + nd1 / (s * sqrtT))
            j22 = (V / E) * (Nd1 - (d2 * nd1) / s)

            det = j11 * j22 - j12 * j21
            if abs(det) < 1e-14:
                break

            dv = (j22 * f1 - j12 * f2) / det
            ds = (-j21 * f1 + j11 * f2) / det

            alpha = 1.0
            while (V - alpha * dv <= 1e-6 or s - alpha * ds <= 1e-6) and alpha > 1e-4:
                alpha *= 0.5

            V -= alpha * dv
            s -= alpha * ds

        if converged and V > 0.0 and s > 0.0:
            V_A_out[i] = V
            sig_A_out[i] = s
            conv_out[i] = 1
            v_prev, s_prev = V, s
        else:
            v_prev, s_prev = np.nan, np.nan

    return V_A_out, sig_A_out, conv_out


def invert_group(df_grp: pl.DataFrame) -> pl.DataFrame:
    v_a, sig_a, conv = solve_merton_series(
        df_grp["firm_E_m"].to_numpy(),
        df_grp["sigma_E"].to_numpy(),
        df_grp["D"].to_numpy(),
        df_grp["r"].to_numpy(),
        T=1.0,
    )
    return df_grp.with_columns([
        pl.Series("V_A", v_a),
        pl.Series("sigma_A", sig_a),
        pl.Series("converged", conv),
    ])


def neutralize_signal(
    df: pl.DataFrame,
    sig_col: str,
    exp_cols: list[str],
) -> pl.DataFrame:
    out_frames = []
    for _, grp in df.group_by("date", maintain_order=True):
        n = grp.height
        X = grp.select(exp_cols).fill_null(0.0).to_numpy()
        X_aug = np.column_stack([np.ones(n), X])

        y = grp[sig_col].to_numpy().astype(np.float64)
        resid = np.full(n, np.nan)
        valid = np.isfinite(y)
        if valid.sum() > X_aug.shape[1] + 10:
            beta, _, _, _ = np.linalg.lstsq(X_aug[valid], y[valid], rcond=None)
            r = y[valid] - X_aug[valid] @ beta
            std = np.nanstd(r, ddof=1)
            if std > 1e-12:
                resid[valid] = (r - np.nanmean(r)) / std

        out_frames.append(
            grp.select(["date", "barrid", "specific_risk", "predicted_beta"]).with_columns(
                pl.Series("score", resid).fill_nan(None)
            )
        )
    return pl.concat(out_frames)


# 1. Load daily assets, Fama-French risk-free rate, and active-scope quarterly fundamentals
assets = sfd.load_assets(
    start=warmup_start,
    end=end + dt.timedelta(days=10),
    columns=[
        "date",
        "barrid",
        "ticker",
        "price",
        "market_cap",
        "return",
        "specific_risk",
        "predicted_beta",
    ],
    in_universe=True,
)

ff_path = root_dir / "groups" / "grp_quant" / "database" / "research" / "ff5_factors" / "*.parquet"
ff = (
    pl.read_parquet(ff_path)
    .filter(pl.col("date").is_between(warmup_start, end))
    .select([
        "date",
        (252.0 * (1.0 + pl.col("rf")).log()).alias("r"),
    ])
    .sort("date")
)
print(
    f"FF5 risk-free coverage: {ff['date'].min()} -> {ff['date'].max()} "
    f"({ff.height} trading days)"
)

scope_file = root_dir / "groups" / "grp_quant" / "database" / "development" / "fundamentals_scope.json"
active_scope = Path(json.loads(scope_file.read_text())["active_scope"])
rel_scope = active_scope.relative_to("/grphome") if str(active_scope).startswith("/grphome") else active_scope
fund_q_parquets = sorted((root_dir / "groups" / rel_scope / "fundamentals_quarterly").rglob("*.parquet"))

gross_debt_expr = (
    pl.col("dlcq").fill_null(0.0).clip(lower_bound=0.0)
    + 0.5 * pl.col("dlttq").fill_null(0.0).clip(lower_bound=0.0)
)
cash_expr = pl.col("cheq").fill_null(0.0).clip(lower_bound=0.0)

ready_q = (
    pl.scan_parquet([str(p) for p in fund_q_parquets])
    .filter(
        (pl.col("currency") == "USD")
        & pl.col("atq").is_not_null()
        & pl.col("datadate").is_between(warmup_start - dt.timedelta(days=210), end)
    )
    .with_columns([
        pl.when(pl.col("rdq").is_not_null() & (pl.col("rdq") >= pl.col("datadate")))
        .then(pl.col("rdq").dt.offset_by("5d"))
        .when(pl.col("fqtr") == 4)
        .then(pl.col("datadate").dt.offset_by("90d"))
        .otherwise(pl.col("datadate").dt.offset_by("60d"))
        .alias("eff_date"),
        pl.max_horizontal(
            gross_debt_expr - 0.5 * cash_expr,
            0.25 * gross_debt_expr,
        ).alias("D"),
    ])
    .collect()
    .sort(["barrid", "eff_date", "datadate", "fyearq", "fqtr"])
    .unique(subset=["barrid", "eff_date"], keep="last")
    .select(["barrid", "gvkey", "eff_date", "D"])
)

base_df = (
    assets.filter(pl.col("date").is_between(warmup_start, end))
    .sort(["barrid", "date"])
    .with_columns([
        (pl.col("market_cap") / 1e6).alias("E_m"),
        pl.col("price").shift(1).over("barrid").alias("prev_price"),
        (
            (pl.col("return") / 100.0)
            .rolling_std(window_size=60, min_samples=60)
            .over("barrid")
            * np.sqrt(252.0)
        ).alias("sigma_E"),
    ])
    .join(ff, on="date", how="left")
    .sort("date")
    .with_columns(pl.col("r").forward_fill())
    .sort(["barrid", "date"])
    .join_asof(
        ready_q.sort(["barrid", "eff_date"]),
        left_on="date",
        right_on="eff_date",
        by="barrid",
        strategy="backward",
        tolerance="180d",
    )
    .with_columns([
        pl.when(pl.col("gvkey").is_not_null())
        .then(pl.col("E_m").sum().over(["date", "gvkey"]))
        .otherwise(pl.col("E_m"))
        .alias("firm_E_m")
    ])
    .filter(
        (pl.col("prev_price") > price_filter)
        & pl.col("D").is_not_null()
        & pl.col("sigma_E").is_not_null()
        & (pl.col("sigma_E") >= vol_floor)
        & pl.col("r").is_not_null()
        & (pl.col("firm_E_m") > 0.0)
    )
    .sort(["barrid", "date"])
)

# 2. Invert Merton structural model and compute Distance-to-Default (DD)
conv_df = (
    base_df.group_by("barrid", maintain_order=True)
    .map_groups(invert_group)
    .filter(pl.col("converged") == 1)
    .with_columns(
        pl.when(pl.col("D") > 1e-6)
        .then(
            ((pl.col("V_A") / pl.col("D")).log() + (pl.col("r") - 0.5 * pl.col("sigma_A").pow(2)))
            / pl.col("sigma_A")
        )
        .otherwise(None)
        .alias("DD")
    )
    .sort(["barrid", "date"])
)

# 3. Compute DD_t minus 21-day trailing-average baseline over [t-130, t-110] with calendar gap guard
outer_cal_gap = (
    pl.col("date") - pl.col("date").shift(horizon + baseline_half_window).over("barrid")
).dt.total_days()

panel = (
    conv_df.with_columns(
        pl.col("DD")
        .rolling_mean(window_size=baseline_window, min_samples=baseline_min_samples)
        .over("barrid")
        .alias("dd_ma21")
    )
    .with_columns(
        pl.when(outer_cal_gap <= max_outer_shift_cal_days)
        .then(pl.col("DD") - pl.col("dd_ma21").shift(baseline_shift).over("barrid"))
        .otherwise(None)
        .alias("raw_dd_120d")
    )
    .filter(pl.col("date").is_between(ema_warmup_start, end))
)

# 4. Load all Barra style + industry exposures (from EMA warmup start through end) and exclude Financials/REITs
exp_dir = root_dir / "groups" / "grp_quant" / "database" / "research" / "exposures"
first_exp_file = next(exp_dir.glob("*.parquet"))
all_exp_cols = pl.scan_parquet(first_exp_file).collect_schema().names()
barra_cols = [c for c in all_exp_cols if c.startswith("USSLOWL_")]
neut_exp_cols = [c for c in barra_cols if c not in FIN_REIT_COLS]

exposures = sfd.load_exposures(
    start=ema_warmup_start,
    end=end,
    columns=["date", "barrid"] + barra_cols,
    in_universe=True,
)

panel = (
    panel.join(exposures, on=["date", "barrid"], how="inner")
    .with_columns(
        pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in FIN_REIT_COLS]).alias("fin_reit_exp")
    )
    .filter(pl.col("fin_reit_exp") < 0.5)
)

# 5. Cross-sectional 1%/99% winsorization, z-scoring, and Barra OLS neutralization
clipped = pl.col("raw_dd_120d").clip(
    pl.col("raw_dd_120d").quantile(0.01).over("date"),
    pl.col("raw_dd_120d").quantile(0.99).over("date"),
)
panel = panel.with_columns(
    ((clipped - clipped.mean().over("date")) / clipped.std().over("date")).alias("dd_120d")
).sort(["date", "barrid"])

signal_df = neutralize_signal(panel, "dd_120d", neut_exp_cols)

# 5b. Causal 10-day half-life EMA smoothing per barrid (reset on >15d gaps) + daily re-standardization
ema_df = (
    signal_df.filter(
        pl.col("score").is_finite()
        & pl.col("specific_risk").is_finite()
        & pl.col("predicted_beta").is_finite()
    )
    .sort(["barrid", "date"])
    .with_columns(
        (
            (pl.col("date") - pl.col("date").shift(1).over("barrid"))
            .dt.total_days()
            .fill_null(0)
            > ema_max_gap_cal_days
        )
        .cum_sum()
        .over("barrid")
        .alias("ema_segment")
    )
    .with_columns(
        pl.col("score")
        .ewm_mean(half_life=ema_half_life, adjust=True, min_samples=1)
        .over(["barrid", "ema_segment"])
        .alias("score_ema_raw")
    )
    .with_columns(
        (
            (pl.col("score_ema_raw") - pl.col("score_ema_raw").mean().over("date"))
            / pl.col("score_ema_raw").std().over("date")
        ).alias("score_ema")
    )
    # Slice strictly to the 2019-2026 out-of-sample test window after causal EMA warmup
    .filter(pl.col("date").is_between(start, end))
)

ac_df = (
    ema_df.sort(["barrid", "date"])
    .with_columns([
        pl.col("score").shift(1).over(["barrid", "ema_segment"]).alias("prev_score"),
        pl.col("score_ema").shift(1).over(["barrid", "ema_segment"]).alias("prev_score_ema"),
    ])
    .filter(pl.col("prev_score").is_finite() & pl.col("prev_score_ema").is_finite())
)
raw_ac = ac_df.select(pl.corr("score", "prev_score")).item()
ema_ac = ac_df.select(pl.corr("score_ema", "prev_score_ema")).item()
print(
    f"OOS Causal EMA (half_life={ema_half_life}d) | "
    f"1-day signal autocorrelation: raw={raw_ac:.4f} -> ema={ema_ac:.4f}"
)

scored_alphas = (
    ema_df.filter(pl.col("score_ema").is_finite())
    .with_columns(
        (ic_scale * (pl.col("specific_risk") / 100.0) * pl.col("score_ema")).alias("alpha")
    )
    .select(["date", "barrid", "alpha", "predicted_beta"])
    .drop_nulls()
    .sort(["date", "barrid"])
)

# 6. Backfill alpha = 0.0 for omitted tradable in_universe stocks on active signal dates
valid_dates = scored_alphas.select("date").unique()

full_universe = (
    assets.filter(pl.col("date").is_between(warmup_start, end))
    .sort(["barrid", "date"])
    .with_columns(pl.col("price").shift(1).over("barrid").alias("prev_price"))
    .join(valid_dates, on="date", how="semi")
    .filter(
        (pl.col("prev_price") > price_filter)
        & pl.col("predicted_beta").is_finite()
    )
    .select(["date", "barrid", "predicted_beta"])
    .unique(subset=["date", "barrid"], keep="last")
)

final_alphas = (
    full_universe.join(
        scored_alphas.select(["date", "barrid", "alpha"]),
        on=["date", "barrid"],
        how="left",
    )
    .with_columns(pl.col("alpha").fill_null(0.0))
    .select(["date", "barrid", "alpha", "predicted_beta"])
    .drop_nulls()
    .sort(["date", "barrid"])
)

daily_counts = final_alphas.group_by("date").agg([
    pl.len().alias("total_n"),
    (pl.col("alpha") != 0.0).sum().alias("active_signal_n"),
])
print(
    f"OOS Active dates: {daily_counts.height} "
    f"({daily_counts['date'].min()} -> {daily_counts['date'].max()}) | "
    f"Avg full universe/day: {daily_counts['total_n'].mean():.1f} | "
    f"Avg non-zero alpha/day: {daily_counts['active_signal_n'].mean():.1f}"
)

# 7. Generate OOS Rank IC chart on active signal cross-section (t+1 -> t+2 forward returns with gap guards)
forward_returns = (
    assets.sort(["barrid", "date"])
    .with_columns([
        (pl.col("return").shift(-2).over("barrid") / 100.0).alias("return"),
        (pl.col("date").shift(-1).over("barrid") - pl.col("date")).dt.total_days().alias("exec_cal_days"),
        (pl.col("date").shift(-2).over("barrid") - pl.col("date").shift(-1).over("barrid")).dt.total_days().alias("fwd_cal_days"),
    ])
    .filter(
        pl.col("date").is_between(start, end)
        & pl.col("return").is_not_null()
        & (pl.col("exec_cal_days") <= 5)
        & (pl.col("fwd_cal_days") <= 5)
    )
    .select(["date", "barrid", "return"])
)

ics = sfp.generate_alpha_ics(
    alphas=scored_alphas.select(["date", "barrid", "alpha"]),
    rets=forward_returns,
    method="rank",
    window=22,
)

sfp.generate_ic_chart(
    ics=ics,
    title=f"{signal_name_title} Cumulative IC (Active Signal Slice)",
    ic_type="Rank",
    file_name=results_folder / "rank_ic_chart.png",
)

# 8. Save shared OOS alpha parquet (reused by experiment_12a.py) and submit LongOnly MVO backtest
temp_folder = scripts_folder / "temp"
temp_folder.mkdir(parents=True, exist_ok=True)
alpha_path = temp_folder / "alphas_sf_deleveraging_oos_2019_2026_exp10_locked.parquet"
final_alphas.write_parquet(alpha_path)
print(f"Saved shared OOS alpha parquet: {alpha_path}")

slurm_config = SlurmConfig(n_cpus=n_cpus, mem="32G", time="08:00:00")
backtest_config = BacktestDynamicConfig(
    signal_name=signal_name,
    data_path=str(alpha_path),
    target_active_risk=target_active_risk,
    active_weights=True,
    project_root=str(quant_root),
    byu_email=byu_email,
    constraints=["ZeroInvestment", "ZeroBeta", "LongOnly"],
    slurm=slurm_config,
    output_dir=str(scripts_folder / "weights" / signal_name / str(target_active_risk)),
    logs_dir=str(scripts_folder / "logs" / signal_name / str(target_active_risk)),
)

BacktestDynamicRunner(backtest_config).submit()
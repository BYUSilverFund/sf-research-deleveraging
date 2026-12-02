import datetime as dt
import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import sf_quant.data as sfd
from dotenv import load_dotenv
from numba import njit

load_dotenv()

os.environ["DATABASE"] = "development"
root_dir = Path(os.getenv("ROOT", "/home/grich27"))
results_folder = Path("results/experiment_1_train_2016_2018")
results_folder.mkdir(parents=True, exist_ok=True)

# Extra warmup for 60d realized vol + 120d signal shift before 2016-01-01
warmup_start = dt.date(2015, 2, 1)
start = dt.date(2016, 1, 1)
end = dt.date(2018, 12, 31)
price_filter = 5.0
vol_floor = 0.02

HORIZONS = {
    20: 45,
    60: 110,
    120: 210,
}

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


def winsor_zscore(col_name: str, out_name: str) -> pl.Expr:
    clipped = pl.col(col_name).clip(
        pl.col(col_name).quantile(0.01).over("date"),
        pl.col(col_name).quantile(0.99).over("date"),
    )
    return ((clipped - clipped.mean().over("date")) / clipped.std().over("date")).alias(out_name)


def neutralize_panel(
    df: pl.DataFrame,
    sig_cols: list[str],
    exp_cols: list[str],
) -> pl.DataFrame:
    out_frames = []
    for _, grp in df.group_by("date", maintain_order=True):
        n = grp.height
        X = grp.select(exp_cols).fill_null(0.0).to_numpy()
        X_aug = np.column_stack([np.ones(n), X])

        neut_cols = {}
        for col in sig_cols:
            y = grp[col].to_numpy().astype(np.float64)
            resid = np.full(n, np.nan)
            valid = np.isfinite(y)
            if valid.sum() > X_aug.shape[1] + 10:
                beta, _, _, _ = np.linalg.lstsq(X_aug[valid], y[valid], rcond=None)
                r = y[valid] - X_aug[valid] @ beta
                std = np.nanstd(r, ddof=1)
                if std > 1e-12:
                    resid[valid] = (r - np.nanmean(r)) / std
            neut_cols[f"{col}_neut"] = resid

        out_frames.append(
            grp.select(["date", "barrid", "fwd_ret_1d", "fwd_ret_20d"] + sig_cols).with_columns(
                [pl.Series(k, v).fill_nan(None) for k, v in neut_cols.items()]
            )
        )
    return pl.concat(out_frames)


def save_diagnostics_table(df: pl.DataFrame, title: str, filepath: Path) -> None:
    headers = [
        "Horizon",
        "Component",
        "Mode",
        "Valid Days",
        "Mean 1d IC",
        "Ann. ICIR",
        "1d T-Stat",
        "% Pos Days",
        "Mean 20d IC",
    ]

    cell_text = []
    tstats = []
    for row in df.iter_rows(named=True):
        tstat = row["tstat_1d"]
        tstats.append(tstat)
        cell_text.append([
            row["horizon"],
            row["component"],
            row["mode"],
            f"{row['n_days']:,}",
            f"{row['mean_ic_1d']:+.5f}" if np.isfinite(row["mean_ic_1d"]) else "N/A",
            f"{row['ann_icir_1d']:+.2f}" if np.isfinite(row["ann_icir_1d"]) else "N/A",
            f"{tstat:+.2f}" if np.isfinite(tstat) else "N/A",
            f"{row['pct_pos_1d']:.1f}%" if np.isfinite(row["pct_pos_1d"]) else "N/A",
            f"{row['mean_ic_20d']:+.5f}" if np.isfinite(row["mean_ic_20d"]) else "N/A",
        ])

    n_rows = len(cell_text)
    fig, ax = plt.subplots(figsize=(11.5, n_rows * 0.34 + 1.4))
    ax.axis("off")
    ax.set_title(title, fontweight="bold", fontsize=13, pad=14, color="#1a1a1a")

    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.55)

    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1f3a5f")
            cell.set_text_props(weight="bold", color="white")
        else:
            t_val = tstats[r - 1]
            if r == 1:
                cell.set_facecolor("#e6f4ea")
                cell.set_text_props(weight="bold", color="#0f5132")
            elif np.isfinite(t_val) and t_val >= 2.0:
                cell.set_facecolor("#f1f8f3")
            elif np.isfinite(t_val) and t_val < 0:
                cell.set_facecolor("#fdf2f2" if r % 2 == 1 else "#fae8e8")
            else:
                cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f6f8fa")

    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()


# 1. Load daily assets, risk-free rate, and active-scope quarterly fundamentals
assets = sfd.load_assets(
    start=warmup_start,
    end=end + dt.timedelta(days=35),
    columns=["date", "barrid", "price", "market_cap", "return"],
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

scope_file = root_dir / "groups" / "grp_quant" / "database" / "development" / "fundamentals_scope.json"
active_scope = Path(json.loads(scope_file.read_text())["active_scope"])
rel_scope = active_scope.relative_to("/grphome") if str(active_scope).startswith("/grphome") else active_scope
fund_q_parquets = sorted((root_dir / "groups" / rel_scope / "fundamentals_quarterly").rglob("*.parquet"))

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
        (
            pl.col("dlcq").fill_null(0.0).clip(lower_bound=0.0)
            + 0.5 * pl.col("dlttq").fill_null(0.0).clip(lower_bound=0.0)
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

# 2. Invert Merton structural model and compute latent states
conv_df = (
    base_df.group_by("barrid", maintain_order=True)
    .map_groups(invert_group)
    .filter(pl.col("converged") == 1)
    .with_columns([
        (pl.col("D") / pl.col("V_A")).alias("D_over_VA"),
        pl.col("sigma_A").log().alias("ln_sigma_A"),
        pl.when(pl.col("D") > 1e-6)
        .then(
            ((pl.col("V_A") / pl.col("D")).log() + (pl.col("r") - 0.5 * pl.col("sigma_A").pow(2)))
            / pl.col("sigma_A")
        )
        .otherwise(None)
        .alias("DD"),
    ])
    .sort(["barrid", "date"])
)

# 3. Compute multi-horizon raw signals (20d, 60d, 120d) with calendar gap guards
shift_exprs = []
for h, max_days in HORIZONS.items():
    cal_gap = (pl.col("date") - pl.col("date").shift(h).over("barrid")).dt.total_days()
    shift_exprs.extend([
        pl.when(cal_gap <= max_days)
        .then(-(pl.col("D_over_VA") - pl.col("D_over_VA").shift(h).over("barrid")))
        .otherwise(None)
        .alias(f"raw_delev_{h}d"),
        pl.when(cal_gap <= max_days)
        .then(-(pl.col("ln_sigma_A") - pl.col("ln_sigma_A").shift(h).over("barrid")))
        .otherwise(None)
        .alias(f"raw_volcomp_{h}d"),
        pl.when(cal_gap <= max_days)
        .then(pl.col("DD") - pl.col("DD").shift(h).over("barrid"))
        .otherwise(None)
        .alias(f"raw_dd_{h}d"),
    ])

panel = conv_df.with_columns(shift_exprs).filter(pl.col("date").is_between(start, end))

# 4. Load all Barra style + industry exposures on [start, end] and exclude Financials/REITs
exp_dir = root_dir / "groups" / "grp_quant" / "database" / "research" / "exposures"
first_exp_file = next(exp_dir.glob("*.parquet"))
all_exp_cols = pl.scan_parquet(first_exp_file).collect_schema().names()
barra_cols = [c for c in all_exp_cols if c.startswith("USSLOWL_")]
neut_exp_cols = [c for c in barra_cols if c not in FIN_REIT_COLS]

exposures = sfd.load_exposures(
    start=start,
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

# 5. Cross-sectional winsorization & z-scoring for each component + 50/50 composite
z_exprs = []
for h in HORIZONS:
    z_exprs.extend([
        winsor_zscore(f"raw_delev_{h}d", f"delev_{h}d"),
        winsor_zscore(f"raw_volcomp_{h}d", f"volcomp_{h}d"),
        winsor_zscore(f"raw_dd_{h}d", f"dd_{h}d"),
    ])

panel = panel.with_columns(z_exprs)

comp_exprs = []
for h in HORIZONS:
    raw_comp = 0.5 * pl.col(f"delev_{h}d") + 0.5 * pl.col(f"volcomp_{h}d")
    comp_exprs.append(
        ((raw_comp - raw_comp.mean().over("date")) / raw_comp.std().over("date")).alias(f"composite_{h}d")
    )

panel = panel.with_columns(comp_exprs)

raw_sig_cols = [
    f"{comp}_{h}d"
    for h in HORIZONS
    for comp in ("delev", "volcomp", "dd", "composite")
]

# 6. Align t+1 -> t+2 (1d) and t+1 -> t+21 (20d) forward returns with gap guards
forward_returns = (
    assets.sort(["barrid", "date"])
    .with_columns([
        (pl.col("return").shift(-2).over("barrid") / 100.0).alias("fwd_ret_1d"),
        (
            (1.0 + pl.col("return") / 100.0)
            .log()
            .rolling_sum(window_size=20, min_samples=20)
            .over("barrid")
            .shift(-21)
            .over("barrid")
            .exp()
            - 1.0
        ).alias("fwd_ret_20d"),
        (pl.col("date").shift(-1).over("barrid") - pl.col("date")).dt.total_days().alias("exec_cal_days"),
        (pl.col("date").shift(-2).over("barrid") - pl.col("date").shift(-1).over("barrid")).dt.total_days().alias("fwd_1d_days"),
        (pl.col("date").shift(-21).over("barrid") - pl.col("date").shift(-1).over("barrid")).dt.total_days().alias("fwd_20d_days"),
    ])
    .with_columns([
        pl.when((pl.col("exec_cal_days") <= 5) & (pl.col("fwd_1d_days") <= 5))
        .then(pl.col("fwd_ret_1d"))
        .otherwise(None)
        .alias("fwd_ret_1d"),
        pl.when((pl.col("exec_cal_days") <= 5) & (pl.col("fwd_20d_days") <= 45))
        .then(pl.col("fwd_ret_20d"))
        .otherwise(None)
        .alias("fwd_ret_20d"),
    ])
    .filter(pl.col("date").is_between(start, end))
    .select(["date", "barrid", "fwd_ret_1d", "fwd_ret_20d"])
)

panel = panel.join(forward_returns, on=["date", "barrid"], how="inner").sort(["date", "barrid"])

# 7. Cross-sectional Barra style + industry neutralization
eval_df = neutralize_panel(panel, raw_sig_cols, neut_exp_cols)

# 8. Compute daily cross-sectional Rank IC diagnostics
rows = []
for h in HORIZONS:
    for comp in ("delev", "volcomp", "dd", "composite"):
        for mode, suffix in (("Raw", ""), ("Barra-Neut", "_neut")):
            col = f"{comp}_{h}d{suffix}"

            ic_1d_df = (
                eval_df.filter(pl.col(col).is_finite() & pl.col("fwd_ret_1d").is_finite())
                .group_by("date")
                .agg([
                    pl.corr(col, "fwd_ret_1d", method="spearman").alias("ic_1d"),
                    pl.len().alias("n_obs"),
                ])
                .filter((pl.col("n_obs") >= 20) & pl.col("ic_1d").is_finite())
            )

            ic_20d_df = (
                eval_df.filter(pl.col(col).is_finite() & pl.col("fwd_ret_20d").is_finite())
                .group_by("date")
                .agg([
                    pl.corr(col, "fwd_ret_20d", method="spearman").alias("ic_20d"),
                    pl.len().alias("n_obs"),
                ])
                .filter((pl.col("n_obs") >= 20) & pl.col("ic_20d").is_finite())
            )

            ic_1d = ic_1d_df["ic_1d"].to_numpy()
            ic_20d = ic_20d_df["ic_20d"].to_numpy()
            n_days = len(ic_1d)
            mean_1d = float(np.mean(ic_1d)) if n_days > 0 else np.nan
            std_1d = float(np.std(ic_1d, ddof=1)) if n_days > 1 else np.nan
            tstat_1d = mean_1d / (std_1d / np.sqrt(n_days)) if std_1d > 0 else np.nan
            ann_icir_1d = (mean_1d / std_1d) * np.sqrt(252.0) if std_1d > 0 else np.nan
            mean_20d = float(np.mean(ic_20d)) if len(ic_20d) > 0 else np.nan

            rows.append({
                "horizon": f"{h}d",
                "component": comp,
                "mode": mode,
                "n_days": n_days,
                "mean_ic_1d": round(mean_1d, 5),
                "ann_icir_1d": round(ann_icir_1d, 2),
                "tstat_1d": round(tstat_1d, 2),
                "pct_pos_1d": round(float(np.mean(ic_1d > 0) * 100.0), 1) if n_days > 0 else np.nan,
                "mean_ic_20d": round(mean_20d, 5),
            })

summary_df = pl.DataFrame(rows).sort(["tstat_1d"], descending=True, nulls_last=True)
summary_df.write_csv(results_folder / "diagnostics_ic_summary.csv")

save_diagnostics_table(
    summary_df,
    "SF De-leveraging I — Multi-Horizon & Barra-Neutral Rank IC Diagnostics (2016–2018 Train)",
    results_folder / "diagnostics_ic_summary.png",
)
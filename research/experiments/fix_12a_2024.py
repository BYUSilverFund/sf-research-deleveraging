import datetime as dt
from pathlib import Path
import cvxpy as cp
import numpy as np
import polars as pl
import sf_quant.data as sfd

alpha_path = Path("research/experiments/temp/alphas_sf_deleveraging_oos_2019_2026_exp10_locked.parquet")
out_dir = Path("research/experiments/weights/sf_deleveraging_12_oos_2019_2026_long_short/0.05")
ref_schema = pl.read_parquet(out_dir / "2023.parquet").schema

df24 = (
    pl.read_parquet(alpha_path)
    .filter(pl.col("date").is_between(dt.date(2024, 1, 1), dt.date(2024, 12, 31)))
    .sort(["date", "barrid"])
)
dates = sorted(df24["date"].unique().to_list())
print(f"Solving 2024 ({len(dates)} trading days)...", flush=True)

frames = []
fallback_dates = []

for i, d in enumerate(dates, 1):
    sub = df24.filter(pl.col("date") == d).sort("barrid")
    barrids = sub["barrid"].to_list()
    alphas = sub["alpha"].to_numpy()
    betas = sub["predicted_beta"].to_numpy()
    f_exp, f_cov, spec_risk = sfd.construct_factor_model_components(date_=d, barrids=barrids)

    n_assets = len(barrids)
    h = cp.Variable(n_assets)
    factor_loadings = f_exp.T @ h
    factor_variance = cp.quad_form(factor_loadings, f_cov)
    specific_variance = cp.sum(cp.multiply(spec_risk, cp.square(h)))
    te_constraint = (factor_variance + specific_variance) <= (0.05 ** 2)

    problem = cp.Problem(
        cp.Maximize(alphas @ h),
        [te_constraint, cp.sum(h) == 0.0, betas @ h == 0.0],
    )

    solved = False
    try:
        problem.solve(solver="CLARABEL")
        solved = problem.status in ["optimal", "optimal_inaccurate"] and h.value is not None
    except Exception:
        solved = False

    if not solved:
        problem.solve(solver="SCS", eps=1e-6, max_iters=20000)
        fallback_dates.append(d)

    optimal_h = np.asarray(h.value, dtype=np.float64)
    act_fac_load = f_exp.T @ optimal_h
    realized_risk = float(np.sqrt(max(0.0, act_fac_load.T @ f_cov @ act_fac_load + np.sum(spec_risk * np.square(optimal_h)))))

    dual = np.asarray(te_constraint.dual_value) if te_constraint.dual_value is not None else np.array([])
    gamma = float(2.0 * dual.item()) if (dual.size == 1 and np.isfinite(dual.item())) else 0.0

    day_df = pl.DataFrame({
        "date": [d] * n_assets,
        "barrid": barrids,
        "weight": optimal_h,
        "gamma": [gamma] * n_assets,
        "active_risk": [realized_risk] * n_assets,
    }).select(list(ref_schema.keys())).cast(ref_schema)
    frames.append(day_df)

    if i % 50 == 0 or i == len(dates):
        print(f"  Completed {i}/{len(dates)} days (SCS fallbacks so far: {len(fallback_dates)})", flush=True)

out_path = out_dir / "2024.parquet"
pl.concat(frames).write_parquet(out_path)
print("Saved:", out_path, "| SCS fallback dates:", fallback_dates, flush=True)

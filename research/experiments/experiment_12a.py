import os
from pathlib import Path

from dotenv import load_dotenv
from sf_backtester import BacktestDynamicConfig, BacktestDynamicRunner, SlurmConfig

load_dotenv()

os.environ["DATABASE"] = "development"
quant_root = Path(os.getenv("PROJECT_ROOT", Path.cwd()))
scripts_folder = quant_root / "research" / "experiments"
results_folder = quant_root / "results" / "experiment_12_oos_2019_2026_long_short"
results_folder.mkdir(parents=True, exist_ok=True)

signal_name = "sf_deleveraging_12_oos_2019_2026_long_short"
target_active_risk = 0.05
n_cpus = 8
byu_email = os.getenv("BYU_EMAIL", "grich27@byu.edu")

# Reuse the exact locked OOS alpha parquet created by experiment_11a.py
alpha_path = scripts_folder / "temp" / "alphas_sf_deleveraging_oos_2019_2026_exp10_locked.parquet"
if not alpha_path.exists():
    raise FileNotFoundError(
        f"Shared OOS alpha parquet not found at {alpha_path}. "
        "Run experiment_11a.py first to generate it."
    )

slurm_config = SlurmConfig(n_cpus=n_cpus, mem="32G", time="08:00:00")
backtest_config = BacktestDynamicConfig(
    signal_name=signal_name,
    data_path=str(alpha_path),
    target_active_risk=target_active_risk,
    active_weights=True,
    project_root=str(quant_root),
    byu_email=byu_email,
    constraints=["ZeroInvestment", "ZeroBeta"],
    slurm=slurm_config,
    output_dir=str(scripts_folder / "weights" / signal_name / str(target_active_risk)),
    logs_dir=str(scripts_folder / "logs" / signal_name / str(target_active_risk)),
)

BacktestDynamicRunner(backtest_config).submit()
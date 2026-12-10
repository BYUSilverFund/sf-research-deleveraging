# Research Report

**Project Title:** Structural Merton De-Leveraging Signal (SF De-leveraging I–XII)  
**Author(s):** Stuart Fish & Grant Rich  
**Date:** December 10, 2026  
**Version:** 1.0 (Final Out-of-Sample Evaluation)  

---

## 1. Summary

This project develops and evaluates a structural credit de-leveraging equity signal ("SF De-leveraging") grounded in the Merton (1974) structural default framework. Using a Numba-accelerated 2D Newton-Raphson solver, the pipeline infers latent firm asset value ($V_A$) and asset volatility ($\sigma_A$) daily from equity market capitalization, realized equity volatility, and quarterly Compustat balance-sheet liabilities, then ranks non-financial U.S. equities by 120-trading-day improvements in Merton Distance-to-Default ($\Delta_{120\text{d}} DD$).

Across ten training-set iterations (2016–2018), structural refinements—extending the lookback from 20 to 120 days, neutralizing Barra style and industry exposures, adopting a haircut/floored net-debt default barrier, backfilling unselected benchmark stocks with $\alpha = 0.0$, averaging the lagged baseline over 21 days, and applying a causal 10-day EMA—lifted standalone `LongOnly` active Information Ratio (IR) from **-0.40** (Exp 1) to **+1.06** (Exp 10, $+5.69\%$ annualized active return, FF5 daily intercept $t = +2.18$).

However, locked out-of-sample (OOS) testing from January 2019 through October 2026 revealed severe regime decay after 2021. Both `LongOnly` (Exp 11) and unconstrained `Long/Short` (Exp 12) compounded strongly through the 2019–2021 credit recovery (peaking at $+9.9\%$ Monthly `LongOnly` and $+22.0\%$ Monthly `Long/Short` cumulative active log return) before reversing sharply during the 2022–2026 rate-hiking cycle and mega-cap quality/AI rotation. Over the full 2019–2026 OOS window (gross of costs, with buy-and-hold drift), Monthly `LongOnly` returned **-2.14%** annualized (**-0.40 IR**), while Monthly `Long/Short` finished essentially flat at **+0.24%** annualized (**+0.03 IR**).

**Resulting Action:** Reject the current specification for production deployment—both as a standalone `LongOnly` sleeve and as-is inside a multi-signal portfolio. Any future iteration must first address the signal's structural vulnerability to rising interest rates and negative profitability (`RMW`) exposure before testing incremental value in a multi-signal package.

### Key Metrics

| Metric | Value | Notes |
|------|------|------|
| Training IR (Exp 10, LongOnly Daily, 2016–2018) | +1.06 | +5.69% ann. active return, 5.36% vol, FF5 alpha $t = +2.18$ |
| OOS LongOnly IR (Exp 11, Monthly w/ Drift, 2019–2026) | -0.40 | -2.14% ann. active return, 5.34% vol, -25.32% max DD, 1,030.5% turnover |
| OOS Long/Short IR (Exp 12, Monthly w/ Drift, 2019–2026) | +0.03 | +0.24% ann. active return, 7.27% vol, -25.54% max DD, 4,160.2% turnover |

---

## 2. Data Requirements

**Sources**
- Internal BYU Silver Fund (`grp_quant`) `sf_quant` and `sf_backtester` database on the supercomputer.
- Daily equity prices, returns, market capitalizations, specific risk, predicted betas, and Barra USSLOWL style/industry exposures (daily assets table updated November 23, 2026).
- Quarterly Compustat fundamentals resolved dynamically via `/groups/grp_quant/database/development/fundamentals_scope.json` (`development-fundamentals-staging/run_4ae188a00e79cc0860bcbbfe/development/fundamentals_quarterly`; 114,137 rows spanning 2016-01-31 through 2026-10-31).
- Daily Fama-French 5-Factor (`mkt_rf`, `smb`, `hml`, `rmw`, `cma`) and risk-free rate (`rf`) series.

**Rate of Availability**
- Market data, Barra risk model exposures, and Fama-French factors: daily close.
- Compustat balance-sheet items (`dlcq`, `dlttq`, `cheq`, `rdq`): quarterly.

**Inputs Required**
- Firm-level equity market capitalization ($E$, summed across share classes by `gvkey`) and daily equity returns (for 60-trading-day annualized realized equity volatility $\sigma_E$).
- Short-term debt (`dlcq`), long-term debt (`dlttq`), cash and short-term investments (`cheq`), report date (`rdq`), and fiscal period end (`datadate`).
- Continuously compounded risk-free rate ($r$), Barra `specific_risk`, `predicted_beta`, and `USSLOWL_*` style/industry factor exposures.

**Preprocessing**
- **Point-in-Time Alignment Buffer:** Effective fundamental dates apply a 5-calendar-day buffer after earnings report dates (`rdq + 5d`), falling back to `datadate + 90d` for Q4 (`fqtr == 4`) and `datadate + 60d` for Q1–Q3 when `rdq` is null or earlier than `datadate`.
- **Universe Filters:** `prev_price > $5.00`, 60-day realized equity volatility $\ge 2.0\%$ (`vol_floor = 0.02`), USD reporting currency, and exclusion of Financials and Real Estate (sum of `USSLOWL_BANKS`, `USSLOWL_DIVFIN`, `USSLOWL_INSURNCE`, `USSLOWL_LIFEINS`, and `USSLOWL_REALEST` $< 0.5$).
- **Execution Lag & Gap Guards:** Signals formed at close of day $t$ are evaluated against $t+1 \to t+2$ forward returns (`shift(-2)`) with $\le 5$ calendar-day gap guards on both $t \to t+1$ and $t+1 \to t+2$ to prevent same-day close lookahead bias.
- **Cross-Sectional Standardization & Backfill:** Active-slice signals are winsorized at 1%/99%, orthogonalized daily via OLS against all non-financial/REIT Barra style and industry exposures, smoothed with a causal 10-day half-life EMA (resetting across gaps $> 15$ calendar days), and re-standardized daily. Omitted tradable benchmark constituents (Financials, REITs, zero-debt firms) are left-joined and assigned $\alpha = 0.0$ (~2,800 stocks/day).

---

## 3. Approach / System Design

**Conceptual Intuition**  
In the Merton structural credit model, equity is a European call option on firm assets $V_A$ with strike equal to the default barrier $D$ and maturity $T = 1.0$ year. Firms that actively pay down debt or compress asset volatility ($\sigma_A$) increase their Distance-to-Default ($DD$), reducing credit risk and driving equity re-rating as default premia narrow.

**Mathematical Framework (Locked Experiment 10 Specification)**  
At each trading close $t$, a Numba-accelerated 2D Newton-Raphson solver inverts equity value $E_t$ and 60-day realized equity volatility $\sigma_{E,t}$ for latent $(V_{A,t}, \sigma_{A,t})$:
$$E_t = V_{A,t}\Phi(d_1) - D_t e^{-rT}\Phi(d_2), \qquad \sigma_{E,t} = \left(\frac{V_{A,t}}{E_t}\right)\Phi(d_1)\sigma_{A,t}$$
where $d_1 = \frac{\ln(V_{A,t}/D_t) + (r + \frac{1}{2}\sigma_{A,t}^2)T}{\sigma_{A,t}\sqrt{T}}$, $d_2 = d_1 - \sigma_{A,t}\sqrt{T}$, and Distance-to-Default is $DD_t = d_2$.

- **Haircut Net-Debt Default Barrier (Exp 6):** $D_t = \max\!\left(D_{\text{gross}} - 0.5 \cdot \max(\text{cheq}, 0),\; 0.25 \cdot D_{\text{gross}}\right)$, where $D_{\text{gross}} = \max(\text{dlcq}, 0) + 0.5 \cdot \max(\text{dlttq}, 0)$.
- **21-Day Trailing Baseline Change (Exp 9):** $\Delta DD_t = DD_t - \frac{1}{21}\sum_{k=110}^{130} DD_{t-k}$ (with a 230-calendar-day contiguity guard on $t-130$).
- **Smoothed Grinold-Kahn Alpha (Exp 10):** $\alpha_t = 0.05 \cdot \sigma_{\text{spec}, t} \cdot z_{\text{EMA, 10d}, t}$, where $z_{\text{EMA, 10d}, t}$ is the cross-sectionally re-standardized 10-day half-life causal EMA of the Barra-neutralized $\Delta DD_t$ z-score.

**Portfolio Construction**  
Portfolios are constructed via Active Mean-Variance Optimization (`BacktestDynamicRunner`) targeting `target_active_risk = 0.05` (5.00% annualized tracking error) under `ZeroInvestment` and `ZeroBeta` constraints, tested both with (`LongOnly`: $w_{\text{active}} \ge -w_{\text{bench}}$) and without (`Long/Short`) the long-only lower bound. OOS backtests evaluate Daily, Weekly, and Monthly rebalancing with buy-and-hold portfolio drift between rebalance dates.

**Key Design Decisions & Tradeoffs**
- **120-Day Horizon vs. 20-Day Horizon:** Experiment 1c showed all 20-day variants turned negative after Barra neutralization due to 1-month short-term return reversal. Extending to 120 trading days captured genuine quarterly balance-sheet updates and lifted Barra-neutralized `dd` 1-day IC t-stat to $+2.65$ (Ann. ICIR $1.74$).
- **Haircut/Floored Net Debt vs. Unfloored Net Debt:** Unfloored net debt (Exp 4 & 5) caused $\ln(V_A / D_{\text{net}})$ discontinuities as $D_{\text{net}} \to 0^+$, collapsing `LongOnly` IR to $-0.44$ / $-0.46$. Applying a 50% cash haircut and 25% gross-debt floor bounded cash-driven log shifts to $\ln(4) = 1.39$ and eliminated boundary churn.
- **Full-Universe $\alpha = 0.0$ Backfill:** Experiment 7 confirmed that backfilling ~2,130 unselected benchmark constituents with $\alpha = 0.0$ accounted for 54% (+0.36 IR) of the Exp 2 $\to$ Exp 6 `LongOnly` improvement by restoring the benchmark funding pool.
- **Scrapping Convexity Weighting (Exp 8):** Multiplying $\Delta DD$ by $\exp(-\max(DD_{t-120}, 0)/2.5)$ squashed half the cross-section to $\le 0.013$ (since median floored $DD = 10.82$), concentrating Barra OLS into distressed micro-caps and flipping Rank IC to $-6.90$. All state-dependent convexity variants were scrapped.
- **EMA Smoothing (Exp 10):** Raising lag-1 z-score autocorrelation from $0.9890$ to $0.9994$ cut daily z-score RMS jitter by ~77%, trimming realized active volatility by 49 bps ($5.85\% \to 5.36\%$) and pushing training IR to $+1.06$.

---

## 4. Code Structure

The project is organized as a sequence of self-contained Polars/Numba signal-generation scripts (`*a.py`), active MVO backtest scripts (`*b.py`), and combined out-of-sample evaluation scripts executed on the BYU supercomputer (`grp_quant`).

```text
sf-deleveraging/
├── experiment_1a.py                # Exp 1: Baseline 20d delev + volcomp composite signal
├── experiment_1b.py                # Exp 1: LongOnly MVO backtest (2016-2018)
├── experiment_1c_diagnostics.py    # Multi-horizon (20d/60d/120d) & Barra-neutral IC diagnostics
├── experiment_2a.py / 2b.py        # Exp 2: 120d Barra-neutral DD (LongOnly)
├── experiment_3a.py / 3b.py        # Exp 3: 120d Barra-neutral DD (Long/Short)
├── experiment_4a.py / 4b.py        # Exp 4: Unfloored net-debt barrier (Restricted Univ, LongOnly)
├── experiment_5a.py / 5b.py        # Exp 5: Unfloored net-debt barrier + Full-Univ alpha=0.0
├── experiment_6a.py / 6b.py        # Exp 6: Haircut/floored net-debt barrier + Full-Univ alpha=0.0
├── experiment_7a.py / 7b.py        # Exp 7: Pure gross-debt control + Full-Univ alpha=0.0
├── experiment_8a.py                # Exp 8: State-dependent convexity weighting (scrapped after IC)
├── experiment_9a.py / 9b.py        # Exp 9: 21d trailing baseline [t-130, t-110]
├── experiment_10a.py / 10b.py      # Exp 10: Locked spec (+ causal 10d half-life EMA)
├── experiment_11_oos_2019_2026.py  # Exp 11: OOS LongOnly (Daily, Weekly, Monthly w/ drift)
├── experiment_12_oos_2019_2026.py  # Exp 12: OOS Long/Short (Daily, Weekly, Monthly w/ drift + SCS fallback)
├── data/
│   └── alphas_exp_*.parquet        # Intermediate daily alpha tables (date, barrid, alpha)
└── results/
    ├── exp_1_to_10_train/          # Training-set cumulative return, IC, summary & FF5 PNGs
    ├── exp_11_oos_longonly/        # OOS LongOnly plots & tables (daily/weekly/monthly/combined)
    └── exp_12_oos_longshort/       # OOS Long/Short plots & tables (daily/weekly/monthly/combined)
```

**Workflow & Execution**
1. **Signal Generation (`experiment_*a.py`):** Pulls daily assets and quarterly Compustat fundamentals, runs the Numba 2D Merton solver, computes Barra-neutralized scores and Grinold-Kahn alphas, logs Rank IC diagnostics, and writes `data/alphas_exp_*.parquet`.
2. **Active MVO Backtest (`experiment_*b.py`):** Loads the corresponding alpha parquet into `BacktestDynamicRunner` (5% target active risk), computes realized active returns, Fama-French 5-factor regressions, and exports summary tables and cumulative return plots to `results/`.
3. **Out-of-Sample Evaluation (`experiment_11_oos_2019_2026.py` & `experiment_12_oos_2019_2026.py`):** Runs the locked Experiment 10 signal pipeline over 2019–2026, solves daily/weekly/monthly active MVO weights with buy-and-hold drift between rebalances (incorporating an `SCS` solver fallback on compute nodes for 1 trading day in 2024 where `CLARABEL` encountered numerical ill-conditioning in unconstrained `Long/Short`), and saves all combined and frequency-specific outputs (`cumulative_returns_combined.jpg`, `cumulative_returns_{daily,weekly,monthly}.png`, `summary_table_{combined,daily,weekly,monthly}.png`, and `regression_table_{daily,weekly,monthly}.png`).

---

## 5. Results / Evaluation

All performance figures below are **gross of transaction costs**. All generated cumulative return charts, Rank IC plots, summary statistic tables, and Fama-French 5-factor regression tables are stored in `results/exp_1_to_10_train/`, `results/exp_11_oos_longonly/`, and `results/exp_12_oos_longshort/`.

**Training-Set Progression (Jan 2016–Dec 2018, Daily Rebalance, 5% Target Active Risk)**
- **Exp 1 (Baseline 20d Composite, LongOnly):** -1.99% annualized active return, 4.98% active volatility, -0.40 IR, cumulative Rank IC ~$-0.5$, FF5 daily intercept $-0.0061\%$ ($t = -0.59$), severe small-cap loading (`smb` $= +0.2980$, $t = +14.17$).
- **Exp 1c (Multi-Horizon Diagnostics):** `120d dd Barra-Neut` ranked #1 of 24 variants with $+0.00418$ mean 1d IC, $1.74$ annualized ICIR ($t = +2.65$, 54.3% positive days), and $+0.00920$ mean 20d IC.
- **Exp 2 (120d Barra-Neut DD, LongOnly):** +1.58% annualized active return, 5.41% volatility, +0.29 IR, cumulative Rank IC ~$+4.55$, FF5 intercept $+0.0102\%$ ($t = +0.83$), `smb` $= +0.3257$ ($t = +13.27$).
- **Exp 3 (120d Barra-Neut DD, Long/Short):** +6.42% annualized active return, 6.62% volatility, +0.97 IR, FF5 intercept $+0.0260\%$ ($t = +1.53$), `smb` cut 78% to $+0.0714$ ($t = +2.12$).
- **Exp 4 & Exp 5 (Unfloored Net Debt, LongOnly):** Despite lifting active-slice cumulative Rank IC to ~$+7.50$, near-zero $D_{\text{net}}$ outliers drove Exp 4 to -2.48% return (-0.44 IR) and Exp 5 (with full-universe $\alpha = 0.0$) to -2.89% return (-0.46 IR).
- **Exp 6 (Haircut/Floored Net Debt + Full-Univ $\alpha = 0.0$, LongOnly):** +5.77% annualized active return, 5.99% volatility, +0.96 IR, FF5 intercept $+0.0263\%$ ($t = +1.92$).
- **Exp 7 (Gross Debt Control + Full-Univ $\alpha = 0.0$, LongOnly):** +3.80% annualized active return, 5.84% volatility, +0.65 IR, FF5 intercept $+0.0184\%$ ($t = +1.39$), confirming a clean 54%/46% attribution split between full-universe funding and the haircut barrier.
- **Exp 8 (Convexity Weighting, $\tau = 2.5$):** Inverted active-slice cumulative Rank IC to $-3.40$ (trough $-6.90$); MVO backtest skipped and approach scrapped.
- **Exp 9 (+ 21d Trailing Baseline `[t-130, t-110]`, LongOnly):** +5.72% annualized active return, 5.85% volatility, +0.98 IR, FF5 intercept $+0.0273\%$ ($t = +2.05$).
- **Exp 10 (Locked Spec: + 10d Causal EMA, LongOnly):** +5.69% annualized active return, 5.36% volatility, **+1.06 IR**, $+12.5\%$ cumulative active log return (peak $+16.6\%$), FF5 intercept $+0.0267\%$ ($t = +2.18$), `smb` $= +0.3190$ ($t = +13.18$), `rmw` $= +0.0060$ ($t = +0.16$), `cma` $= +0.0666$ ($t = +1.51$).

**Out-of-Sample LongOnly (Jan 2019–Oct 2026, Exp 11, with Drift)**  
*Plots & tables stored in `results/exp_11_oos_longonly/` (`cumulative_returns_combined.jpg`, `summary_table_combined.png`, `regression_table_*.png`).*
- **Regime Path:** Cumulative active log returns peaked in late 2021 at $+5.2\%$ (Daily), $+7.2\%$ (Weekly), and $+9.9\%$ (Monthly), while active-slice cumulative Rank IC peaked near $+1.3$ before inverting to $-8.8$ by late 2026.
- **Daily Rebalance:** -2.89% mean active return, 5.32% active volatility, -0.54 IR, -25.93% max drawdown, 1,825.4% annualized 2-way turnover.
- **Weekly Rebalance:** -2.50% mean active return, 5.37% active volatility, -0.47 IR, -25.53% max drawdown, 1,303.3% annualized 2-way turnover.
- **Monthly Rebalance:** -2.14% mean active return, 5.34% active volatility, -0.40 IR, -25.32% max drawdown, 1,030.5% annualized 2-way turnover.
- **FF5 Factor Exposures (Daily %):** Intercept indistinguishable from zero across all frequencies ($-0.0052\%$, $t = -0.75$ Daily; $-0.0030\%$, $t = -0.43$ Monthly). Returns were dominated by structural `smb` ($+0.2222$ to $+0.2311$, $t \approx +20.0$), `mkt_rf` ($-0.0624$ to $-0.0666$, $t \approx -11.0$), `hml` ($-0.0660$ to $-0.0773$, $t \approx -7.0$ to $-8.1$), and `rmw` ($-0.0563$ to $-0.0708$, $t = -4.03$ to $-5.14$).

**Out-of-Sample Long/Short (Jan 2019–Oct 2026, Exp 12, with Drift)**  
*Plots & tables stored in `results/exp_12_oos_longshort/` (`cumulative_returns_combined.jpg`, `summary_table_combined.png`, `regression_table_*.png`).*
- **Regime Path:** Cumulative active log returns surged to $+21.5\%$ (Daily), $+22.4\%$ (Weekly), and $+22.0\%$ (Monthly) by Q4 2021 before reversing during 2022–2023 and oscillating flat through October 2026.
- **Daily Rebalance:** -0.34% mean active return, 7.10% active volatility, -0.05 IR, -26.48% max drawdown, 6,946.7% annualized 2-way turnover.
- **Weekly Rebalance:** -0.26% mean active return, 7.14% active volatility, -0.04 IR, -27.56% max drawdown, 5,103.1% annualized 2-way turnover.
- **Monthly Rebalance:** +0.24% mean active return, 7.27% active volatility, +0.03 IR, -25.54% max drawdown, 4,160.2% annualized 2-way turnover.
- **FF5 Factor Exposures (Daily %):** Intercept sat at zero ($-0.0005\%$, $t = -0.05$ Daily; $+0.0008\%$, $t = +0.08$ Monthly). Lifting `LongOnly` neutralized `smb` ($-0.0155$ to $-0.0310$, $t = -0.90$ to $-1.79$), `hml`, and `cma`, leaving a persistent negative profitability tilt (`rmw` $= -0.1114$ to $-0.1234$, $t = -5.11$ to $-5.75$).

---

## 6. Performance Discussion

**Strengths**
- **Strong Credit-Recovery Capture:** The signal performed well in accommodative or normalizing credit regimes (2016–2018 training IR $+1.06$; 2019–2021 OOS `Long/Short` cumulative active log return $+22\%$), where falling or stable interest rates allowed balance-sheet principal paydowns and volatility compression to translate directly into equity re-rating.
- **Clean Structural Decomposition:** Iterative ablations isolated exact mechanisms—such as the 54%/46% split between full-universe $\alpha = 0.0$ funding and the haircut net-debt barrier, and the 40%–44% turnover reduction from monthly rebalancing with drift (which also improved active return by $+58$ to $+75$ bps/yr over daily rebalancing).

**Weaknesses**
- **2022 Rate-Shock Inversion & Merton Drift Blind Spot:** Post-COVID fiscal stimulus and the February 2022 Ukraine commodity shock triggered the fastest Fed hiking cycle since the 1980s. In Merton's risk-neutral formula, higher $r$ enters the numerator positively inside $(r - \frac{1}{2}\sigma_A^2)T$, mechanically treating rate hikes as an asset-growth tailwind while ignoring surging floating-rate debt service and refinancing costs. Consequently, the signal bought levered, lower-profitability borrowers (`RMW` $t \approx -5.1$ to $-5.8$) whose equity prices fell as discount rates rose.
- **Divergence Between 2022 and 2023–2026 (`Long/Short` vs. `LongOnly`):** In 2022, raw signal Rank IC collapsed ($+0.8 \to -7.5$), causing unconstrained `Long/Short` to drop ~22% immediately. From 2023 through 2026, raw Rank IC flattened near zero (`-7.5` to `-8.8`), so size-neutral `Long/Short` traded sideways. In contrast, `LongOnly` continued bleeding through 2026 because $w_{\text{active}} \ge -w_{\text{bench}}$ forced MVO to fund small-cap overweights (`SMB` $t \approx +20$) by underweighting cash-rich mega-caps—many of which also issued debt for AI capex (triggering negative $\Delta DD$ scores)—right into a historic mega-cap AI rally.

**Sensitivity to Assumptions & Parameters**
- Highly sensitive to the default-barrier floor (unfloored net debt fails via $\ln(V_A / D_{\text{net}})$ tail explosions), lookback horizon (20d fails via short-term reversal), and portfolio constraints (`LongOnly` costs ~224–255 bps/yr in OOS `SMB` drag relative to `Long/Short`).

---

## 7. Limitations

- **Known Issues:** All backtest returns are gross of transaction costs, borrow fees, and market impact; unpenalized MVO turnover remains prohibitively high (1,030.5% 2-way annually for Monthly `LongOnly` and 4,160.2% for Monthly `Long/Short`). One trading day in 2024 required an `SCS` solver fallback in `Long/Short` due to `CLARABEL` numerical ill-conditioning.
- **Missing Features:** No explicit MVO turnover penalty, gross-leverage cap, or interest-coverage / refinancing-cost adjustment inside the Merton default barrier.
- **Risks:** The development database relies on a current-vintage (2026-08-31) Compustat/Barra constituent snapshot rather than historical point-in-time (PIT) membership and as-first-reported accounting records, introducing potential survivorship, delisting, and restatement bias. Additionally, because 2019–2026 has now been evaluated out of sample, it is no longer an untouched holdout.
- **Open Questions:** Whether a rate- and profitability-conditioned version of $\Delta DD$ can generate positive net-of-cost alpha across multiple full credit cycles (2000–2026) under strict PIT data.

---

## 8. Future Work

- **Fix the Merton Drift & Coverage Blind Spot:** Test a zero-drift or constant-drift $DD$ numerator (removing the spurious positive $r$ tailwind during rate hikes) and condition $\Delta_{120\text{d}} DD$ on firm-level interest coverage ($\text{OIBDPQ} / \text{XINTQ}$) and short-term debt rollover share ($\text{dlcq} / (\text{dlcq} + \text{dlttq})$).
- **Explicit Profitability (`RMW`) Neutralization:** Include profitability exposure in the daily cross-sectional Barra OLS orthogonalization so the signal selects durable balance-sheet improvers rather than low-margin borrowers.
- **Extended-History Point-in-Time Validation (2000–2026):** Re-run the signal on historical PIT Compustat and Barra constituent memberships spanning multiple credit and rate cycles (2000–2002, 2008–2009, 2015–2016, 2020–2026) before testing any smooth macro rate-momentum or high-yield spread (`OAS`) regime scaling.
- **Execution-Realistic Multi-Signal Test:** Only after fixing the signal's post-2021 decay, evaluate the core Silver Fund production signals alone versus the core signals plus monthly-rebalanced Merton de-leveraging under explicit MVO turnover penalties and net-of-cost transaction assumptions.
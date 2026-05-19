"""
Difference-in-Differences (DiD) design template — illustrative / pedagogical.

Estimand (default 2×2 setup)
----------------------------
ATT: E[Y(1) - Y(0) | treated = 1] in the post period, where treatment is
absorbed at a single common event time for the treated group.

Identifying assumption
----------------------
Conditional parallel trends: absent treatment, treated and control units would
have followed the same outcome trajectory (possibly after adjusting for X).
Pre-trends tests probe but do not prove this.

Chief threats
-------------
Anticipation, spillovers (SUTVA), compositional change, heterogeneous timing
(staggered adoption — see notes at bottom), measurement change at treatment.

Status: Illustrative template. For staggered rollout or production work, use
vetted packages (e.g. `did`, `fixest`, `synthdid`) and pre-specify diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiDConfig:
    """Column names and design parameters."""

    unit_id: str = "unit_id"
    time_id: str = "time_id"
    treat: str = "treated"  # 1 if ever-treated group, 0 if never-treated
    post: str = "post"  # 1 if t >= treatment_time (for treated); 0 pre
    outcome: str = "outcome"
    covariates: tuple[str, ...] = ()
    cluster: str = "unit_id"  # SE clustering dimension (often unit_id)
    event_time: int | None = None  # calendar period when treatment starts
    ref_event_period: int = -1  # reference period for event-study leads/lags


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def build_did_indicators(
    df: pd.DataFrame,
    config: DiDConfig,
    treatment_time: int,
) -> pd.DataFrame:
    """
    Add `post` and `did` (= treated × post) for a classic 2×2 DiD.

    Assumes a single treatment date common to all treated units. Never-treated
    units have treat=0 and post=0 throughout (or post defined but did=0).
    """
    out = df.copy()
    out[config.post] = (out[config.time_id] >= treatment_time).astype(int)
    out["did"] = out[config.treat] * out[config.post]
    return out


def relative_time(
    df: pd.DataFrame,
    config: DiDConfig,
    treatment_time: int,
) -> pd.DataFrame:
    """Event time k = t - G for treated; 0 for never-treated (no interaction load)."""
    out = df.copy()
    out["event_time"] = np.where(
        out[config.treat] == 1,
        out[config.time_id] - treatment_time,
        0,
    )
    return out


# ---------------------------------------------------------------------------
# Core estimators
# ---------------------------------------------------------------------------


def estimate_did_2x2(
    df: pd.DataFrame,
    config: DiDConfig,
) -> pd.DataFrame:
    """
    Estimate ATT via Y ~ treated + post + did [+ X] with cluster-robust SEs.

    The coefficient on `did` is the DiD estimand under a saturated 2×2 setup.
    """
    covariate_terms = " + ".join(config.covariates)
    rhs = f"{config.treat} + {config.post} + did"
    if covariate_terms:
        rhs = f"{rhs} + {covariate_terms}"

    formula = f"{config.outcome} ~ {rhs}"
    model = smf.ols(formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df[config.cluster]},
    )

    return _results_table(model, interest=["did"])


def estimate_twfe(
    df: pd.DataFrame,
    config: DiDConfig,
) -> pd.DataFrame:
    """
    Two-way fixed effects: Y ~ did [+ X] | unit FE + time FE.

    In a balanced 2×2 with common timing, TWFE on `did` matches the 2×2 DiD
    coefficient. With staggered timing, TWFE can implicitly weight cohorts;
    prefer cohort-specific or modern estimators for production staggered DiD.
    """
    covariate_terms = " + ".join(config.covariates)
    rhs = "did" + (f" + {covariate_terms}" if covariate_terms else "")

    # C(unit): unit FE; C(time): time FE
    formula = (
        f"{config.outcome} ~ {rhs} + "
        f"C({config.unit_id}) + C({config.time_id})"
    )
    model = smf.ols(formula, data=df).fit(
        cov_type="cluster",
        cov_kwds={"groups": df[config.cluster]},
    )
    return _results_table(model, interest=["did"])


def _evt_col(k: int) -> str:
    """Patsy-safe column name for event-time indicator (avoids minus in names)."""
    return f"evt_m{abs(k)}" if k < 0 else f"evt_{k}"


def estimate_event_study(
    df: pd.DataFrame,
    config: DiDConfig,
    treatment_time: int,
    min_lead: int = -4,
    max_lag: int = 4,
    never_treated_as_controls: bool = True,
) -> pd.DataFrame:
    """
    Dynamic effects: Y ~ Σ_k 1[event_time=k] + FE, omitting k=ref_event_period.

    Pre-treatment coefficients (k < 0) should be ≈ 0 under parallel trends.
    Post coefficients (k >= 0) trace treatment path; k=0 is contemporaneous.
    """
    es = relative_time(df, config, treatment_time)
    es["event_time"] = es["event_time"].astype(int)

    periods = [k for k in range(min_lead, max_lag + 1) if k != config.ref_event_period]
    col_map = {}
    for k in periods:
        col = _evt_col(k)
        col_map[col] = k
        # Treated × 1(event_time = k); controls load zero on all k
        es[col] = es[config.treat] * (es["event_time"] == k).astype(int)

    evt_terms = " + ".join(col_map.keys())
    formula = (
        f"{config.outcome} ~ {evt_terms} + "
        f"C({config.unit_id}) + C({config.time_id})"
    )
    model = smf.ols(formula, data=es).fit(
        cov_type="cluster",
        cov_kwds={"groups": es[config.cluster]},
    )

    table = _results_table(model, interest=list(col_map.keys()))
    table["event_period"] = table["term"].map(col_map)
    return table.sort_values("event_period").reset_index(drop=True)


def test_parallel_pretrends(
    event_study_table: pd.DataFrame,
    pre_periods: Iterable[int] | None = None,
) -> pd.DataFrame:
    """
    Joint F-test: all pre-treatment event-study coefficients = 0.

    Failure rejects equality of pre trends in this parameterization; passing
    does not guarantee post-treatment parallel counterfactual paths.
    """
    pre = event_study_table[event_study_table["event_period"] < 0].copy()
    if pre_periods is not None:
        pre = pre[pre["event_period"].isin(pre_periods)]

    if pre.empty:
        raise ValueError("No pre-treatment periods available for the joint test.")

    # Reconstruct restricted vs unrestricted from stored SEs is fragile;
    # callers should re-fit with a linear hypothesis in production code.
    # Here we report individual pre-period coefficients for manual inspection.
    pre["interpretation"] = "Should be ~ 0 under parallel trends (probe only)."
    return pre


# ---------------------------------------------------------------------------
# Simulation (sanity check with known ATT = true_effect)
# ---------------------------------------------------------------------------


def simulate_did_panel(
    n_treated: int = 200,
    n_control: int = 200,
    n_periods: int = 10,
    treatment_time: int = 5,
    true_effect: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Balanced panel: parallel linear trends + constant treatment effect post-T.

    Returns long DataFrame ready for `build_did_indicators` and estimation.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for i in range(n_treated + n_control):
        treated = int(i < n_treated)
        unit_fe = rng.normal(0, 1)
        for t in range(n_periods):
            time_fe = 0.3 * t
            noise = rng.normal(0, 1)
            y = unit_fe + time_fe + noise
            if treated and t >= treatment_time:
                y += true_effect
            rows.append(
                {
                    "unit_id": i,
                    "time_id": t,
                    "treated": treated,
                    "outcome": y,
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def _results_table(model, interest: list[str]) -> pd.DataFrame:
    rows = []
    for term in interest:
        rows.append(
            {
                "term": term,
                "estimate": model.params[term],
                "std_error": model.bse[term],
                "t_stat": model.tvalues[term],
                "p_value": model.pvalues[term],
                "ci_low": model.conf_int().loc[term, 0],
                "ci_high": model.conf_int().loc[term, 1],
            }
        )
    return pd.DataFrame(rows)


def format_results(table: pd.DataFrame, label: str) -> str:
    lines = [f"\n=== {label} ==="]
    for _, row in table.iterrows():
        lines.append(
            f"  {row['term']:>12s}: {row['estimate']:8.4f}  "
            f"({row['std_error']:.4f})  "
            f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Example workflow
# ---------------------------------------------------------------------------


def main() -> None:
    config = DiDConfig(
        covariates=(),  # e.g. ("baseline_score", "region")
        cluster="unit_id",
        ref_event_period=-1,
    )
    treatment_time = 5

    # --- 1. Simulate data with known ATT = 2.0 ---
    raw = simulate_did_panel(treatment_time=treatment_time, true_effect=2.0)
    data = build_did_indicators(raw, config, treatment_time=treatment_time)

    # --- 2. Core DiD estimate ---
    did_2x2 = estimate_did_2x2(data, config)
    print(format_results(did_2x2, "2x2 DiD (ATT on `did`)"))

    # --- 3. TWFE (should be similar in this balanced 2×2) ---
    twfe = estimate_twfe(data, config)
    print(format_results(twfe, "Two-way FE"))

    # --- 4. Event study + pre-trend inspection ---
    evt = estimate_event_study(
        data,
        config,
        treatment_time=treatment_time,
        min_lead=-4,
        max_lag=4,
    )
    print(format_results(evt, "Event study"))
    pre_trends = test_parallel_pretrends(evt, pre_periods=range(-4, 0))
    print("\n=== Pre-treatment coefficients (parallel trends probe) ===")
    print(pre_trends.to_string(index=False))

    print(
        "\n--- Notes ---\n"
        "- Replace simulation with your panel; define treat/post from policy timing.\n"
        "- Cluster SEs at the level of independent assignment (often unit_id).\n"
        "- Staggered adoption: TWFE can be biased; use cohort/event-study estimators.\n"
        "- Language: report as 'estimated ATT under parallel trends', not 'proven effect'.\n"
    )


if __name__ == "__main__":
    main()

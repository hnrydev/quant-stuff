"""
Double Machine Learning (DML) template — illustrative / pedagogical.

Economic purpose
----------------
Estimate a causal treatment effect when confounders are high-dimensional or
nonlinear, without hand-specifying E[Y|X] or E[D|X]. Typical applied settings:

  - Job training / policy uptake on earnings
  - Credit access on household consumption
  - Price changes on demand with rich product covariates

Estimand (default)
------------------
ATE in the partially linear model:
    Y = theta * D + g(X) + U,   E[U | X, D] = 0
    D = m(X) + V,               E[V | X] = 0

theta = E[Y(1) - Y(0)] under unconfoundedness and overlap.

Identifying assumptions
-----------------------
Conditional unconfoundedness: (Y(0), Y(1)) perp D | X
Overlap: 0 < P(D=1|X) < 1 (for binary D)
Correct cross-fitted nuisance estimation with sample splitting (reduces bias from
ML regularization).

Chief threats
-------------
Unobserved confounding, weak overlap / extrapolation, causal interpretation of
predictive ML steps, leakage if test folds inform feature engineering.

Status: Illustrative template. For production, consider `EconML`, `DoubleML` (py),
or pre-specified nuisance models and sensitivity analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import KFold


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DMLConfig:
    """Column names and DML design parameters."""

    outcome: str = "outcome"
    treat: str = "treated"
    covariates: tuple[str, ...] = ()
    n_folds: int = 5
    random_state: int = 42
    trim_propensity: tuple[float, float] = (0.05, 0.95)  # overlap trimming


@dataclass
class DMLResult:
    """Container for DML estimation output."""

    ate: float
    std_error: float
    ci_low: float
    ci_high: float
    n_obs: int
    n_used: int
    propensity_summary: pd.DataFrame
    residuals: pd.DataFrame


# ---------------------------------------------------------------------------
# Nuisance models (defaults: gradient boosting)
# ---------------------------------------------------------------------------


def default_outcome_model():
    return GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
    )


def default_treatment_model_binary():
    return GradientBoostingClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
    )


def default_treatment_model_continuous():
    return GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
    )


# ---------------------------------------------------------------------------
# Core DML estimator
# ---------------------------------------------------------------------------


def estimate_dml_ate(
    df: pd.DataFrame,
    config: DMLConfig,
    outcome_model=None,
    treatment_model=None,
    binary_treatment: bool = True,
) -> DMLResult:
    """
    Cross-fitted DML for the ATE in a partially linear model.

    Steps:
      1. Cross-fit g(X)=E[Y|X] and m(X)=E[D|X] (or propensity if D binary)
      2. Form orthogonalized residuals Y~ and D~
      3. Estimate theta = sum(Y~ * D~) / sum(D~^2)
      4. SE from influence-function formula
    """
    if not config.covariates:
        raise ValueError("Provide covariate column names in DMLConfig.")

    data = df.dropna(subset=[config.outcome, config.treat, *config.covariates]).copy()
    y = data[config.outcome].to_numpy(dtype=float)
    d = data[config.treat].to_numpy(dtype=float)
    x = data[list(config.covariates)].to_numpy(dtype=float)

    if outcome_model is None:
        outcome_model = default_outcome_model()
    if treatment_model is None:
        treatment_model = (
            default_treatment_model_binary()
            if binary_treatment
            else default_treatment_model_continuous()
        )

    n = len(y)
    y_tilde = np.zeros(n)
    d_tilde = np.zeros(n)
    propensity = np.full(n, np.nan)

    kf = KFold(
        n_splits=config.n_folds,
        shuffle=True,
        random_state=config.random_state,
    )

    for train_idx, test_idx in kf.split(x):
        model_y = clone(outcome_model)
        model_d = clone(treatment_model)

        model_y.fit(x[train_idx], y[train_idx])
        model_d.fit(x[train_idx], d[train_idx])

        y_tilde[test_idx] = y[test_idx] - model_y.predict(x[test_idx])

        if binary_treatment:
            proba = model_d.predict_proba(x[test_idx])[:, 1]
            propensity[test_idx] = proba
            d_tilde[test_idx] = d[test_idx] - proba
        else:
            d_hat = model_d.predict(x[test_idx])
            propensity[test_idx] = d_hat
            d_tilde[test_idx] = d[test_idx] - d_hat

    # Overlap trimming (optional, for binary treatment)
    keep = np.ones(n, dtype=bool)
    if binary_treatment:
        lo, hi = config.trim_propensity
        keep = (propensity >= lo) & (propensity <= hi)

    y_tilde_k = y_tilde[keep]
    d_tilde_k = d_tilde[keep]
    d_k = d[keep]

    denom = np.mean(d_tilde_k**2)
    if denom < 1e-12:
        raise ValueError("Treatment residual variance near zero; check overlap.")

    theta = float(np.mean(y_tilde_k * d_tilde_k) / denom)

    # Influence-function standard error
    psi = (d_tilde_k / denom) * (y_tilde_k - theta * d_tilde_k)
    se = float(np.sqrt(np.mean(psi**2) / len(psi)))
    z = 1.96
    ci_low, ci_high = theta - z * se, theta + z * se

    prop_summary = pd.DataFrame(
        {
            "stat": ["min", "p25", "median", "p75", "max", "mean"],
            "propensity": [
                np.nanmin(propensity),
                np.nanpercentile(propensity, 25),
                np.nanmedian(propensity),
                np.nanpercentile(propensity, 75),
                np.nanmax(propensity),
                np.nanmean(propensity),
            ],
        }
    )

    residuals = pd.DataFrame(
        {
            "y_tilde": y_tilde,
            "d_tilde": d_tilde,
            "propensity": propensity,
            "kept": keep,
        }
    )

    return DMLResult(
        ate=theta,
        std_error=se,
        ci_low=ci_low,
        ci_high=ci_high,
        n_obs=n,
        n_used=int(keep.sum()),
        propensity_summary=prop_summary,
        residuals=residuals,
    )


def estimate_cate_by_group(
    df: pd.DataFrame,
    config: DMLConfig,
    group_col: str,
    binary_treatment: bool = True,
) -> pd.DataFrame:
    """
    Heterogeneous effects: run DML separately by subgroup (e.g. region, income quartile).

    Coarse but interpretable CATE profiling for policy targeting. Not a full
    causal forest; subgroups must have adequate overlap.
    """
    rows = []
    for value, sub in df.groupby(group_col):
        if len(sub) < config.n_folds * 10:
            continue
        try:
            res = estimate_dml_ate(sub, config, binary_treatment=binary_treatment)
            rows.append(
                {
                    group_col: value,
                    "cate": res.ate,
                    "std_error": res.std_error,
                    "ci_low": res.ci_low,
                    "ci_high": res.ci_high,
                    "n_used": res.n_used,
                }
            )
        except ValueError:
            continue
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def overlap_report(result: DMLResult) -> str:
    """Summarize propensity overlap for assessing extrapolation risk."""
    trimmed = (~result.residuals["kept"]).sum()
    lines = [
        "=== Overlap / propensity summary ===",
        result.propensity_summary.to_string(index=False),
        f"\nObservations trimmed for overlap: {trimmed} / {result.n_obs}",
    ]
    return "\n".join(lines)


def format_dml_result(result: DMLResult, label: str = "DML ATE") -> str:
    return (
        f"\n=== {label} ===\n"
        f"  ATE:        {result.ate:8.4f}  ({result.std_error:.4f})\n"
        f"  95% CI:     [{result.ci_low:.4f}, {result.ci_high:.4f}]\n"
        f"  N (used):   {result.n_used} / {result.n_obs}"
    )


# ---------------------------------------------------------------------------
# Simulation (confounded treatment, known ATE)
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def simulate_job_training_wages(
    n: int = 5000,
    n_covariates: int = 20,
    true_ate: float = 2500.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate job-training program effect on monthly wages ($).

    Confounding: more educated / experienced workers both earn more AND are
    more likely to enroll. Naive comparison overstates the effect; DML should
    recover true_ate ~ 2500 under unconfoundedness (here by construction).
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n, n_covariates))

    # Latent "human capital" drives wages and selection into training
    human_capital = (
        0.8 * x[:, 0]
        + 0.6 * x[:, 1]
        + 0.4 * x[:, 2]
        + rng.normal(0, 0.5, size=n)
    )
    wage_base = 3000 + 1200 * human_capital + 200 * np.sin(x[:, 3]) + 150 * (x[:, 4] ** 2)

    # Selection into training (confounded)
    enroll_logit = -0.5 + 0.9 * human_capital + 0.3 * x[:, 5] - 0.2 * x[:, 6]
    enrolled = (_sigmoid(enroll_logit) > rng.uniform(0, 1, size=n)).astype(int)

    noise = rng.normal(0, 800, size=n)
    wages = wage_base + true_ate * enrolled + noise

    cov_cols = [f"cov_{j}" for j in range(n_covariates)]
    data = pd.DataFrame(x, columns=cov_cols)
    data["outcome"] = wages
    data["treated"] = enrolled
    data["human_capital"] = human_capital  # not used in estimation (unobserved in practice)
    data["region"] = rng.choice(["north", "south", "west"], size=n)
    return data


def naive_ate(df: pd.DataFrame, config: DMLConfig) -> float:
    """Unadjusted difference in means (likely biased under confounding)."""
    treated = df.loc[df[config.treat] == 1, config.outcome]
    control = df.loc[df[config.treat] == 0, config.outcome]
    return float(treated.mean() - control.mean())


# ---------------------------------------------------------------------------
# Example workflow
# ---------------------------------------------------------------------------


def main() -> None:
    covs = tuple(f"cov_{j}" for j in range(20))
    config = DMLConfig(
        outcome="outcome",
        treat="treated",
        covariates=covs,
        n_folds=5,
        trim_propensity=(0.05, 0.95),
    )

    df = simulate_job_training_wages(n=5000, true_ate=2500.0)

    # --- 1. Naive vs DML ---
    naive = naive_ate(df, config)
    result = estimate_dml_ate(df, config, binary_treatment=True)

    print(f"\n=== Job training on wages (simulated) ===")
    print(f"  True ATE:     $2,500")
    print(f"  Naive diff:   ${naive:,.0f}  (confounded)")
    print(format_dml_result(result, "DML ATE (cross-fitted GBM nuisances)"))
    print(f"\n{overlap_report(result)}")

    # --- 2. Heterogeneous effects by region ---
    cate = estimate_cate_by_group(
        df,
        DMLConfig(
            outcome="outcome",
            treat="treated",
            covariates=covs,
            n_folds=3,
        ),
        group_col="region",
    )
    print("\n=== CATE by region (subgroup DML) ===")
    print(cate.to_string(index=False))

    print(
        "\n--- Notes ---\n"
        "- DML adjusts for confounding via ML nuisances + cross-fitting; not a design.\n"
        "- Requires unconfoundedness and overlap; check propensity distribution.\n"
        "- Naive ML (predict Y from D,X without orthogonality) is not causal.\n"
        "- Language: 'estimated ATE under conditional unconfoundedness'.\n"
    )


if __name__ == "__main__":
    main()

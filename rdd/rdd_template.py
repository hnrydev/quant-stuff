"""
Regression Discontinuity (RD) design template — illustrative / pedagogical.

Estimand (sharp RD, default)
----------------------------
Local average treatment effect at the cutoff c:
    tau_SR = lim_{x downarrow c} E[Y | X = x] - lim_{x uparrow c} E[Y | X = x]

Identifying assumption
----------------------
Continuity of potential-outcome conditional expectations at c (sharp RD) or of
the conditional density of the running variable (no manipulation at c). The
effect is **local**: identified for units near c, not globally.

Chief threats
-------------
Manipulation of X around c, sorting/heaping, measurement error in X, bandwidth
sensitivity, polynomial overfit, covariates that jump at c (bad controls).

Status: Illustrative template. For publication-grade RD, use vetted packages
(e.g. `rdrobust` via R, or Python ports) and report bandwidth/manipulation
diagnostics with pre-specified choices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RDConfig:
    """Column names and RD design parameters."""

    running: str = "running"  # forcing variable X
    outcome: str = "outcome"
    treated: str = "treated"  # 1{X >= cutoff}; built if absent
    covariates: tuple[str, ...] = ()
    cutoff: float = 0.0
    bandwidth: float | None = None  # if None, use rule-of-thumb
    kernel: str = "triangular"  # "triangular" or "uniform"


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def build_rd_variables(df: pd.DataFrame, config: RDConfig) -> pd.DataFrame:
    """Center running variable at cutoff; define treatment indicator."""
    out = df.copy()
    out["running_c"] = out[config.running] - config.cutoff
    out[config.treated] = (out["running_c"] >= 0).astype(int)
    return out


def restrict_bandwidth(
    df: pd.DataFrame,
    bandwidth: float,
    running_col: str = "running_c",
) -> pd.DataFrame:
    """Keep observations with |X - c| <= bandwidth."""
    return df.loc[df[running_col].abs() <= bandwidth].copy()


def kernel_weights(
    running_c: pd.Series | np.ndarray,
    bandwidth: float,
    kernel: str = "triangular",
) -> np.ndarray:
    """Kernel weights for local polynomial RD."""
    u = np.abs(np.asarray(running_c)) / bandwidth
    if kernel == "uniform":
        return (u <= 1.0).astype(float)
    if kernel == "triangular":
        return np.clip(1.0 - u, 0.0, None)
    raise ValueError(f"Unknown kernel: {kernel}")


def rule_of_thumb_bandwidth(
    df: pd.DataFrame,
    running_col: str,
    multiplier: float = 1.84,
) -> float:
    """
    Simple ROT bandwidth: h = multiplier * sd(X) * n^(-1/5).

    Pedagogical default only; production work should use data-driven selectors
    (e.g. MSE-optimal, coverage-error rate) and report sensitivity.
    """
    x = df[running_col].dropna()
    n = len(x)
    if n < 10:
        raise ValueError("Need more observations for bandwidth calculation.")
    return float(multiplier * x.std(ddof=1) * n ** (-0.2))


# ---------------------------------------------------------------------------
# Core estimators
# ---------------------------------------------------------------------------


def estimate_sharp_rd(
    df: pd.DataFrame,
    config: RDConfig,
    bandwidth: float | None = None,
) -> pd.DataFrame:
    """
    Sharp RD via local linear regression on each side of c (pooled WLS).

    Model: Y ~ treated + running_c + treated:running_c, weighted by kernel.
    Coefficient on `treated` estimates the jump at c within bandwidth h.
    """
    data = build_rd_variables(df, config)
    h = bandwidth if bandwidth is not None else config.bandwidth
    if h is None:
        h = rule_of_thumb_bandwidth(data, config.running)

    sub = restrict_bandwidth(data, h)
    sub["weight"] = kernel_weights(sub["running_c"], h, config.kernel)

    covariate_terms = " + ".join(config.covariates)
    rhs = "treated + running_c + treated:running_c"
    if covariate_terms:
        rhs = f"{rhs} + {covariate_terms}"

    formula = f"{config.outcome} ~ {rhs}"
    model = smf.wls(formula, data=sub, weights=sub["weight"]).fit(
        cov_type="HC1",
    )

    table = _results_table(model, interest=["treated"])
    table["bandwidth"] = h
    table["n_local"] = len(sub)
    return table


def estimate_fuzzy_rd(
    df: pd.DataFrame,
    config: RDConfig,
    instrument_col: str,
    bandwidth: float | None = None,
) -> pd.DataFrame:
    """
    Fuzzy RD Wald estimand: reduced-form jump / first-stage jump at c.

    `instrument_col` is the actual treatment uptake (may differ from 1{X>=c}).
    Identifies LATE for compliers at the cutoff under standard fuzzy RD assumptions.
    """
    data = build_rd_variables(df, config)
    h = bandwidth if bandwidth is not None else config.bandwidth
    if h is None:
        h = rule_of_thumb_bandwidth(data, config.running)

    sub = restrict_bandwidth(data, h)
    sub["weight"] = kernel_weights(sub["running_c"], h, config.kernel)
    sub["z"] = sub[config.treated]  # instrument = sharp assignment

    def _local_jump(outcome: str) -> float:
        formula = (
            f"{outcome} ~ z + running_c + z:running_c"
        )
        m = smf.wls(formula, data=sub, weights=sub["weight"]).fit(cov_type="HC1")
        return float(m.params["z"])

    rf = _local_jump(config.outcome)
    fs = _local_jump(instrument_col)

    if abs(fs) < 1e-10:
        raise ValueError("First stage jump at cutoff is near zero; fuzzy RD not identified.")

    wald = rf / fs

    # Delta-method SE for ratio (approximate)
    rf_model = smf.wls(
        f"{config.outcome} ~ z + running_c + z:running_c",
        data=sub,
        weights=sub["weight"],
    ).fit(cov_type="HC1")
    fs_model = smf.wls(
        f"{instrument_col} ~ z + running_c + z:running_c",
        data=sub,
        weights=sub["weight"],
    ).fit(cov_type="HC1")

    var_rf = rf_model.bse["z"] ** 2
    var_fs = fs_model.bse["z"] ** 2
    se_wald = np.sqrt(var_rf / fs**2 + (rf**2) * var_fs / fs**4)

    return pd.DataFrame(
        [
            {
                "term": "fuzzy_rd_late",
                "estimate": wald,
                "std_error": se_wald,
                "t_stat": wald / se_wald,
                "p_value": 2 * (1 - _normal_cdf(abs(wald / se_wald))),
                "ci_low": wald - 1.96 * se_wald,
                "ci_high": wald + 1.96 * se_wald,
                "bandwidth": h,
                "first_stage_jump": fs,
                "reduced_form_jump": rf,
                "n_local": len(sub),
            }
        ]
    )


def bandwidth_sensitivity(
    df: pd.DataFrame,
    config: RDConfig,
    bandwidths: list[float] | None = None,
) -> pd.DataFrame:
    """Estimate sharp RD effect over a grid of bandwidths."""
    data = build_rd_variables(df, config)
    h0 = rule_of_thumb_bandwidth(data, config.running)
    if bandwidths is None:
        bandwidths = [0.5 * h0, 0.75 * h0, h0, 1.25 * h0, 1.5 * h0]

    rows = []
    for h in bandwidths:
        est = estimate_sharp_rd(data, config, bandwidth=h)
        rows.append(est.iloc[0].to_dict())
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def test_covariate_continuity(
    df: pd.DataFrame,
    config: RDConfig,
    covariate: str,
    bandwidth: float | None = None,
) -> pd.DataFrame:
    """
    Placebo RD on a pre-determined covariate: should show no jump at c.

    A significant jump signals sorting or imbalance at the cutoff.
    """
    placebo_config = RDConfig(
        running=config.running,
        outcome=covariate,
        treated=config.treated,
        covariates=(),
        cutoff=config.cutoff,
        bandwidth=config.bandwidth,
        kernel=config.kernel,
    )
    return estimate_sharp_rd(df, placebo_config, bandwidth=bandwidth)


def manipulation_test_bins(
    df: pd.DataFrame,
    config: RDConfig,
    bin_width: float | None = None,
    n_bins_side: int = 10,
) -> pd.DataFrame:
    """
    McCrary-style probe: compare density just below vs above cutoff.

    Uses histogram bin counts in windows on each side of c. A large ratio
    difference suggests manipulation/heaping. Formal tests need dedicated tools.
    """
    x = df[config.running].dropna()
    if bin_width is None:
        bin_width = rule_of_thumb_bandwidth(
            df.assign(running_c=x - config.cutoff),
            config.running,
        ) / n_bins_side

    below = x[(x >= config.cutoff - bin_width * n_bins_side) & (x < config.cutoff)]
    above = x[(x >= config.cutoff) & (x < config.cutoff + bin_width * n_bins_side)]

    n_below = len(below)
    n_above = len(above)
    width_below = n_bins_side * bin_width
    width_above = n_bins_side * bin_width

    dens_below = n_below / width_below if width_below > 0 else np.nan
    dens_above = n_above / width_above if width_above > 0 else np.nan

    return pd.DataFrame(
        [
            {
                "side": "below",
                "n_obs": n_below,
                "window_width": width_below,
                "density": dens_below,
            },
            {
                "side": "above",
                "n_obs": n_above,
                "window_width": width_above,
                "density": dens_above,
            },
            {
                "side": "ratio_above_below",
                "n_obs": np.nan,
                "window_width": np.nan,
                "density": dens_above / dens_below if dens_below else np.nan,
            },
        ]
    )


def rd_plot_data(
    df: pd.DataFrame,
    config: RDConfig,
    bandwidth: float | None = None,
    n_bins: int = 20,
) -> pd.DataFrame:
    """
    Binned means of outcome vs running variable for RD visualization.

    Returns one row per bin with bin midpoint, mean outcome, and side of cutoff.
    """
    data = build_rd_variables(df, config)
    h = bandwidth if bandwidth is not None else rule_of_thumb_bandwidth(
        data, config.running
    )
    sub = restrict_bandwidth(data, h)

    edges = np.linspace(-h, h, n_bins + 1)
    sub["bin"] = pd.cut(sub["running_c"], bins=edges, include_lowest=True)

    grouped = (
        sub.groupby("bin", observed=True)
        .agg(
            outcome_mean=(config.outcome, "mean"),
            running_c_mid=("running_c", "mean"),
            n=("running_c", "size"),
        )
        .reset_index(drop=True)
    )
    grouped["side"] = np.where(grouped["running_c_mid"] >= 0, "above", "below")
    return grouped


# ---------------------------------------------------------------------------
# Simulation (sanity check with known jump at cutoff)
# ---------------------------------------------------------------------------


def simulate_sharp_rd(
    n: int = 2000,
    cutoff: float = 0.0,
    true_jump: float = 1.5,
    slope: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sharp RD: Y = slope * X + true_jump * 1{X >= c} + noise.

    Local effect at c equals true_jump under this data-generating process.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(cutoff - 2, cutoff + 2, size=n)
    treated = (x >= cutoff).astype(int)
    y = slope * (x - cutoff) + true_jump * treated + rng.normal(0, 0.5, size=n)
    return pd.DataFrame({"running": x, "outcome": y, "treated": treated})


def simulate_fuzzy_rd(
    n: int = 2000,
    cutoff: float = 0.0,
    true_jump: float = 1.5,
    compliance: float = 0.7,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Fuzzy RD: assignment at cutoff, partial compliance into actual treatment D.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(cutoff - 2, cutoff + 2, size=n)
    z = (x >= cutoff).astype(int)
    # Compliers take treatment when assigned; never-takers always 0
    take_up = rng.uniform(0, 1, size=n) < compliance
    d = (z & take_up).astype(int)
    y = 0.5 * (x - cutoff) + true_jump * d + rng.normal(0, 0.5, size=n)
    return pd.DataFrame(
        {"running": x, "outcome": y, "assigned": z, "treatment": d}
    )


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def _normal_cdf(z: float) -> float:
    from scipy.stats import norm

    return float(norm.cdf(z))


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
            f"  {row['term']:>18s}: {row['estimate']:8.4f}  "
            f"({row['std_error']:.4f})  "
            f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Example workflow
# ---------------------------------------------------------------------------


def main() -> None:
    config = RDConfig(cutoff=0.0, kernel="triangular")

    # --- 1. Sharp RD simulation (true jump = 1.5) ---
    sharp = simulate_sharp_rd(true_jump=1.5)
    rd_sharp = estimate_sharp_rd(sharp, config)
    print(format_results(rd_sharp, "Sharp RD (local linear at cutoff)"))

    sens = bandwidth_sensitivity(sharp, config)
    print("\n=== Bandwidth sensitivity ===")
    print(
        sens[["bandwidth", "estimate", "std_error", "n_local"]].to_string(
            index=False
        )
    )

    manip = manipulation_test_bins(sharp, config)
    print("\n=== Manipulation probe (density below vs above) ===")
    print(manip.to_string(index=False))

    # --- 2. Fuzzy RD simulation ---
    fuzzy = simulate_fuzzy_rd(true_jump=1.5, compliance=0.7)
    fuzzy_config = RDConfig(cutoff=0.0)
    rd_fuzzy = estimate_fuzzy_rd(
        fuzzy,
        fuzzy_config,
        instrument_col="treatment",
    )
    print(format_results(rd_fuzzy, "Fuzzy RD (Wald LATE at cutoff)"))

    print(
        "\n--- Notes ---\n"
        "- Effect is local to units near the cutoff; do not extrapolate globally.\n"
        "- Report bandwidth choice and sensitivity; ROT bandwidth here is illustrative.\n"
        "- Test for manipulation (McCrary) and covariate continuity at c.\n"
        "- Language: 'estimated jump at cutoff under continuity', not 'causal effect for all'.\n"
    )


if __name__ == "__main__":
    main()

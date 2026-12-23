"""Normal and Binomial distribution demonstrations (`LSTnormDist`, `LSTbinomDist`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats

import jasp

from ._common import (
    ad_norm_test,
    coerce_int_seed,
    coerce_single_str,
    cvm_norm_test,
    extract_numeric_column,
    lilliefors_test,
    normalize_ci_level,
    r_quantile,
    shapiro_francia_test,
    shapiro_wilk_test,
    unwrap_qml,
)


# ── Option Models ────────────────────────────────────────────────────────────


class LSTNormDistOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    parametrization: Literal["sigma2", "sigma", "tau", "kappa"] = "sigma2"
    mu: float = 0.0
    var_value: float = Field(default=1.0, alias="varValue")

    explanatory_text: bool = Field(default=False, alias="explanatoryText")
    pars_support_moments: bool = Field(default=False, alias="parsSupportMoments")
    formulas: bool = False
    plot_pdf: bool = Field(default=True, alias="plotPDF")
    plot_cdf: bool = Field(default=False, alias="plotCDF")
    plot_qf: bool = Field(default=False, alias="plotQF")

    # LDOptions
    min_x: float = -3.0
    max_x: float = 3.0
    highlight_density: bool = Field(default=False, alias="highlightDensity")
    highlight_probability: bool = Field(default=False, alias="highlightProbability")
    highlight_type: Literal["minmax", "lower", "upper"] = Field(
        default="minmax", alias="highlightType"
    )
    min: float = 0.0
    max: float = 1.0
    lower_max: float = 0.0
    upper_min: float = 0.0

    # LDGenerateDisplayData
    new_variable_name: str = Field(default="", alias="newVariableName")
    sample_size: int = Field(default=100, ge=0, alias="sampleSize")
    simulate_now: bool = Field(default=False, alias="simulateNow")
    simulate_now_button: Any = Field(default=None, alias="simulateNowButton")
    variable: str = ""
    summary: bool = True
    moments: bool = False
    moments_up_to: int = Field(default=2, ge=1, alias="momentsUpTo")
    histogram: bool = False
    histogram_bins: int = Field(default=30, ge=1, le=10_000, alias="histogramBins")
    ecdf: bool = False

    # LDEstimateParameters
    method_mle: bool = Field(default=False, alias="methodMLE")
    output_estimates: bool = Field(default=True, alias="outputEstimates")
    bias_corrected: bool = Field(default=False, alias="biasCorrected")
    output_se: bool = Field(default=False, alias="outputSE")
    ci_interval: bool = Field(default=False, alias="ciInterval")
    ci_interval_interval: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="ciIntervalInterval"
    )

    # LDAssessFit
    est_pdf: bool = Field(default=False, alias="estPDF")
    qqplot: bool = False
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="qqPlotCiLevel")
    est_cdf: bool = Field(default=False, alias="estCDF")
    ppplot: bool = False
    pp_plot_ci: bool = Field(default=False, alias="ppPlotCi")
    pp_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="ppPlotCiLevel")
    chi_square: bool = Field(default=False, alias="chiSquare")
    kolmogorov_smirnov: bool = Field(default=False, alias="kolmogorovSmirnov")
    cramer_von_misses: bool = Field(default=False, alias="cramerVonMisses")
    anderson_darling: bool = Field(default=False, alias="andersonDarling")
    lillienfors: bool = False
    shapiro_wilk: bool = Field(default=False, alias="shapiroWilk")
    shapiro_francia: bool = Field(default=False, alias="shapiroFrancia")

    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        for k in ("ciIntervalInterval", "ci_interval_interval", "qqPlotCiLevel", "qq_plot_ci_level", "ppPlotCiLevel", "pp_plot_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out

    @field_validator("variable", "new_variable_name", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)

    @field_validator("histogram_bins", mode="before")
    @classmethod
    def _v_bins(cls, v: Any) -> int:
        val = unwrap_qml(v)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(1, min(10_000, int(round(float(val)))))
        return 30


class LSTBinomDistOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    prob: float = Field(default=0.5, ge=0.0, le=1.0)
    size: int = Field(default=10, ge=0)

    explanatory_text: bool = Field(default=False, alias="explanatoryText")
    pars_support_moments: bool = Field(default=False, alias="parsSupportMoments")
    formulas: bool = False
    plot_pmf: bool = Field(default=True, alias="plotPMF")
    plot_cmf: bool = Field(default=False, alias="plotCMF")

    min_x: float = 0.0
    max_x: float = 10.0
    highlight_density: bool = Field(default=False, alias="highlightDensity")
    highlight_probability: bool = Field(default=False, alias="highlightProbability")
    min: int = 0
    max: int = 10

    # LDGenerateDisplayData
    new_variable_name: str = Field(default="", alias="newVariableName")
    sample_size: int = Field(default=100, ge=0, alias="sampleSize")
    simulate_now: bool = Field(default=False, alias="simulateNow")
    simulate_now_button: Any = Field(default=None, alias="simulateNowButton")
    variable: str = ""
    summary: bool = True
    moments: bool = False
    moments_up_to: int = Field(default=2, ge=1, alias="momentsUpTo")
    histogram: bool = False
    histogram_bins: int = Field(default=30, ge=1, le=10_000, alias="histogramBins")
    ecdf: bool = False

    # LDEstimateParameters
    method_mle: bool = Field(default=False, alias="methodMLE")
    output_estimates: bool = Field(default=True, alias="outputEstimates")
    bias_corrected: bool = Field(default=False, alias="biasCorrected")
    output_se: bool = Field(default=False, alias="outputSE")
    ci_interval: bool = Field(default=False, alias="ciInterval")
    ci_interval_interval: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="ciIntervalInterval"
    )

    # LDAssessFit
    est_pmf: bool = Field(default=False, alias="estPMF")
    est_pdf: bool = Field(default=False, alias="estPDF")
    qqplot: bool = False
    qq_plot_ci: bool = Field(default=False, alias="qqPlotCi")
    qq_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="qqPlotCiLevel")
    est_cdf: bool = Field(default=False, alias="estCDF")
    ppplot: bool = False
    pp_plot_ci: bool = Field(default=False, alias="ppPlotCi")
    pp_plot_ci_level: float = Field(default=0.95, gt=0.0, lt=1.0, alias="ppPlotCiLevel")
    chi_square: bool = Field(default=False, alias="chiSquare")
    kolmogorov_smirnov: bool = Field(default=False, alias="kolmogorovSmirnov")
    cramer_von_misses: bool = Field(default=False, alias="cramerVonMisses")
    anderson_darling: bool = Field(default=False, alias="andersonDarling")
    lillienfors: bool = False
    shapiro_wilk: bool = Field(default=False, alias="shapiroWilk")
    shapiro_francia: bool = Field(default=False, alias="shapiroFrancia")

    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        for k in ("ciIntervalInterval", "ci_interval_interval", "qqPlotCiLevel", "qq_plot_ci_level", "ppPlotCiLevel", "pp_plot_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out

    @field_validator("variable", "new_variable_name", mode="before")
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)

    @field_validator("histogram_bins", mode="before")
    @classmethod
    def _v_bins(cls, v: Any) -> int:
        val = unwrap_qml(v)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(1, min(10_000, int(round(float(val)))))
        return 30


# ── Cached Compute Steps ─────────────────────────────────────────────────────


def _normal_sd_from_param(parametrization: str, var_value: float) -> float:
    if var_value <= 0.0 or not math.isfinite(var_value):
        raise ValueError("Scale/variance/precision parameter must be strictly positive.")
    if parametrization == "sigma2":
        return math.sqrt(var_value)
    if parametrization == "sigma":
        return var_value
    if parametrization == "tau":
        return math.sqrt(1.0 / var_value)
    if parametrization == "kappa":
        return 1.0 / var_value
    raise ValueError(f"Unknown parametrization: {parametrization!r}")


@jasp.step(cache="auto")
def _step_sample_summary_and_moments(
    values: np.ndarray,
    moments_up_to: int,
) -> dict[str, Any]:
    n = int(len(values))
    mean = float(np.mean(values))
    var = float(np.var(values, ddof=1)) if n > 1 else math.nan
    sd = float(np.std(values, ddof=1)) if n > 1 else math.nan
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    q25, med, q75 = r_quantile(values, [0.25, 0.5, 0.75], qtype=7).tolist()

    moments_rows: list[dict[str, Any]] = []
    centered = values - mean
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, moments_up_to + 1):
            raw_m = float(np.mean(values**k))
            cen_m = mean if k == 1 else float(np.mean(centered**k))
            moments_rows.append({"moment": k, "raw": raw_m, "central": cen_m})

    return {
        "n": n,
        "mean": mean,
        "var": var,
        "sd": sd,
        "min": vmin,
        "quantile25": float(q25),
        "median": float(med),
        "quantile75": float(q75),
        "max": vmax,
        "moments": moments_rows,
    }


@jasp.step(cache="auto")
def _step_normal_mle(
    values: np.ndarray,
    parametrization: str,
    bias_corrected: bool,
    ci_level: float,
) -> dict[str, Any]:
    n = int(len(values))
    df = n - 1
    p_lo = (1.0 - ci_level) / 2.0
    p_hi = 1.0 - p_lo

    var_sample = float(np.var(values, ddof=1))
    chi_lo, chi_hi = stats.chi2.ppf([p_lo, p_hi], df=df).tolist()
    if bias_corrected:
        sigma2 = var_sample
        sigma2_ci = (sigma2 * df / chi_hi, sigma2 * df / chi_lo)
        se_scale = float(df)
    else:
        sigma2 = var_sample * df / n
        sigma2_ci = (sigma2 * n / chi_hi, sigma2 * n / chi_lo)
        se_scale = float(n)

    mu_hat = float(np.mean(values))
    mu_se = math.sqrt(sigma2) / math.sqrt(n)
    t_crit = float(stats.t.ppf(p_hi, df=df))
    mu_ci = (mu_hat - t_crit * mu_se, mu_hat + t_crit * mu_se)

    if parametrization == "sigma2":
        scale_row = {
            "par": "sigma2",
            "parName": "σ²",
            "estimate": sigma2,
            "se": sigma2 * math.sqrt(2.0 / se_scale),
            "lower": sigma2_ci[0],
            "upper": sigma2_ci[1],
        }
    elif parametrization == "sigma":
        sd_hat = math.sqrt(sigma2)
        scale_row = {
            "par": "sigma",
            "parName": "σ",
            "estimate": sd_hat,
            "se": math.sqrt(sigma2 / (2.0 * se_scale)),
            "lower": math.sqrt(sigma2_ci[0]),
            "upper": math.sqrt(sigma2_ci[1]),
        }
    elif parametrization == "tau":
        scale_row = {
            "par": "tau",
            "parName": "τ",
            "estimate": 1.0 / sigma2,
            "se": math.sqrt(2.0 / se_scale) / sigma2,
            "lower": 1.0 / sigma2_ci[1],
            "upper": 1.0 / sigma2_ci[0],
        }
    else:
        scale_row = {
            "par": "kappa",
            "parName": "κ",
            "estimate": 1.0 / math.sqrt(sigma2),
            "se": 1.0 / math.sqrt(2.0 * sigma2 * se_scale),
            "lower": 1.0 / math.sqrt(sigma2_ci[1]),
            "upper": 1.0 / math.sqrt(sigma2_ci[0]),
        }

    loc_row = {
        "par": "mu",
        "parName": "μ",
        "estimate": mu_hat,
        "se": mu_se,
        "lower": mu_ci[0],
        "upper": mu_ci[1],
    }
    return {
        "mu": mu_hat,
        "sd": math.sqrt(sigma2),
        "rows": [loc_row, scale_row],
    }


@jasp.step(cache="auto")
def _step_normal_fit_tests(
    values: np.ndarray,
    mu_hat: float,
    sd_hat: float,
) -> dict[str, tuple[float, float]]:
    n = len(values)
    # R's ks.test switches to asymptotic limiting distribution when ties exist or n >= 100
    has_ties = len(np.unique(values)) < n
    ks_method = "asymp" if (n >= 100 or has_ties) else "exact"
    ks_res = stats.kstest(values, stats.norm(loc=mu_hat, scale=sd_hat).cdf, method=ks_method)
    return {
        "kolmogorovSmirnov": (float(ks_res.statistic), float(ks_res.pvalue)),
        "cramerVonMisses": cvm_norm_test(values, mu_est=mu_hat, sd_est=sd_hat),
        "andersonDarling": ad_norm_test(values, mu_est=mu_hat, sd_est=sd_hat),
        "lillienfors": lilliefors_test(values),
        "shapiroWilk": shapiro_wilk_test(values),
        "shapiroFrancia": shapiro_francia_test(values),
    }


@jasp.step(cache="auto")
def _step_binomial_mle(
    values: np.ndarray,
    size: int,
    ci_level: float,
) -> dict[str, Any]:
    n_obs = int(len(values))
    total_trials = n_obs * size
    p_hat = float(np.sum(values)) / float(total_trials)
    p_hat = max(0.0, min(1.0, p_hat))
    se = math.sqrt(max(0.0, p_hat * (1.0 - p_hat) / float(total_trials)))
    z = float(stats.norm.ppf(1.0 - (1.0 - ci_level) / 2.0))
    lower = p_hat - z * se
    upper = p_hat + z * se
    return {
        "prob": p_hat,
        "rows": [
            {
                "par": "prob",
                "parName": "p",
                "estimate": p_hat,
                "se": se,
                "lower": lower,
                "upper": upper,
            }
        ],
    }


@jasp.step(cache="auto")
def _step_binomial_chi_square(
    values: np.ndarray,
    size: int,
    p_hat: float,
) -> tuple[float, float]:
    uniq, counts = np.unique(values.astype(np.int64), return_counts=True)
    if len(uniq) < 2:
        return math.nan, math.nan
    probs = stats.binom.pmf(uniq, n=size, p=p_hat)
    prob_sum = float(np.sum(probs))
    if not math.isfinite(prob_sum) or prob_sum <= 0.0:
        return math.nan, math.nan
    expected = float(np.sum(counts)) * (probs / prob_sum)
    if np.any(expected <= 0.0):
        return math.nan, math.nan
    res = stats.chisquare(counts.astype(np.float64), f_exp=expected)
    return float(res.statistic), float(res.pvalue)


# ── Shared Plot Builders (Theme-Free Vega-Lite v6) ───────────────────────────


def _highlight_bounds_cont(
    highlight_type: str,
    min_x: float,
    max_x: float,
    hl_min: float,
    hl_max: float,
    lower_max: float,
    upper_min: float,
) -> tuple[float, float]:
    if highlight_type == "minmax":
        lo, hi = min(hl_min, hl_max), max(hl_min, hl_max)
        return lo, hi
    if highlight_type == "lower":
        return min_x, lower_max
    return upper_min, max_x


def _build_normal_pdf_chart(
    mu: float,
    sd: float,
    opts: LSTNormDistOptions,
) -> alt.Chart | alt.LayerChart:
    lo_x = min(opts.min_x, opts.max_x)
    hi_x = max(opts.min_x, opts.max_x)
    if hi_x == lo_x:
        hi_x = lo_x + 1.0
    xs = np.linspace(lo_x, hi_x, 240)
    ys = stats.norm.pdf(xs, loc=mu, scale=sd)
    x_title = "x"
    y_title = "Density"

    curve_df = pl.DataFrame({"x": xs.tolist(), "y": ys.tolist()})
    curve = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[lo_x, hi_x])),
            y=alt.Y("y:Q", title=y_title, scale=alt.Scale(zero=True)),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="x"),
                alt.Tooltip("y:Q", format=".4f", title=y_title),
            ],
        )
    )
    layers: list[alt.Chart] = []

    hl_lo, hl_hi = _highlight_bounds_cont(
        opts.highlight_type, lo_x, hi_x, opts.min, opts.max, opts.lower_max, opts.upper_min
    )
    if opts.highlight_probability:
        cdf_lo = -math.inf if opts.highlight_type == "lower" else hl_lo
        cdf_hi = math.inf if opts.highlight_type == "upper" else hl_hi
        prob_val = float(stats.norm.cdf(cdf_hi, loc=mu, scale=sd) - stats.norm.cdf(cdf_lo, loc=mu, scale=sd))
        shade_lo = max(lo_x, min(hi_x, hl_lo))
        shade_hi = max(lo_x, min(hi_x, hl_hi))
        if shade_hi > shade_lo:
            sx = np.linspace(shade_lo, shade_hi, 140)
            sy = stats.norm.pdf(sx, loc=mu, scale=sd)
            area_df = pl.DataFrame({"x": sx.tolist(), "y": sy.tolist()})
            layers.append(
                alt.Chart(area_df)
                .mark_area(opacity=0.35)
                .encode(
                    x=alt.X("x:Q", title=x_title),
                    y=alt.Y("y:Q", title=y_title),
                )
            )
            w_sum = float(np.sum(sy))
            x_mid = float(np.sum(sx * sy) / w_sum) if w_sum > 0 else 0.5 * (shade_lo + shade_hi)
            y_mid = max(float(stats.norm.pdf(x_mid, loc=mu, scale=sd)) * 0.4, 0.05 * float(np.max(ys)))
            lbl_df = pl.DataFrame({"x": [x_mid], "y": [y_mid], "label": [f"P = {prob_val:.3f}"]})
            layers.append(
                alt.Chart(lbl_df)
                .mark_text(fontSize=12, fontWeight="bold")
                .encode(
                    x=alt.X("x:Q", title=x_title),
                    y=alt.Y("y:Q", title=y_title),
                    text="label:N",
                )
            )

    layers.append(curve)

    if opts.highlight_density:
        if opts.highlight_type == "minmax":
            pts_x = [hl_lo, hl_hi] if hl_lo != hl_hi else [hl_lo]
        elif opts.highlight_type == "lower":
            pts_x = [opts.lower_max]
        else:
            pts_x = [opts.upper_min]
        pts_y = stats.norm.pdf(pts_x, loc=mu, scale=sd).tolist()
        pts_df = pl.DataFrame(
            {
                "x": [float(v) for v in pts_x],
                "y": [float(v) for v in pts_y],
                "y0": [0.0] * len(pts_x),
                "label": [f"f({v:.2f}) = {yv:.3f}" for v, yv in zip(pts_x, pts_y)],
            }
        )
        layers.append(
            alt.Chart(pts_df)
            .mark_rule(strokeDash=[4, 3], strokeWidth=1.4)
            .encode(
                x=alt.X("x:Q", title=x_title),
                y=alt.Y("y0:Q", title=y_title),
                y2="y:Q",
            )
        )
        layers.append(
            alt.Chart(pts_df)
            .mark_point(filled=True, size=80)
            .encode(
                x=alt.X("x:Q", title=x_title),
                y=alt.Y("y:Q", title=y_title),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title="x"),
                    alt.Tooltip("y:Q", format=".4f", title="Density"),
                ],
            )
        )
        layers.append(
            alt.Chart(pts_df)
            .mark_text(dy=-10, fontSize=11)
            .encode(
                x=alt.X("x:Q", title=x_title),
                y=alt.Y("y:Q", title=y_title),
                text="label:N",
            )
        )

    if len(layers) == 1:
        return curve.properties(width=520, height=300)
    return alt.layer(*layers).properties(width=520, height=300)


def _build_normal_cdf_chart(
    mu: float,
    sd: float,
    opts: LSTNormDistOptions,
) -> alt.Chart | alt.LayerChart:
    lo_x = min(opts.min_x, opts.max_x)
    hi_x = max(opts.min_x, opts.max_x)
    if hi_x == lo_x:
        hi_x = lo_x + 1.0
    xs = np.linspace(lo_x, hi_x, 240)
    ys = stats.norm.cdf(xs, loc=mu, scale=sd)
    x_title = "x"
    y_title = "Probability P(X ≤ x)"

    curve = (
        alt.Chart(pl.DataFrame({"x": xs.tolist(), "y": ys.tolist()}))
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[lo_x, hi_x])),
            y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[0.0, 1.0])),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="x"),
                alt.Tooltip("y:Q", format=".4f", title=y_title),
            ],
        )
    )
    layers: list[alt.Chart] = [curve]

    hl_lo, hl_hi = _highlight_bounds_cont(
        opts.highlight_type, lo_x, hi_x, opts.min, opts.max, opts.lower_max, opts.upper_min
    )
    if opts.highlight_type == "minmax":
        pts_x = [hl_lo, hl_hi] if hl_lo != hl_hi else [hl_lo]
    elif opts.highlight_type == "lower":
        pts_x = [opts.lower_max]
    else:
        pts_x = [opts.upper_min]

    if opts.highlight_probability or opts.highlight_density:
        pts_cdf = stats.norm.cdf(pts_x, loc=mu, scale=sd).tolist()
        pts_pdf = stats.norm.pdf(pts_x, loc=mu, scale=sd).tolist()
        pts_df = pl.DataFrame(
            {
                "x": [float(v) for v in pts_x],
                "y": [float(v) for v in pts_cdf],
                "y0": [0.0] * len(pts_x),
                "x0": [lo_x] * len(pts_x),
                "label": [
                    f"F={c:.3f}" + (f" (f={d:.3f})" if opts.highlight_density else "")
                    for c, d in zip(pts_cdf, pts_pdf)
                ],
            }
        )
        if opts.highlight_probability:
            layers.append(
                alt.Chart(pts_df)
                .mark_rule(strokeDash=[4, 3], strokeWidth=1.2)
                .encode(x=alt.X("x:Q", title=x_title), y=alt.Y("y0:Q", title=y_title), y2="y:Q")
            )
            layers.append(
                alt.Chart(pts_df)
                .mark_rule(strokeDash=[4, 3], strokeWidth=1.2)
                .encode(x=alt.X("x0:Q", title=x_title), x2="x:Q", y=alt.Y("y:Q", title=y_title))
            )
        layers.append(
            alt.Chart(pts_df)
            .mark_point(filled=True, size=80)
            .encode(
                x=alt.X("x:Q", title=x_title),
                y=alt.Y("y:Q", title=y_title),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title="x"),
                    alt.Tooltip("y:Q", format=".4f", title=y_title),
                ],
            )
        )
        layers.append(
            alt.Chart(pts_df)
            .mark_text(dx=6, dy=-8, align="left", fontSize=11)
            .encode(x=alt.X("x:Q", title=x_title), y=alt.Y("y:Q", title=y_title), text="label:N")
        )

    if len(layers) == 1:
        return curve.properties(width=520, height=300)
    return alt.layer(*layers).properties(width=520, height=300)


def _build_normal_qf_chart(mu: float, sd: float, opts: LSTNormDistOptions) -> alt.Chart:
    lo_x = min(opts.min_x, opts.max_x)
    hi_x = max(opts.min_x, opts.max_x)
    if hi_x == lo_x:
        hi_x = lo_x + 1.0
    p_lo = max(1e-6, min(1.0 - 1e-6, float(stats.norm.cdf(lo_x, loc=mu, scale=sd))))
    p_hi = max(1e-6, min(1.0 - 1e-6, float(stats.norm.cdf(hi_x, loc=mu, scale=sd))))
    if p_hi <= p_lo:
        p_lo, p_hi = 0.001, 0.999
    ps = np.linspace(p_lo, p_hi, 200)
    qs = stats.norm.ppf(ps, loc=mu, scale=sd)
    df = pl.DataFrame({"p": ps.tolist(), "q": qs.tolist()})
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("p:Q", title="Probability P(X ≤ x)", scale=alt.Scale(domain=[0.0, 1.0])),
            y=alt.Y("q:Q", title="x", scale=alt.Scale(domain=[lo_x, hi_x])),
            tooltip=[
                alt.Tooltip("p:Q", format=".3f", title="p"),
                alt.Tooltip("q:Q", format=".3f", title="Quantile x"),
            ],
        )
        .properties(width=520, height=300)
    )


def _build_binomial_pmf_chart(opts: LSTBinomDistOptions) -> alt.Chart | alt.LayerChart:
    n_trials = opts.size
    lo_k = max(0, int(math.floor(min(opts.min_x, opts.max_x))))
    hi_k = min(n_trials, int(math.ceil(max(opts.min_x, opts.max_x))))
    if hi_k < lo_k:
        lo_k, hi_k = 0, n_trials
    ks = np.arange(lo_k, hi_k + 1, dtype=np.int64)
    pmf = stats.binom.pmf(ks, n=n_trials, p=opts.prob)

    hl_lo = min(opts.min, opts.max)
    hl_hi = max(opts.min, opts.max)
    status = []
    for k in ks.tolist():
        if opts.highlight_probability and hl_lo <= k <= hl_hi:
            status.append("Highlighted Interval")
        elif opts.highlight_density and k in (hl_lo, hl_hi):
            status.append("Selected Point")
        else:
            status.append("Mass")

    df = pl.DataFrame(
        {
            "k": [int(k) for k in ks.tolist()],
            "pmf": [float(v) for v in pmf.tolist()],
            "status": status,
        }
    )
    x_title = "x"
    y_title = "Probability P(X = x)"
    has_hl = any(s != "Mass" for s in status)
    bars_enc: dict[str, Any] = {
        "x": alt.X("k:O", title=x_title),
        "y": alt.Y("pmf:Q", title=y_title, scale=alt.Scale(zero=True)),
        "tooltip": [
            alt.Tooltip("k:O", title="x"),
            alt.Tooltip("pmf:Q", format=".4f", title="P(X = x)"),
        ],
    }
    if has_hl:
        bars_enc["color"] = alt.Color("status:N", title="Region", legend=alt.Legend(title="Region"))
    bars = alt.Chart(df).mark_bar(opacity=0.85, strokeWidth=0.8).encode(**bars_enc)
    layers: list[alt.Chart] = [bars]
    if opts.highlight_probability:
        in_range = ks[(ks >= hl_lo) & (ks <= hl_hi)]
        if len(in_range) > 0:
            p_sum = float(np.sum(stats.binom.pmf(in_range, n=n_trials, p=opts.prob)))
            peak_idx = int(np.argmax(stats.binom.pmf(in_range, n=n_trials, p=opts.prob)))
            k_lbl = int(in_range[peak_idx])
            y_lbl = float(stats.binom.pmf(k_lbl, n=n_trials, p=opts.prob)) + 0.04 * max(float(np.max(pmf)), 1e-3)
            lbl_df = pl.DataFrame({"k": [k_lbl], "y": [y_lbl], "text": [f"P = {p_sum:.3f}"]})
            layers.append(
                alt.Chart(lbl_df)
                .mark_text(dy=-8, fontSize=11, fontWeight="bold")
                .encode(x=alt.X("k:O", title=x_title), y=alt.Y("y:Q", title=y_title), text="text:N")
            )
    if opts.highlight_density:
        pts_k = [k for k in sorted({hl_lo, hl_hi}) if lo_k <= k <= hi_k]
        if pts_k:
            pts_y = stats.binom.pmf(pts_k, n=n_trials, p=opts.prob).tolist()
            pts_df = pl.DataFrame(
                {"k": pts_k, "y": [float(v) for v in pts_y], "text": [f"{v:.3f}" for v in pts_y]}
            )
            layers.append(
                alt.Chart(pts_df)
                .mark_text(dy=-10, fontSize=10)
                .encode(x=alt.X("k:O", title=x_title), y=alt.Y("y:Q", title=y_title), text="text:N")
            )

    if len(layers) == 1:
        return bars.properties(width=520, height=300)
    chart = alt.layer(*layers).properties(width=520, height=300)
    if has_hl:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def _build_binomial_cmf_chart(opts: LSTBinomDistOptions) -> alt.Chart | alt.LayerChart:
    n_trials = opts.size
    lo_k = max(0, int(math.floor(min(opts.min_x, opts.max_x))))
    hi_k = min(n_trials, int(math.ceil(max(opts.min_x, opts.max_x))))
    if hi_k < lo_k:
        lo_k, hi_k = 0, n_trials
    ks = np.arange(lo_k, hi_k + 1, dtype=np.int64)
    cmf = stats.binom.cdf(ks, n=n_trials, p=opts.prob)

    hl_lo = min(opts.min, opts.max)
    hl_hi = max(opts.min, opts.max)
    hl_keys = set()
    if opts.highlight_probability or opts.highlight_density:
        hl_keys = {hl_lo, hl_hi}
    status = ["Selected" if int(k) in hl_keys else "CDF" for k in ks.tolist()]

    df = pl.DataFrame(
        {"k": [int(k) for k in ks.tolist()], "cmf": [float(v) for v in cmf.tolist()], "status": status}
    )
    x_title = "x"
    y_title = "Probability P(X ≤ x)"
    has_hl = bool(hl_keys)
    cmf_enc: dict[str, Any] = {
        "x": alt.X("k:O", title=x_title),
        "y": alt.Y("cmf:Q", title=y_title, scale=alt.Scale(domain=[0.0, 1.0])),
        "tooltip": [
            alt.Tooltip("k:O", title="x"),
            alt.Tooltip("cmf:Q", format=".4f", title="P(X ≤ x)"),
        ],
    }
    if has_hl:
        cmf_enc["color"] = alt.Color("status:N", title="Region", legend=alt.Legend(title="Region"))
    bars = alt.Chart(df).mark_bar(opacity=0.85, strokeWidth=0.8).encode(**cmf_enc)
    layers: list[alt.Chart] = [bars]
    if opts.highlight_probability:
        pts_k = [k for k in sorted(hl_keys) if lo_k <= k <= hi_k]
        if pts_k:
            pts_y = stats.binom.cdf(pts_k, n=n_trials, p=opts.prob).tolist()
            lbl_df = pl.DataFrame(
                {"k": pts_k, "y": [float(v) for v in pts_y], "text": [f"{v:.2f}" for v in pts_y]}
            )
            layers.append(
                alt.Chart(lbl_df)
                .mark_text(dy=-8, fontSize=10)
                .encode(x=alt.X("k:O", title=x_title), y=alt.Y("y:Q", title=y_title), text="text:N")
            )
    if len(layers) == 1:
        return bars.properties(width=520, height=300)
    chart = alt.layer(*layers).properties(width=520, height=300)
    if has_hl:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def _build_ecdf_chart(
    values: np.ndarray,
    var_label: str,
    *,
    fitted_cdf: tuple[np.ndarray, np.ndarray] | None = None,
) -> alt.LayerChart | alt.Chart:
    sorted_x = np.sort(values)
    n = len(sorted_x)
    probs = np.arange(1, n + 1, dtype=np.float64) / float(n)
    x_title = var_label
    y_title = "Probability P(X ≤ x)"

    emp_df = pl.DataFrame(
        {
            "x": sorted_x.tolist(),
            "y": probs.tolist(),
            "series": ["Empirical"] * n,
        }
    )
    emp_enc: dict[str, Any] = {
        "x": alt.X("x:Q", title=x_title),
        "y": alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[0.0, 1.0])),
        "tooltip": [
            alt.Tooltip("x:Q", format=".3f", title=x_title),
            alt.Tooltip("y:Q", format=".3f", title="ECDF"),
        ],
    }
    if fitted_cdf is not None:
        emp_enc["color"] = alt.Color("series:N", title="Curve", legend=alt.Legend(title="Curve"))
    layers: list[alt.Chart] = [
        alt.Chart(emp_df)
        .mark_line(interpolate="step-after", strokeWidth=2.0)
        .encode(**emp_enc)
    ]
    if fitted_cdf is not None:
        gx, gy = fitted_cdf
        fit_df = pl.DataFrame(
            {
                "x": gx.tolist(),
                "y": gy.tolist(),
                "series": ["Theoretical CDF"] * len(gx),
            }
        )
        layers.append(
            alt.Chart(fit_df)
            .mark_line(strokeDash=[5, 3], strokeWidth=2.0)
            .encode(
                x=alt.X("x:Q", title=x_title),
                y=alt.Y("y:Q", title=y_title),
                color=alt.Color("series:N", title="Curve", legend=alt.Legend(title="Curve")),
            )
        )
    rug_df = pl.DataFrame({"x": sorted_x[:2000].tolist(), "y": [0.0] * min(n, 2000)})
    layers.append(
        alt.Chart(rug_df)
        .mark_tick(thickness=1.0, size=7, opacity=0.5)
        .encode(x=alt.X("x:Q", title=x_title), y=alt.Y("y:Q", title=y_title))
    )
    chart = alt.layer(*layers).properties(width=500, height=300)
    if fitted_cdf is not None:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def _build_fitted_qq_chart(
    values: np.ndarray,
    row_ids: np.ndarray,
    theo_ppf: Any,
    *,
    pdf_fn: Any = None,
    ci_level: float | None = None,
) -> alt.LayerChart:
    order = np.argsort(values, kind="mergesort")
    sample_sorted = values[order]
    rids_sorted = row_ids[order]
    n = len(sample_sorted)
    a = 0.375 if n <= 10 else 0.5
    probs = (np.arange(1, n + 1, dtype=np.float64) - a) / (n + 1.0 - 2.0 * a)
    theo = np.asarray(theo_ppf(probs), dtype=np.float64)

    lo = float(min(np.min(theo), np.min(sample_sorted)))
    hi = float(max(np.max(theo), np.max(sample_sorted)))
    ref_df = pl.DataFrame({"x": [lo, hi], "y": [lo, hi]})

    layers: list[alt.Chart] = []
    if ci_level is not None and pdf_fn is not None and n >= 3:
        slope = float(np.polyfit(theo, sample_sorted, 1)[0]) if float(np.ptp(theo)) > 0 else 1.0
        z_crit = float(stats.norm.ppf(0.5 + 0.5 * ci_level))
        dens = np.maximum(np.asarray(pdf_fn(theo), dtype=np.float64), 1e-12)
        se = np.sqrt(probs * (1.0 - probs) / n) * abs(slope) / dens
        band_df = pl.DataFrame(
            {
                "x": theo.tolist(),
                "lower": (theo - z_crit * se).tolist(),
                "upper": (theo + z_crit * se).tolist(),
            }
        )
        layers.append(
            alt.Chart(band_df)
            .mark_area(opacity=0.22)
            .encode(
                x=alt.X("x:Q", title="Theoretical"),
                y=alt.Y("lower:Q", title="Sample"),
                y2="upper:Q",
            )
        )

    layers.append(
        alt.Chart(ref_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75)
        .encode(
            x=alt.X("x:Q", title="Theoretical", scale=alt.Scale(zero=False)),
            y=alt.Y("y:Q", title="Sample", scale=alt.Scale(zero=False)),
        )
    )
    pts_df = pl.DataFrame(
        {
            "_row_id": rids_sorted.tolist(),
            "theoretical": theo.tolist(),
            "sample": sample_sorted.tolist(),
        }
    )
    layers.append(
        alt.Chart(pts_df)
        .mark_circle(size=45, opacity=0.8)
        .encode(
            x=alt.X("theoretical:Q", title="Theoretical", scale=alt.Scale(zero=False)),
            y=alt.Y("sample:Q", title="Sample", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("theoretical:Q", format=".3f", title="Theoretical"),
                alt.Tooltip("sample:Q", format=".3f", title="Sample"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=460, height=320)


def _build_fitted_pp_chart(
    values: np.ndarray,
    row_ids: np.ndarray,
    cdf_fn: Any,
    *,
    ci_level: float | None = None,
) -> alt.LayerChart:
    order = np.argsort(values, kind="mergesort")
    sample_sorted = values[order]
    rids_sorted = row_ids[order]
    n = len(sample_sorted)
    a = 0.375 if n <= 10 else 0.5
    emp_p = (np.arange(1, n + 1, dtype=np.float64) - a) / (n + 1.0 - 2.0 * a)
    theo_p = np.sort(np.asarray(cdf_fn(sample_sorted), dtype=np.float64))

    layers: list[alt.Chart] = []
    if ci_level is not None and n >= 3:
        alpha = 1.0 - ci_level
        idx = np.arange(1, n + 1, dtype=np.float64)
        lower = stats.beta.ppf(alpha / 2.0, idx, n - idx + 1.0)
        upper = stats.beta.ppf(1.0 - alpha / 2.0, idx, n - idx + 1.0)
        band_df = pl.DataFrame(
            {
                "y": emp_p.tolist(),
                "lower": lower.tolist(),
                "upper": upper.tolist(),
            }
        )
        layers.append(
            alt.Chart(band_df)
            .mark_area(orient="horizontal", opacity=0.22)
            .encode(
                x=alt.X("lower:Q", title="Theoretical", scale=alt.Scale(domain=[0.0, 1.0])),
                x2="upper:Q",
                y=alt.Y("y:Q", title="Sample", scale=alt.Scale(domain=[0.0, 1.0])),
            )
        )

    ref_df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
    layers.append(
        alt.Chart(ref_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75)
        .encode(
            x=alt.X("x:Q", title="Theoretical", scale=alt.Scale(domain=[0.0, 1.0])),
            y=alt.Y("y:Q", title="Sample", scale=alt.Scale(domain=[0.0, 1.0])),
        )
    )
    pts_df = pl.DataFrame(
        {
            "_row_id": rids_sorted.tolist(),
            "theoretical": theo_p.tolist(),
            "sample": emp_p.tolist(),
        }
    )
    layers.append(
        alt.Chart(pts_df)
        .mark_circle(size=45, opacity=0.8)
        .encode(
            x=alt.X("theoretical:Q", title="Theoretical", scale=alt.Scale(domain=[0.0, 1.0])),
            y=alt.Y("sample:Q", title="Sample", scale=alt.Scale(domain=[0.0, 1.0])),
            tooltip=[
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("theoretical:Q", format=".3f", title="Theoretical"),
                alt.Tooltip("sample:Q", format=".3f", title="Sample"),
            ],
        )
    )
    return alt.layer(*layers).properties(width=460, height=320)


def _emit_descriptives_and_moments_tables(
    report: jasp.Report,
    summary: dict[str, Any],
    var_label: str,
    *,
    show_summary: bool,
    show_moments: bool,
) -> None:
    if show_summary:
        report.table(
            "descriptives_summary",
            title=f"Descriptives — {var_label}",
            columns=[
                jasp.TableColumn(key="variable", label="Variable", type="string"),
                jasp.TableColumn(key="sampleSize", label="n", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="var", label="Variance", type="number"),
                jasp.TableColumn(key="sd", label="Std. deviation", type="number"),
                jasp.TableColumn(key="min", label="Minimum", type="number"),
                jasp.TableColumn(key="quantile25", label="25% Quantile", type="number"),
                jasp.TableColumn(key="median", label="Median", type="number"),
                jasp.TableColumn(key="quantile75", label="75% Quantile", type="number"),
                jasp.TableColumn(key="max", label="Maximum", type="number"),
            ],
            rows=[
                {
                    "variable": var_label,
                    "sampleSize": summary["n"],
                    "mean": summary["mean"],
                    "var": summary["var"],
                    "sd": summary["sd"],
                    "min": summary["min"],
                    "quantile25": summary["quantile25"],
                    "median": summary["median"],
                    "quantile75": summary["quantile75"],
                    "max": summary["max"],
                }
            ],
        )

    if show_moments:
        report.table(
            "observed_moments",
            title=f"Observed Moments — {var_label}",
            columns=[
                jasp.TableColumn(key="moment", label="Moment", type="int"),
                jasp.TableColumn(key="raw", label="Raw", type="number"),
                jasp.TableColumn(key="central", label="Central", type="number"),
            ],
            rows=summary["moments"],
        )


def _emit_mle_table(
    report: jasp.Report,
    mle_rows: list[dict[str, Any]],
    opts: LSTNormDistOptions | LSTBinomDistOptions,
    *,
    footnotes: list[dict[str, Any]],
) -> None:
    if not opts.output_estimates:
        return
    cols = [
        jasp.TableColumn(key="parName", label="Parameter", type="string"),
        jasp.TableColumn(key="estimate", label="Estimate", type="number"),
    ]
    if opts.output_se:
        cols.append(jasp.TableColumn(key="se", label="SE", type="number"))
    if opts.ci_interval:
        pct = f"{opts.ci_interval_interval * 100:g}% CI"
        cols.append(jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=pct))
        cols.append(jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=pct))
    valid_keys = {c.key for c in cols}
    filtered_rows = [{k: v for k, v in r.items() if k in valid_keys} for r in mle_rows]
    report.table(
        "estimated_parameters",
        title="Estimated Parameters",
        columns=cols,
        rows=filtered_rows,
        footnotes=footnotes,
    )


# ── Analysis 1: LSTnormDist ──────────────────────────────────────────────────


@jasp.analysis("LSTnormDist")
def lst_norm_dist(data: jasp.Dataset, opts: LSTNormDistOptions) -> jasp.Report:
    report = jasp.Report()

    if opts.var_value <= 0.0 or not math.isfinite(opts.var_value):
        report.callout(
            "invalid_params",
            "Scale/variance/precision parameter must be strictly positive.",
            level="warning",
            title="Invalid Parameter",
        )
        return report

    sd = _normal_sd_from_param(opts.parametrization, opts.var_value)

    if opts.explanatory_text:
        report.text(
            "intro_text",
            (
                "### Demonstration of the Normal Distribution\n\n"
                "Explore the theoretical Normal (Gaussian) probability density function (PDF), "
                "cumulative distribution function (CDF), and quantile function (QF), generate random samples, "
                "and assess parameter estimates and goodness-of-fit on observed variables."
            ),
            title="Demonstration of the Normal Distribution",
        )

    if opts.pars_support_moments:
        param_desc = {
            "sigma2": ("variance: σ² ∈ ℝ⁺", "σ²"),
            "sigma": ("standard deviation: σ ∈ ℝ⁺", "σ²"),
            "tau": ("precision: τ ∈ ℝ⁺", "1 / τ"),
            "kappa": ("square root of precision: κ ∈ ℝ⁺", "1 / κ²"),
        }[opts.parametrization]
        report.text(
            "pars_support_moments",
            (
                f"**Parameters**\n- mean: μ ∈ ℝ (μ = {opts.mu:.4g})\n"
                f"- {param_desc[0]} (value = {opts.var_value:.4g}, σ = {sd:.4g})\n\n"
                f"**Support**\n- x ∈ ℝ\n\n"
                f"**Moments**\n- E(X) = μ = {opts.mu:.4g}\n- Var(X) = {param_desc[1]} = {sd**2:.4g}"
            ),
            title="Parameters, Support, and Moments",
        )

    if opts.plot_pdf:
        report.plot(
            "plots/pdf",
            title="Density Plot (PDF)",
            spec_or_chart=_build_normal_pdf_chart(opts.mu, sd, opts),
            width=520,
            height=300,
        )
    if opts.plot_cdf:
        report.plot(
            "plots/cdf",
            title="Cumulative Probability Plot (CDF)",
            spec_or_chart=_build_normal_cdf_chart(opts.mu, sd, opts),
            width=520,
            height=300,
        )
    if opts.plot_qf:
        report.plot(
            "plots/qf",
            title="Quantile Plot (QF)",
            spec_or_chart=_build_normal_qf_chart(opts.mu, sd, opts),
            width=520,
            height=300,
        )
    if opts.formulas and (opts.plot_pdf or opts.plot_cdf or opts.plot_qf):
        report.text(
            "formulas_text",
            (
                f"**Normal Distribution Formula**\n\n"
                f"f(x; μ={opts.mu:.4g}, σ={sd:.4g}) = "
                f"(2πσ²)⁻¹/² exp(-(x - μ)² / (2σ²))"
            ),
            title="Formula",
        )

    # Optional simulated output (column into active dataset, or new workspace dataset when 0-row/0-input)
    if opts.new_variable_name:
        seed_val = opts.seed + (1000 if opts.simulate_now else 0)
        rng = np.random.default_rng(seed_val)
        if data is not None and data.num_rows > 0:
            n_gen = min(max(1, opts.sample_size), data.base_rows) if opts.sample_size > 0 else data.base_rows
            draws = rng.normal(opts.mu, sd, size=n_gen)
            rids = list(range(n_gen)) if n_gen != data.base_rows else None
            report.output_column(
                "simulated_normal",
                name=opts.new_variable_name,
                values=draws,
                target=data,
                column_type="scale",
                row_ids=rids,
                description=f"Simulated Normal(mu={opts.mu}, sd={sd}) sample",
            )
        else:
            n_gen = max(1, int(opts.sample_size)) if opts.sample_size > 0 else 100
            draws = rng.normal(opts.mu, sd, size=n_gen)
            col_name = opts.new_variable_name.strip() or "sample"
            report.output_dataset(
                "simulated_normal_dataset",
                title=f"Normal Distribution ({col_name})",
                data=pl.DataFrame({col_name: draws}),
                description=f"Simulated {n_gen}-row Normal(mu={opts.mu}, sd={sd}) sample (seed={opts.seed}).",
                column_types={col_name: "scale"},
                commit="manual",
            )

    # Variable-input mode
    if opts.variable:
        if opts.variable not in data.columns:
            report.callout(
                "missing_var",
                f"Selected variable '{opts.variable}' was not found in the active dataset.",
                level="warning",
                title="Missing Variable",
            )
            return report

        values, row_ids, var_label = extract_numeric_column(data, opts.variable)
        n = len(values)
        if n < 2 or float(np.ptp(values)) == 0.0:
            report.callout(
                "insufficient_data",
                f"Variable '{var_label}' needs at least 2 finite observations with non-zero variance.",
                level="warning",
                title="Insufficient Data",
            )
            return report

        summary = _step_sample_summary_and_moments(values, opts.moments_up_to)
        _emit_descriptives_and_moments_tables(
            report,
            summary,
            var_label,
            show_summary=opts.summary,
            show_moments=opts.moments,
        )

        if opts.histogram:
            edges = np.linspace(float(np.min(values)), float(np.max(values)), max(1, opts.histogram_bins) + 1)
            counts, _ = np.histogram(values, bins=edges)
            rel_freq = counts.astype(np.float64) / float(n)
            hist_df = pl.DataFrame(
                {
                    "bin_start": edges[:-1].tolist(),
                    "bin_end": edges[1:].tolist(),
                    "rel_freq": rel_freq.tolist(),
                    "count": counts.astype(int).tolist(),
                }
            )
            hist_chart = (
                alt.Chart(hist_df)
                .mark_bar(opacity=0.82, strokeWidth=0.6)
                .encode(
                    x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=var_label),
                    x2="bin_end:Q",
                    y=alt.Y("rel_freq:Q", title=f"Rel. Freq ({var_label} in bin)"),
                    tooltip=[
                        alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                        alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                        alt.Tooltip("count:Q", title="Count"),
                        alt.Tooltip("rel_freq:Q", format=".4f", title="Rel. Freq"),
                    ],
                )
                .properties(width=500, height=300)
            )
            report.plot("plots/empirical_histogram", title="Histogram", spec_or_chart=hist_chart, width=500, height=300)

        if opts.ecdf:
            report.plot(
                "plots/empirical_ecdf",
                title="Empirical Cumulative Distribution",
                spec_or_chart=_build_ecdf_chart(values, var_label),
                width=500,
                height=300,
            )

        any_fit = any(
            [
                opts.est_pdf,
                opts.qqplot,
                opts.est_cdf,
                opts.ppplot,
                opts.kolmogorov_smirnov,
                opts.cramer_von_misses,
                opts.anderson_darling,
                opts.lillienfors,
                opts.shapiro_wilk,
                opts.shapiro_francia,
            ]
        )
        if opts.method_mle or any_fit:
            mle = _step_normal_mle(
                values, opts.parametrization, opts.bias_corrected, opts.ci_interval_interval
            )
            footnotes: list[dict[str, Any]] = []
            if opts.bias_corrected:
                footnotes.append(
                    {
                        "id": "bessel",
                        "text": "Unbiased with Bessel's correction.",
                        "target": {"row": 1, "col": "estimate"},
                    }
                )
            _emit_mle_table(report, mle["rows"], opts, footnotes=footnotes)

            mu_hat = float(mle["mu"])
            sd_hat = float(mle["sd"])

            # Fit Statistics Table
            requested_tests = [
                ("kolmogorovSmirnov", "Kolmogorov-Smirnov", opts.kolmogorov_smirnov),
                ("cramerVonMisses", "Cramér-von Mises", opts.cramer_von_misses),
                ("andersonDarling", "Anderson-Darling", opts.anderson_darling),
                ("lillienfors", "Lilliefors", opts.lillienfors),
                ("shapiroWilk", "Shapiro-Wilk", opts.shapiro_wilk),
                ("shapiroFrancia", "Shapiro-Francia", opts.shapiro_francia),
            ]
            active_tests = [(k, lbl) for k, lbl, flag in requested_tests if flag]
            if active_tests:
                test_res = _step_normal_fit_tests(values, mu_hat, sd_hat)
                fit_rows: list[dict[str, Any]] = []
                fit_footnotes: list[dict[str, Any]] = []
                for idx_row, (tkey, tlabel) in enumerate(active_tests):
                    stat_v, p_v = test_res[tkey]
                    fit_rows.append({"test": tlabel, "statistic": stat_v, "pvalue": p_v})
                    if tkey in ("cramerVonMisses", "andersonDarling") and n <= 7:
                        fit_footnotes.append(
                            {
                                "id": f"small_sample_{tkey}",
                                "text": (
                                    "Using Braun (1980) / goftest small-sample approximation (n ≤ 7), "
                                    "which tends to be inaccurate for very small sample sizes."
                                ),
                                "target": {"row": idx_row, "col": "statistic"},
                            }
                        )
                    elif tkey in ("shapiroWilk", "shapiroFrancia"):
                        min_n = 3 if tkey == "shapiroWilk" else 5
                        if n > 5000:
                            fit_footnotes.append(
                                {
                                    "id": f"skip_{tkey}",
                                    "text": f"Test not computed: the variable has more than 5000 observations (n = {n}).",
                                    "target": {"row": idx_row, "col": "statistic"},
                                }
                            )
                        elif n < min_n:
                            fit_footnotes.append(
                                {
                                    "id": f"skip_{tkey}",
                                    "text": f"Test not computed: the variable has too few observations (n = {n}).",
                                    "target": {"row": idx_row, "col": "statistic"},
                                }
                            )
                report.table(
                    "fit_statistics",
                    title="Fit Statistics",
                    columns=[
                        jasp.TableColumn(key="test", label="Test", type="string"),
                        jasp.TableColumn(key="statistic", label="Statistic", type="number"),
                        jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
                    ],
                    rows=fit_rows,
                    footnotes=fit_footnotes,
                )

            if opts.est_pdf:
                edges = np.linspace(float(np.min(values)), float(np.max(values)), 31)
                counts, _ = np.histogram(values, bins=edges, density=True)
                hist_df = pl.DataFrame(
                    {"bin_start": edges[:-1].tolist(), "bin_end": edges[1:].tolist(), "density": counts.tolist()}
                )
                gx = np.linspace(float(edges[0]), float(edges[-1]), 200)
                gy = stats.norm.pdf(gx, loc=mu_hat, scale=sd_hat)
                fit_df = pl.DataFrame({"x": gx.tolist(), "y": gy.tolist()})
                rug_df = pl.DataFrame({"x": values[:2000].tolist(), "y": [0.0] * min(n, 2000)})
                est_pdf_chart = alt.layer(
                    alt.Chart(hist_df)
                    .mark_bar(opacity=0.65, strokeWidth=0.6)
                    .encode(
                        x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=var_label),
                        x2="bin_end:Q",
                        y=alt.Y("density:Q", title="Density"),
                        tooltip=[
                            alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                            alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                            alt.Tooltip("density:Q", format=".4f", title="Empirical Density"),
                        ],
                    ),
                    alt.Chart(fit_df)
                    .mark_line(strokeWidth=2.0, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=var_label),
                        y=alt.Y("y:Q", title="Density"),
                        tooltip=[
                            alt.Tooltip("x:Q", format=".3f", title=var_label),
                            alt.Tooltip("y:Q", format=".4f", title="Theoretical PDF"),
                        ],
                    ),
                    alt.Chart(rug_df)
                    .mark_tick(thickness=1.0, size=7, opacity=0.5)
                    .encode(x=alt.X("x:Q", title=var_label), y=alt.Y("y:Q", title="Density")),
                ).properties(width=500, height=300)
                report.plot("plots/fit_pdf", title="Histogram vs. Theoretical PDF", spec_or_chart=est_pdf_chart, width=500, height=300)

            if opts.qqplot:
                qq_chart = _build_fitted_qq_chart(
                    values,
                    row_ids,
                    lambda p: stats.norm.ppf(p, loc=mu_hat, scale=sd_hat),
                    pdf_fn=lambda q: stats.norm.pdf(q, loc=mu_hat, scale=sd_hat),
                    ci_level=opts.qq_plot_ci_level if opts.qq_plot_ci else None,
                )
                report.plot("plots/fit_qq", title="Q-Q Plot", spec_or_chart=qq_chart, width=460, height=320)

            if opts.est_cdf:
                gx = np.linspace(float(np.min(values)), float(np.max(values)), 200)
                gy = stats.norm.cdf(gx, loc=mu_hat, scale=sd_hat)
                report.plot(
                    "plots/fit_cdf",
                    title="Empirical vs. Theoretical CDF",
                    spec_or_chart=_build_ecdf_chart(values, var_label, fitted_cdf=(gx, gy)),
                    width=500,
                    height=300,
                )

            if opts.ppplot:
                pp_chart = _build_fitted_pp_chart(
                    values,
                    row_ids,
                    lambda q: stats.norm.cdf(q, loc=mu_hat, scale=sd_hat),
                    ci_level=opts.pp_plot_ci_level if opts.pp_plot_ci else None,
                )
                report.plot("plots/fit_pp", title="P-P Plot", spec_or_chart=pp_chart, width=460, height=320)

    return report


# ── Analysis 2: LSTbinomDist ─────────────────────────────────────────────────


@jasp.analysis("LSTbinomDist")
def lst_binom_dist(data: jasp.Dataset, opts: LSTBinomDistOptions) -> jasp.Report:
    report = jasp.Report()

    if opts.explanatory_text:
        report.text(
            "intro_text",
            (
                "### Demonstration of the Binomial Distribution\n\n"
                "Explore the discrete Binomial probability mass function (PMF) and cumulative distribution function (CMF) "
                "for n trials with success probability p, generate samples, or fit p to observed integer count data."
            ),
            title="Demonstration of the Binomial Distribution",
        )

    if opts.pars_support_moments:
        mean_th = opts.size * opts.prob
        var_th = opts.size * opts.prob * (1.0 - opts.prob)
        report.text(
            "pars_support_moments",
            (
                f"**Parameters**\n- probability of success: p ∈ [0, 1] (p = {opts.prob:.4g})\n"
                f"- number of trials: n ∈ ℤ≥0 (n = {opts.size})\n\n"
                f"**Support**\n- x ∈ {{0, 1, ..., {opts.size}}}\n\n"
                f"**Moments**\n- E(X) = np = {mean_th:.4g}\n- Var(X) = np(1 - p) = {var_th:.4g}"
            ),
            title="Parameters, Support, and Moments",
        )

    if opts.plot_pmf:
        report.plot(
            "plots/pmf",
            title="Probability Mass Plot (PMF)",
            spec_or_chart=_build_binomial_pmf_chart(opts),
            width=520,
            height=300,
        )
    if opts.plot_cmf:
        report.plot(
            "plots/cmf",
            title="Cumulative Probability Plot (CMF)",
            spec_or_chart=_build_binomial_cmf_chart(opts),
            width=520,
            height=300,
        )
    if opts.formulas and (opts.plot_pmf or opts.plot_cmf):
        report.text(
            "formulas_text",
            f"**Binomial PMF Formula**\n\nf(x; n={opts.size}, p={opts.prob:.4g}) = C(n, x) pˣ (1 - p)ⁿ⁻ˣ",
            title="Formula",
        )

    if opts.new_variable_name:
        seed_val = opts.seed + (1000 if opts.simulate_now else 0)
        rng = np.random.default_rng(seed_val)
        if data is not None and data.num_rows > 0:
            n_gen = min(max(1, opts.sample_size), data.base_rows) if opts.sample_size > 0 else data.base_rows
            draws = rng.binomial(opts.size, opts.prob, size=n_gen)
            rids = list(range(n_gen)) if n_gen != data.base_rows else None
            report.output_column(
                "simulated_binomial",
                name=opts.new_variable_name,
                values=draws,
                target=data,
                column_type="scale",
                row_ids=rids,
                description=f"Simulated Binomial(n={opts.size}, p={opts.prob}) sample",
            )
        else:
            n_gen = max(1, int(opts.sample_size)) if opts.sample_size > 0 else 100
            draws = rng.binomial(opts.size, opts.prob, size=n_gen)
            col_name = opts.new_variable_name.strip() or "sample"
            report.output_dataset(
                "simulated_binomial_dataset",
                title=f"Binomial Distribution ({col_name})",
                data=pl.DataFrame({col_name: draws}),
                description=f"Simulated {n_gen}-row Binomial(n={opts.size}, p={opts.prob}) sample (seed={opts.seed}).",
                column_types={col_name: "scale"},
                commit="manual",
            )

    if opts.variable:
        if opts.variable not in data.columns:
            report.callout(
                "missing_var",
                f"Selected variable '{opts.variable}' was not found in the active dataset.",
                level="warning",
                title="Missing Variable",
            )
            return report

        values, row_ids, var_label = extract_numeric_column(data, opts.variable)
        n = len(values)
        if n < 1:
            report.callout(
                "insufficient_data",
                f"Variable '{var_label}' has no finite observations.",
                level="warning",
                title="Insufficient Data",
            )
            return report
        if np.any((values % 1.0) != 0.0) or np.any(values < 0.0) or np.any(values > float(opts.size)):
            report.callout(
                "invalid_discrete",
                f"Variable '{var_label}' must contain integer counts in [0, {opts.size}].",
                level="warning",
                title="Invalid Binomial Data",
            )
            return report
        if n < 2 or float(np.ptp(values)) == 0.0:
            report.callout(
                "insufficient_data",
                f"Variable '{var_label}' needs at least 2 finite observations with non-zero variance.",
                level="warning",
                title="Insufficient Data",
            )
            return report

        summary = _step_sample_summary_and_moments(values, opts.moments_up_to)
        _emit_descriptives_and_moments_tables(
            report,
            summary,
            var_label,
            show_summary=opts.summary,
            show_moments=opts.moments,
        )

        if opts.histogram:
            ks = np.arange(int(np.min(values)), int(np.max(values)) + 1, dtype=np.int64)
            counts = np.array([int(np.sum(values == k)) for k in ks], dtype=np.int64)
            rel_freq = counts.astype(np.float64) / float(n)
            bar_df = pl.DataFrame(
                {"k": [int(k) for k in ks.tolist()], "rel_freq": rel_freq.tolist(), "count": counts.tolist()}
            )
            bar_chart = (
                alt.Chart(bar_df)
                .mark_bar(opacity=0.82, strokeWidth=0.6)
                .encode(
                    x=alt.X("k:O", title=var_label),
                    y=alt.Y("rel_freq:Q", title=f"Rel. Freq ({var_label})"),
                    tooltip=[
                        alt.Tooltip("k:O", title=var_label),
                        alt.Tooltip("count:Q", title="Count"),
                        alt.Tooltip("rel_freq:Q", format=".4f", title="Rel. Freq"),
                    ],
                )
                .properties(width=500, height=300)
            )
            report.plot("plots/empirical_barplot", title="Bar Plot", spec_or_chart=bar_chart, width=500, height=300)

        if opts.ecdf:
            report.plot(
                "plots/empirical_ecdf",
                title="Empirical Cumulative Distribution",
                spec_or_chart=_build_ecdf_chart(values, var_label),
                width=500,
                height=300,
            )

        any_fit = any([opts.est_pmf, opts.est_pdf, opts.qqplot, opts.est_cdf, opts.ppplot, opts.chi_square])
        if (opts.method_mle or any_fit) and opts.size > 0:
            mle = _step_binomial_mle(values, opts.size, opts.ci_interval_interval)
            p_hat = float(mle["prob"])
            _emit_mle_table(
                report,
                mle["rows"],
                opts,
                footnotes=[
                    {"id": "fixed_n", "text": f"Parameter n was fixed at value {opts.size}."},
                    {"id": "delta_method", "text": "Standard errors and confidence intervals were calculated using the delta method."},
                ],
            )

            if opts.chi_square:
                chi_stat, chi_p = _step_binomial_chi_square(values, opts.size, p_hat)
                report.table(
                    "fit_statistics",
                    title="Fit Statistics",
                    columns=[
                        jasp.TableColumn(key="test", label="Test", type="string"),
                        jasp.TableColumn(key="statistic", label="Statistic", type="number"),
                        jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
                    ],
                    rows=[{"test": "Chi-square", "statistic": chi_stat, "pvalue": chi_p}],
                )

            if opts.est_pmf or opts.est_pdf:
                ks = np.arange(int(np.min(values)), int(np.max(values)) + 1, dtype=np.int64)
                emp_p = np.array([np.sum(values == k) / float(n) for k in ks], dtype=np.float64)
                theo_p = stats.binom.pmf(ks, n=opts.size, p=p_hat)
                emp_df = pl.DataFrame(
                    {"k": [int(k) for k in ks.tolist()], "prob": emp_p.tolist(), "series": ["Empirical"] * len(ks)}
                )
                theo_df = pl.DataFrame(
                    {"k": [int(k) for k in ks.tolist()], "prob": theo_p.tolist(), "series": ["Theoretical PMF"] * len(ks)}
                )
                pmf_fit_chart = (
                    alt.layer(
                        alt.Chart(emp_df)
                        .mark_bar(opacity=0.72, strokeWidth=0.6)
                        .encode(
                            x=alt.X("k:O", title=var_label),
                            y=alt.Y("prob:Q", title="Probability Mass"),
                            color=alt.Color("series:N", title="Source", legend=alt.Legend(title="Source")),
                            tooltip=[
                                alt.Tooltip("k:O", title=var_label),
                                alt.Tooltip("series:N", title="Source"),
                                alt.Tooltip("prob:Q", format=".4f", title="Probability Mass"),
                            ],
                        ),
                        alt.Chart(theo_df)
                        .mark_point(filled=True, size=90)
                        .encode(
                            x=alt.X("k:O", title=var_label),
                            y=alt.Y("prob:Q", title="Probability Mass"),
                            color=alt.Color("series:N", title="Source", legend=alt.Legend(title="Source")),
                            tooltip=[
                                alt.Tooltip("k:O", title=var_label),
                                alt.Tooltip("series:N", title="Source"),
                                alt.Tooltip("prob:Q", format=".4f", title="Probability Mass"),
                            ],
                        ),
                    )
                    .resolve_scale(color="shared")
                    .resolve_legend(color="shared")
                    .properties(width=500, height=300)
                )
                report.plot(
                    "plots/fit_pmf",
                    title="Histogram vs. Theoretical PMF",
                    spec_or_chart=pmf_fit_chart,
                    width=500,
                    height=300,
                )

            if opts.qqplot:
                qq_chart = _build_fitted_qq_chart(
                    values,
                    row_ids,
                    lambda p: stats.binom.ppf(p, n=opts.size, p=p_hat),
                )
                report.plot("plots/fit_qq", title="Q-Q Plot", spec_or_chart=qq_chart, width=460, height=320)

            if opts.est_cdf:
                ks_cdf = np.arange(0, opts.size + 1, dtype=np.int64)
                theo_cdf = stats.binom.cdf(ks_cdf, n=opts.size, p=p_hat)
                report.plot(
                    "plots/fit_cdf",
                    title="Empirical vs. Theoretical CDF",
                    spec_or_chart=_build_ecdf_chart(values, var_label, fitted_cdf=(ks_cdf.astype(np.float64), theo_cdf)),
                    width=500,
                    height=300,
                )

            if opts.ppplot:
                pp_chart = _build_fitted_pp_chart(
                    values,
                    row_ids,
                    lambda q: stats.binom.cdf(q, n=opts.size, p=p_hat),
                )
                report.plot("plots/fit_pp", title="P-P Plot", spec_or_chart=pp_chart, width=460, height=320)

    return report


__all__ = [
    "LSTBinomDistOptions",
    "LSTNormDistOptions",
    "lst_binom_dist",
    "lst_norm_dist",
]

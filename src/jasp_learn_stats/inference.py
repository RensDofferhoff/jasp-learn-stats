"""P Values and Confidence Intervals (`pValues`, `LSTconfidenceIntervals`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    beta_hpd,
    coerce_int_seed,
    coerce_single_str,
    extract_numeric_column,
    histogram_bin_edges,
    normalize_ci_level,
    normalize_percent_prob,
    promote_radio_names,
    unwrap_qml,
)


# ── Option Models ────────────────────────────────────────────────────────────


class PValuesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    distribution: Literal["normal", "tDistribution"] = "normal"
    t_df: float = Field(default=30.0, gt=0.0, alias="tDf")
    alpha: float = Field(default=0.05, ge=0.0, le=1.0)
    alternative: Literal["twoSided", "greater", "less"] = "twoSided"

    plot_theoretical: bool = Field(default=True, alias="plotTheoretical")
    plot_theoretical_critical_region: bool = Field(
        default=False, alias="plotTheoreticalCriticalRegion"
    )
    plot_theoretical_statistic: bool = Field(
        default=False, alias="plotTheoreticalStatistic"
    )
    test_statistic_specification_type: Literal["testStatistic", "pValue"] = Field(
        default="testStatistic", alias="testStatisticSpecificationType"
    )
    opt_test_statistic: bool | None = Field(default=None, alias="testStatistic")
    opt_p_value: bool | None = Field(default=None, alias="pValue")

    plot_theoretical_test_statistic: float = Field(
        default=1.0, alias="plotTheoreticalTestStatistic"
    )
    plot_theoretical_p_value: float = Field(
        default=0.3, gt=0.0, le=1.0, alias="plotTheoreticalPValue"
    )

    null_studies: int = Field(
        default=1, ge=1, le=1_000_000, alias="nullHypothesisStudiesToSimulate"
    )
    null_simulate: bool = Field(default=False, alias="nullHypothesisSimulate")
    null_reset: bool = Field(default=False, alias="nullHypothesisReset")
    null_plot_stats: bool = Field(
        default=False, alias="nullHypothesisPlotTestStatistics"
    )
    null_plot_stats_overlay: bool = Field(
        default=False, alias="nullHypothesisPlotTestStatisticsOverlayTheoretical"
    )
    null_plot_pvalues: bool = Field(default=False, alias="nullHypothesisPlotPValues")
    null_plot_pvalues_uniform: bool = Field(
        default=False, alias="nullHypothesisPlotPValuesOverlayUniform"
    )
    null_plot_critical: bool = Field(
        default=False, alias="nullHypothesisPlotCriticalRegion"
    )
    null_freq_table: bool = Field(default=False, alias="nullHypothesisFrequencyTable")

    normal_mean: float = Field(default=0.0, alias="normalMean")
    t_ncp: float = Field(default=0.0, alias="tNcp")
    alt_studies: int = Field(
        default=1, ge=1, le=1_000_000, alias="alternativeHypothesisStudiesToSimulate"
    )
    alt_simulate: bool = Field(default=False, alias="alternativeHypothesisSimulate")
    alt_reset: bool = Field(default=False, alias="alternativeHypothesisReset")
    alt_plot_stats: bool = Field(
        default=False, alias="alternativeHypothesisPlotTestStatistics"
    )
    alt_plot_stats_overlay_null: bool = Field(
        default=False, alias="alternativeHypothesisPlotTestStatisticsOverlayNull"
    )
    alt_plot_stats_overlay_alt: bool = Field(
        default=False, alias="alternativeHypothesisPlotTestStatisticsOverlayAlternative"
    )
    alt_plot_pvalues: bool = Field(
        default=False, alias="alternativeHypothesisPlotPValues"
    )
    alt_plot_critical: bool = Field(
        default=False, alias="alternativeHypothesisPlotCriticalRegion"
    )
    alt_freq_table: bool = Field(
        default=False, alias="alternativeHypothesisFrequencyTable"
    )

    intro_text: bool = Field(default=False, alias="introText")
    seed: int = 1

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        if "alpha" in out:
            out["alpha"] = normalize_percent_prob(out["alpha"])
        promote_radio_names(
            out,
            "testStatisticSpecificationType",
            ("testStatistic", "pValue"),
            default="testStatistic",
        )
        return out

    @field_validator("seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)


class LSTConfidenceIntervalsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    mu: float = 0.0
    sigma: float = Field(default=1.0, ge=0.0)
    n: int = Field(default=10, ge=2, le=100_000)
    confidence_interval_interval: float = Field(
        default=0.95, gt=0.0, lt=1.0, alias="confidenceIntervalInterval"
    )
    n_reps: int = Field(default=100, ge=1, le=20_000, alias="nReps")
    data_plot_show_n: int = Field(default=3, ge=1, alias="dataPlotShowN")

    tree_plot: bool = Field(default=True, alias="treePlot")
    table_tree_plot: bool = Field(default=False, alias="tableTreePlot")
    fix_axis_tree_plot: bool = Field(default=False, alias="fixAxisTreePlot")
    fix_axis_lower: float = Field(default=-2.0, alias="fixAxisLower")
    fix_axis_upper: float = Field(default=2.0, alias="fixAxisUpper")

    data_plot: bool = Field(default=False, alias="dataPlot")
    ci_sample_show_type: Literal["first", "last", "range", "all"] = Field(
        default="first", alias="ciSampleShowType"
    )
    ci_first_or_last_samples: int = Field(
        default=7, ge=1, alias="ciFirstOrLastSamples"
    )
    ci_from_sample: int = Field(default=1, ge=1, alias="ciFromSample")
    ci_to_sample: int = Field(default=7, ge=1, alias="ciToSample")

    convergence_plot: bool = Field(default=False, alias="convergencePlot")
    convergence_zoom_in: bool = Field(default=False, alias="convergenceZoomIn")
    convergence_zoom_margin: float = Field(
        default=0.2, gt=0.0, le=0.5, alias="convergenceZoomMargin"
    )

    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    variable: str = ""

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        for k in ("confidenceIntervalInterval", "confidence_interval_interval"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out

    @field_validator("variable", mode="before")
    @classmethod
    def _v_var(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator("seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)


# ── P Values Helpers & Cached Steps ──────────────────────────────────────────


def _pv_dist(distribution: str, t_df: float, loc_or_ncp: float = 0.0) -> Any:
    if distribution == "normal":
        return stats.norm(loc=loc_or_ncp, scale=1.0)
    if loc_or_ncp == 0.0:
        return stats.t(df=t_df)
    return stats.nct(df=t_df, nc=loc_or_ncp)


def _pv_p_from_stat(null_dist: Any, alternative: str, stat_arr: np.ndarray | float) -> np.ndarray:
    x = np.asarray(stat_arr, dtype=np.float64)
    if alternative == "twoSided":
        return 2.0 * null_dist.cdf(-np.abs(x))
    if alternative == "greater":
        return null_dist.sf(x)
    return null_dist.cdf(x)


def _pv_stat_from_p(null_dist: Any, alternative: str, p_val: float) -> float:
    if alternative == "twoSided":
        return float(null_dist.isf(p_val / 2.0))
    if alternative == "greater":
        return float(null_dist.isf(p_val))
    return float(null_dist.ppf(p_val))


@jasp.step(cache="always")
def _step_pv_simulate_draws(
    distribution: str,
    t_df: float | None,
    loc_or_ncp: float,
    n_studies: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sim_d = _pv_dist(distribution, t_df if t_df is not None else 10.0, loc_or_ncp)
    return np.asarray(sim_d.rvs(size=n_studies, random_state=rng), dtype=np.float64)


def _summarize_pv_draws(
    draws: np.ndarray,
    distribution: str,
    t_df: float,
    alpha: float,
    alternative: str,
) -> dict[str, Any]:
    null_d = _pv_dist(distribution, t_df, 0.0)
    n_studies = len(draws)
    pvals = np.clip(_pv_p_from_stat(null_d, alternative, draws), 0.0, 1.0)
    sig_mask = pvals <= alpha
    n_sig = int(np.sum(sig_mask))
    n_ns = int(n_studies - n_sig)
    return {
        "stats": draws,
        "pvals": pvals,
        "n_sig": n_sig,
        "n_ns": n_ns,
        "pct_sig": 100.0 * n_sig / float(n_studies),
        "pct_ns": 100.0 * n_ns / float(n_studies),
    }


def _build_pv_theoretical_chart(opts: PValuesOptions) -> alt.LayerChart:
    null_d = _pv_dist(opts.distribution, opts.t_df, 0.0)
    lo_x, hi_x = -5.0, 5.0
    xs = np.linspace(lo_x, hi_x, 260)
    ys = null_d.pdf(xs)
    max_y = max(float(np.max(ys)), 1e-6)
    stat_sym = "z" if opts.distribution == "normal" else "t"
    x_title = f"Test statistic ({stat_sym})"
    y_title = "Density"

    layers: list[alt.Chart] = []

    def _add_tail_regions(p_cutoff: float, region_label: str) -> None:
        if p_cutoff >= 1.0:
            sx = np.linspace(lo_x, hi_x, 120)
            layers.append(
                alt.Chart(
                    pl.DataFrame(
                        {"x": sx.tolist(), "y": null_d.pdf(sx).tolist(), "region": [region_label] * len(sx)}
                    )
                )
                .mark_area(opacity=0.35)
                .encode(
                    x=alt.X("x:Q", title=x_title),
                    y=alt.Y("y:Q", title=y_title),
                    color=alt.Color("region:N", title="Region", legend=alt.Legend(title="Region")),
                )
            )
            return
        if p_cutoff <= 0.0:
            return
        if opts.alternative == "twoSided":
            crit = float(null_d.isf(p_cutoff / 2.0))
            intervals = [(lo_x, min(-crit, hi_x)), (max(crit, lo_x), hi_x)]
        elif opts.alternative == "greater":
            crit = float(null_d.isf(p_cutoff))
            intervals = [(max(crit, lo_x), hi_x)]
        else:
            crit = float(null_d.ppf(p_cutoff))
            intervals = [(lo_x, min(crit, hi_x))]
        for a, b in intervals:
            if b > a:
                sx = np.linspace(a, b, 90)
                layers.append(
                    alt.Chart(
                        pl.DataFrame(
                            {"x": sx.tolist(), "y": null_d.pdf(sx).tolist(), "region": [region_label] * len(sx)}
                        )
                    )
                    .mark_area(opacity=0.35)
                    .encode(
                        x=alt.X("x:Q", title=x_title),
                        y=alt.Y("y:Q", title=y_title),
                        color=alt.Color("region:N", title="Region", legend=alt.Legend(title="Region")),
                    )
                )

    has_color = False
    if opts.plot_theoretical_critical_region:
        _add_tail_regions(opts.alpha, f"Critical region (α = {opts.alpha:g})")
        has_color = True

    if opts.plot_theoretical_statistic:
        if opts.test_statistic_specification_type == "testStatistic":
            stat_v = opts.plot_theoretical_test_statistic
            p_v = float(_pv_p_from_stat(null_d, opts.alternative, stat_v))
        else:
            p_v = opts.plot_theoretical_p_value
            stat_v = _pv_stat_from_p(null_d, opts.alternative, p_v)
        _add_tail_regions(p_v, f"p-value ({stat_sym} = {stat_v:.2f}, p = {p_v:.3f})")
        has_color = True

    curve = (
        alt.Chart(pl.DataFrame({"x": xs.tolist(), "y": ys.tolist()}))
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[lo_x, hi_x])),
            y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[0.0, max_y * 1.12])),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title=x_title),
                alt.Tooltip("y:Q", format=".4f", title=y_title),
            ],
        )
    )
    layers.append(curve)
    chart = alt.layer(*layers).properties(width=520, height=300)
    if has_color:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def _build_pv_stats_sim_chart(
    draws: np.ndarray,
    *,
    distribution: str,
    t_df: float,
    alt_loc: float,
    overlay_null: bool,
    overlay_alt: bool,
) -> alt.LayerChart:
    stat_sym = "z" if distribution == "normal" else "t"
    x_title = f"Test statistic ({stat_sym})"
    y_title = "Density"
    lo_x = float(min(-5.0, alt_loc - 5.0, np.min(draws)))
    hi_x = float(max(5.0, alt_loc + 5.0, np.max(draws)))

    edges, _ = histogram_bin_edges(draws, bin_width_type="sturges")
    counts, _ = np.histogram(draws, bins=edges)
    widths = np.maximum(np.diff(edges), 1e-12)
    dens = counts / (len(draws) * widths)
    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "y": dens.tolist(),
            "count": counts.astype(int).tolist(),
        }
    )
    layers: list[alt.Chart] = [
        alt.Chart(hist_df)
        .mark_bar(opacity=0.65, strokeWidth=0.6)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title, scale=alt.Scale(domain=[lo_x, hi_x])),
            x2="bin_end:Q",
            y=alt.Y("y:Q", title=y_title),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".2f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".2f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("y:Q", format=".4f", title="Density"),
            ],
        )
    ]
    rug_df = pl.DataFrame({"x": draws[:2000].tolist(), "y": [0.0] * min(len(draws), 2000)})
    layers.append(
        alt.Chart(rug_df)
        .mark_tick(thickness=1.2, size=8, opacity=0.6)
        .encode(x=alt.X("x:Q", title=x_title), y=alt.Y("y:Q", title=y_title))
    )

    curve_rows: list[dict[str, Any]] = []
    if overlay_null:
        gx = np.linspace(lo_x, hi_x, 200)
        gy = _pv_dist(distribution, t_df, 0.0).pdf(gx)
        for xv, yv in zip(gx.tolist(), gy.tolist()):
            curve_rows.append({"x": xv, "y": yv, "dist": "Null Distribution"})
    if overlay_alt:
        gx = np.linspace(lo_x, hi_x, 200)
        gy = _pv_dist(distribution, t_df, alt_loc).pdf(gx)
        for xv, yv in zip(gx.tolist(), gy.tolist()):
            curve_rows.append({"x": xv, "y": yv, "dist": "Alternative Distribution"})
    if curve_rows:
        cdf = pl.DataFrame(curve_rows)
        layers.append(
            alt.Chart(cdf)
            .mark_line(strokeWidth=2.0)
            .encode(
                x=alt.X("x:Q", title=x_title),
                y=alt.Y("y:Q", title=y_title),
                color=alt.Color("dist:N", title="Distribution", legend=alt.Legend(title="Distribution")),
            )
        )

    chart = alt.layer(*layers).properties(width=500, height=300)
    if curve_rows:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def _build_pv_pvalues_sim_chart(
    pvals: np.ndarray,
    *,
    alpha: float,
    overlay_uniform: bool,
    plot_critical: bool,
) -> alt.LayerChart:
    edges = np.linspace(0.0, 1.0, 21)
    counts, _ = np.histogram(pvals, bins=edges)
    widths = np.diff(edges)
    dens = counts / (len(pvals) * widths)
    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "y": dens.tolist(),
            "count": counts.astype(int).tolist(),
        }
    )
    x_title = "p-value"
    y_title = "Density"
    layers: list[alt.Chart] = [
        alt.Chart(hist_df)
        .mark_bar(opacity=0.72, strokeWidth=0.6)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_title, scale=alt.Scale(domain=[0.0, 1.0])),
            x2="bin_end:Q",
            y=alt.Y("y:Q", title=y_title),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".2f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".2f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("y:Q", format=".3f", title="Density"),
            ],
        )
    ]
    rug_df = pl.DataFrame(
        {
            "x": pvals[:2000].tolist(),
            "y": [0.0] * min(len(pvals), 2000),
            "sig": ["Significant (p ≤ α)" if p <= alpha else "Not significant" for p in pvals[:2000].tolist()],
        }
    )
    layers.append(
        alt.Chart(rug_df)
        .mark_tick(thickness=1.2, size=8, opacity=0.7)
        .encode(
            x=alt.X("x:Q", title=x_title),
            y=alt.Y("y:Q", title=y_title),
            color=alt.Color("sig:N", title="Significance", legend=alt.Legend(title="Significance")),
        )
    )
    if overlay_uniform:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [0.0, 1.0], "y": [1.0, 1.0]}))
            .mark_line(strokeDash=[5, 3], strokeWidth=1.8)
            .encode(x=alt.X("x:Q", title=x_title), y=alt.Y("y:Q", title=y_title))
        )
    if plot_critical:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [alpha]}))
            .mark_rule(strokeWidth=2.0)
            .encode(x=alt.X("x:Q", title=x_title))
        )
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=500, height=300)
    )


# ── Analysis 7: pValues ──────────────────────────────────────────────────────


@jasp.analysis("pValues")
def p_values(data: jasp.Dataset, opts: PValuesOptions) -> jasp.Report:
    report = jasp.Report()

    if opts.intro_text:
        report.text(
            "intro_text",
            (
                "### Understanding P Values\n\n"
                "Explore how test statistics map onto p-values under the null hypothesis (Normal or Student's t), "
                "and simulate repeated studies under H₀ (where p-values follow a Uniform(0, 1) distribution) "
                "and under Hₐ (where statistical power increases with effect size / non-centrality)."
            ),
            title="Introduction to P Values",
        )

    null_d = _pv_dist(opts.distribution, opts.t_df, 0.0)
    stat_sym = "z" if opts.distribution == "normal" else "t"
    if opts.test_statistic_specification_type == "testStatistic":
        obs_stat = opts.plot_theoretical_test_statistic
        obs_p = float(_pv_p_from_stat(null_d, opts.alternative, obs_stat))
    else:
        obs_p = opts.plot_theoretical_p_value
        obs_stat = _pv_stat_from_p(null_d, opts.alternative, obs_p)

    if opts.alternative == "twoSided":
        if opts.alpha <= 0.0:
            crit_txt = "±∞"
        elif opts.alpha >= 1.0:
            crit_txt = "0.000"
        else:
            crit_txt = f"±{float(null_d.isf(opts.alpha / 2.0)):.3f}"
    elif opts.alternative == "greater":
        if opts.alpha <= 0.0:
            crit_txt = "+∞"
        elif opts.alpha >= 1.0:
            crit_txt = "-∞"
        else:
            crit_txt = f"{float(null_d.isf(opts.alpha)):.3f}"
    else:
        if opts.alpha <= 0.0:
            crit_txt = "-∞"
        elif opts.alpha >= 1.0:
            crit_txt = "+∞"
        else:
            crit_txt = f"{float(null_d.ppf(opts.alpha)):.3f}"

    report.table(
        "theoretical_summary",
        title="Theoretical Test Statistic Summary",
        columns=[
            jasp.TableColumn(key="distribution", label="Distribution", type="string"),
            jasp.TableColumn(key="alternative", label="Alternative", type="string"),
            jasp.TableColumn(key="alpha", label="α", type="number"),
            jasp.TableColumn(key="critical", label="Critical Value(s)", type="string"),
            jasp.TableColumn(key="stat", label=f"Test Statistic ({stat_sym})", type="number"),
            jasp.TableColumn(key="pvalue", label="p", type="pvalue"),
        ],
        rows=[
            {
                "distribution": "Normal(0, 1)" if opts.distribution == "normal" else f"t(df = {opts.t_df:g})",
                "alternative": opts.alternative,
                "alpha": opts.alpha,
                "critical": crit_txt,
                "stat": obs_stat,
                "pvalue": obs_p,
            }
        ],
    )

    if opts.plot_theoretical:
        report.plot(
            "plots/theoretical_distribution",
            title="Theoretical Distribution Under H₀",
            spec_or_chart=_build_pv_theoretical_chart(opts),
            width=520,
            height=300,
        )

    # Simulation under H0
    need_null_sim = any(
        [opts.null_plot_stats, opts.null_plot_pvalues, opts.null_freq_table]
    )
    if need_null_sim:
        null_seed = opts.seed + (10_000 if opts.null_simulate else 0) + (20_000 if opts.null_reset else 0)
        eff_df = None if opts.distribution == "normal" else opts.t_df
        draws_h0 = _step_pv_simulate_draws(
            opts.distribution,
            eff_df,
            0.0,
            opts.null_studies,
            null_seed,
        )
        sim_h0 = _summarize_pv_draws(
            draws_h0, opts.distribution, opts.t_df, opts.alpha, opts.alternative
        )
        if opts.null_freq_table:
            report.table(
                "null_frequency_table",
                title="Frequency Table Under H₀",
                columns=[
                    jasp.TableColumn(key="label", label="Outcome", type="string"),
                    jasp.TableColumn(key="count", label="Count", type="int"),
                    jasp.TableColumn(key="percent", label="Percent", type="number"),
                ],
                rows=[
                    {"label": "Significant", "count": sim_h0["n_sig"], "percent": sim_h0["pct_sig"]},
                    {"label": "Not significant", "count": sim_h0["n_ns"], "percent": sim_h0["pct_ns"]},
                    {"label": "Total", "count": opts.null_studies, "percent": 100.0},
                ],
            )
        if opts.null_plot_stats:
            report.plot(
                "plots/null_test_statistics",
                title="Observed Test Statistics Under H₀",
                spec_or_chart=_build_pv_stats_sim_chart(
                    sim_h0["stats"],
                    distribution=opts.distribution,
                    t_df=opts.t_df,
                    alt_loc=0.0,
                    overlay_null=opts.null_plot_stats_overlay,
                    overlay_alt=False,
                ),
                width=500,
                height=300,
            )
        if opts.null_plot_pvalues:
            report.plot(
                "plots/null_pvalues",
                title="Observed P Values Under H₀",
                spec_or_chart=_build_pv_pvalues_sim_chart(
                    sim_h0["pvals"],
                    alpha=opts.alpha,
                    overlay_uniform=opts.null_plot_pvalues_uniform,
                    plot_critical=opts.null_plot_critical,
                ),
                width=500,
                height=300,
            )

    # Simulation under Ha
    need_alt_sim = any([opts.alt_plot_stats, opts.alt_plot_pvalues, opts.alt_freq_table])
    if need_alt_sim:
        alt_loc = opts.normal_mean if opts.distribution == "normal" else opts.t_ncp
        alt_seed = opts.seed + 50_000 + (10_000 if opts.alt_simulate else 0) + (20_000 if opts.alt_reset else 0)
        eff_df = None if opts.distribution == "normal" else opts.t_df
        draws_ha = _step_pv_simulate_draws(
            opts.distribution,
            eff_df,
            alt_loc,
            opts.alt_studies,
            alt_seed,
        )
        sim_ha = _summarize_pv_draws(
            draws_ha, opts.distribution, opts.t_df, opts.alpha, opts.alternative
        )
        if opts.alt_freq_table:
            report.table(
                "alt_frequency_table",
                title="Frequency Table Under Hₐ",
                columns=[
                    jasp.TableColumn(key="label", label="Outcome", type="string"),
                    jasp.TableColumn(key="count", label="Count", type="int"),
                    jasp.TableColumn(key="percent", label="Percent", type="number"),
                ],
                rows=[
                    {"label": "Significant", "count": sim_ha["n_sig"], "percent": sim_ha["pct_sig"]},
                    {"label": "Not significant", "count": sim_ha["n_ns"], "percent": sim_ha["pct_ns"]},
                    {"label": "Total", "count": opts.alt_studies, "percent": 100.0},
                ],
            )
        if opts.alt_plot_stats:
            report.plot(
                "plots/alt_test_statistics",
                title="Observed Test Statistics Under Hₐ",
                spec_or_chart=_build_pv_stats_sim_chart(
                    sim_ha["stats"],
                    distribution=opts.distribution,
                    t_df=opts.t_df,
                    alt_loc=alt_loc,
                    overlay_null=opts.alt_plot_stats_overlay_null,
                    overlay_alt=opts.alt_plot_stats_overlay_alt,
                ),
                width=500,
                height=300,
            )
        if opts.alt_plot_pvalues:
            report.plot(
                "plots/alt_pvalues",
                title="Observed P Values Under Hₐ",
                spec_or_chart=_build_pv_pvalues_sim_chart(
                    sim_ha["pvals"],
                    alpha=opts.alpha,
                    overlay_uniform=False,
                    plot_critical=opts.alt_plot_critical,
                ),
                width=500,
                height=300,
            )

    return report


# ── Confidence Intervals Cached Steps & Plots ────────────────────────────────


def _simulate_ci_draws_impl(
    mu: float,
    sigma: float,
    n: int,
    n_reps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    samples = rng.normal(mu, sigma, size=(n_reps, n))
    means = np.mean(samples, axis=1)
    sds = np.std(samples, axis=1, ddof=1)
    return {
        "samples": samples,
        "means": means,
        "sds": sds,
    }


@jasp.step(cache="always")
def _step_simulate_confidence_intervals(
    mu: float,
    sigma: float,
    n: int,
    n_reps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    return _simulate_ci_draws_impl(mu, sigma, n, n_reps, seed)


def _summarize_ci_draws(
    draws: dict[str, np.ndarray],
    mu: float,
    n: int,
    ci_level: float,
) -> dict[str, Any]:
    means = draws["means"]
    sds = draws["sds"]
    ses = sds / math.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - (1.0 - ci_level) / 2.0, df=n - 1))
    lowers = means - t_crit * ses
    uppers = means + t_crit * ses
    covered = (mu > lowers) & (mu < uppers)
    return {
        "samples": draws["samples"],
        "means": means,
        "sds": sds,
        "lowers": lowers,
        "uppers": uppers,
        "covered": covered,
        "coverage_count": int(np.sum(covered)),
        "coverage_prop": float(np.mean(covered)),
    }


@jasp.step(cache="auto")
def _step_convergence_hpd(covered: np.ndarray) -> dict[str, list[float]]:
    n_reps = len(covered)
    cum_k = np.cumsum(covered.astype(np.int64))
    cum_p = cum_k / np.arange(1, n_reps + 1, dtype=np.float64)

    if n_reps <= 400:
        idx_eval = np.arange(n_reps, dtype=np.int64)
    else:
        idx_eval = np.unique(np.round(np.linspace(0, n_reps - 1, 400)).astype(np.int64))

    reps_out: list[int] = []
    prop_out: list[float] = []
    hpd_lo: list[float] = []
    hpd_hi: list[float] = []
    for idx in idx_eval.tolist():
        i = idx + 1
        k = int(cum_k[idx])
        lo, hi = beta_hpd(float(k + 1), float(i - k + 1), cred_mass=0.95)
        reps_out.append(i)
        prop_out.append(float(cum_p[idx]))
        hpd_lo.append(lo)
        hpd_hi.append(hi)
    return {"reps": reps_out, "prop": prop_out, "hpd_lo": hpd_lo, "hpd_hi": hpd_hi}


def _build_ci_tree_chart(
    sim: dict[str, Any],
    opts: LSTConfidenceIntervalsOptions,
) -> alt.LayerChart:
    k_show = min(opts.data_plot_show_n, opts.n_reps)
    rows: list[dict[str, Any]] = []
    for i in range(k_show):
        cov = bool(sim["covered"][i])
        rows.append(
            {
                "rep": i + 1,
                "rep_label": str(i + 1),
                "mean": float(sim["means"][i]),
                "lower": float(sim["lowers"][i]),
                "upper": float(sim["uppers"][i]),
                "status": "Contains μ" if cov else "Misses μ",
            }
        )
    df = pl.DataFrame(rows)
    x_title = f"Observed mean and {opts.confidence_interval_interval * 100:g}% CI"
    y_title = "Repetition"

    x_scale = (
        alt.Scale(domain=[opts.fix_axis_lower, opts.fix_axis_upper])
        if opts.fix_axis_tree_plot
        else alt.Scale(zero=False)
    )
    sort_order = [str(i + 1) for i in range(k_show)]

    err = (
        alt.Chart(df)
        .mark_rule(strokeWidth=2.0)
        .encode(
            x=alt.X("lower:Q", title=x_title, scale=x_scale),
            x2="upper:Q",
            y=alt.Y("rep_label:O", title=y_title, sort=sort_order),
            color=alt.Color("status:N", title="Coverage", legend=alt.Legend(title="Coverage")),
            tooltip=[
                alt.Tooltip("rep:Q", title="Repetition"),
                alt.Tooltip("mean:Q", format=".3f", title="Mean"),
                alt.Tooltip("lower:Q", format=".3f", title="Lower"),
                alt.Tooltip("upper:Q", format=".3f", title="Upper"),
                alt.Tooltip("status:N", title="Coverage"),
            ],
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, shape="diamond", size=75)
        .encode(
            x=alt.X("mean:Q", title=x_title, scale=x_scale),
            y=alt.Y("rep_label:O", title=y_title, sort=sort_order),
            color=alt.Color("status:N", title="Coverage", legend=alt.Legend(title="Coverage")),
        )
    )
    mu_rule = (
        alt.Chart(pl.DataFrame({"x": [opts.mu]}))
        .mark_rule(strokeDash=[5, 4], strokeWidth=1.6)
        .encode(x=alt.X("x:Q", title=x_title, scale=x_scale))
    )
    height = max(240, min(600, 140 + k_show * 18))
    return (
        alt.layer(mu_rule, err, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=500, height=height)
    )


def _build_ci_convergence_chart(
    hpd_data: dict[str, list[float]],
    opts: LSTConfidenceIntervalsOptions,
) -> alt.LayerChart:
    target = opts.confidence_interval_interval
    if opts.convergence_zoom_in:
        y_dom = [
            max(0.0, target - opts.convergence_zoom_margin),
            min(1.0, target + opts.convergence_zoom_margin),
        ]
    else:
        y_dom = [0.0, 1.0]

    df = pl.DataFrame(
        {
            "rep": hpd_data["reps"],
            "prop": hpd_data["prop"],
            "hpd_lo": hpd_data["hpd_lo"],
            "hpd_hi": hpd_data["hpd_hi"],
        }
    )
    x_title = "Number of Replications"
    y_title = "p(Coverage)"

    band = (
        alt.Chart(df)
        .mark_area(opacity=0.25)
        .encode(
            x=alt.X("rep:Q", title=x_title),
            y=alt.Y("hpd_lo:Q", title=y_title, scale=alt.Scale(domain=y_dom)),
            y2="hpd_hi:Q",
        )
    )
    target_rule = (
        alt.Chart(pl.DataFrame({"y": [target]}))
        .mark_rule(strokeDash=[5, 3], strokeWidth=1.6)
        .encode(y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=y_dom)))
    )
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("rep:Q", title=x_title),
            y=alt.Y("prop:Q", title=y_title, scale=alt.Scale(domain=y_dom)),
            tooltip=[
                alt.Tooltip("rep:Q", title="Replication"),
                alt.Tooltip("prop:Q", format=".3f", title="Cumulative Coverage"),
                alt.Tooltip("hpd_lo:Q", format=".3f", title="95% HPD Lower"),
                alt.Tooltip("hpd_hi:Q", format=".3f", title="95% HPD Upper"),
            ],
        )
    )
    return alt.layer(band, target_rule, line).properties(width=500, height=300)


# ── Analysis 8: LSTconfidenceIntervals ───────────────────────────────────────


@jasp.analysis("LSTconfidenceIntervals")
def lst_confidence_intervals(
    data: jasp.Dataset, opts: LSTConfidenceIntervalsOptions
) -> jasp.Report:
    report = jasp.Report()

    if opts.sigma <= 0.0 or not math.isfinite(opts.sigma):
        report.callout(
            "invalid_sigma",
            "Standard deviation σ must be strictly positive.",
            level="warning",
            title="Invalid Parameter",
        )
        return report

    # Optional variable-input mode if a dataset variable is explicitly specified
    if opts.variable:
        if opts.variable not in data.columns:
            report.callout(
                "missing_variable",
                f"Selected variable '{opts.variable}' was not found in the dataset.",
                level="warning",
                title="Missing Variable",
            )
            return report
        vals, rids, var_label = extract_numeric_column(data, opts.variable)
        if len(vals) >= 2:
            n_obs = len(vals)
            m_obs = float(np.mean(vals))
            sd_obs = float(np.std(vals, ddof=1))
            se_obs = sd_obs / math.sqrt(n_obs)
            t_crit = float(
                stats.t.ppf(1.0 - (1.0 - opts.confidence_interval_interval) / 2.0, df=n_obs - 1)
            )
            ci_lo = m_obs - t_crit * se_obs
            ci_hi = m_obs + t_crit * se_obs
            pct = f"{opts.confidence_interval_interval * 100:g}% CI"
            report.table(
                "empirical_ci_table",
                title=f"Empirical Confidence Interval — {var_label}",
                columns=[
                    jasp.TableColumn(key="variable", label="Variable", type="string"),
                    jasp.TableColumn(key="n", label="n", type="int"),
                    jasp.TableColumn(key="mean", label="Mean", type="number"),
                    jasp.TableColumn(key="sd", label="Std. Dev.", type="number"),
                    jasp.TableColumn(key="se", label="SE", type="number"),
                    jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=pct),
                    jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=pct),
                ],
                rows=[
                    {
                        "variable": var_label,
                        "n": n_obs,
                        "mean": m_obs,
                        "sd": sd_obs,
                        "se": se_obs,
                        "lower": ci_lo,
                        "upper": ci_hi,
                    }
                ],
            )
            rc = jg.raincloud(
                groups=[var_label] * n_obs,
                values=vals,
                row_ids=rids.tolist(),
                value_label=var_label,
                group_label="Variable",
                horizontal=False,
                selectable=True,
                width=480,
                height=280,
            )
            report.plot("plots/empirical_raincloud", title=f"Data Distribution — {var_label}", spec_or_chart=rc, width=480, height=280)

    eff_seed = opts.seed if opts.set_seed else 1
    ci_fn = _step_simulate_confidence_intervals if opts.set_seed else _simulate_ci_draws_impl
    ci_draws = ci_fn(
        opts.mu,
        opts.sigma,
        opts.n,
        opts.n_reps,
        eff_seed,
    )
    sim = _summarize_ci_draws(
        ci_draws, opts.mu, opts.n, opts.confidence_interval_interval
    )

    report.table(
        "results_table",
        title="Confidence Intervals Summary",
        columns=[
            jasp.TableColumn(key="Repetitions", label="Repetitions", type="int"),
            jasp.TableColumn(key="mu", label="μ", type="number"),
            jasp.TableColumn(key="sigma", label="σ", type="number"),
            jasp.TableColumn(key="n", label="n", type="int"),
            jasp.TableColumn(key="coverage", label="Coverage", type="int"),
            jasp.TableColumn(key="coveragePercentage", label="Coverage %", type="percent"),
        ],
        rows=[
            {
                "Repetitions": opts.n_reps,
                "mu": opts.mu,
                "sigma": opts.sigma,
                "n": opts.n,
                "coverage": sim["coverage_count"],
                "coveragePercentage": sim["coverage_prop"],
            }
        ],
    )

    if opts.tree_plot:
        if opts.fix_axis_tree_plot and opts.fix_axis_lower >= opts.fix_axis_upper:
            report.callout(
                "invalid_axis_bounds",
                "Make sure to specify a lower bound that is lower than the upper bound for the x-axis.",
                level="warning",
                title="Invalid Axis Bounds",
            )
        else:
            report.plot(
                "plots/tree_plot",
                title="Confidence Interval Tree Plot",
                spec_or_chart=_build_ci_tree_chart(sim, opts),
                width=500,
                height=340,
            )

    if opts.table_tree_plot:
        k_show = min(opts.data_plot_show_n, opts.n_reps)
        pct = f"{opts.confidence_interval_interval * 100:g}% CI for Mean"
        t_rows = [
            {
                "Repetition": i + 1,
                "mean": float(sim["means"][i]),
                "n": opts.n,
                "sd": float(sim["sds"][i]),
                "lower": float(sim["lowers"][i]),
                "upper": float(sim["uppers"][i]),
                "successfulCI": "Yes" if bool(sim["covered"][i]) else "No",
            }
            for i in range(k_show)
        ]
        report.table(
            "ci_tree_table",
            title="Confidence Interval Table",
            columns=[
                jasp.TableColumn(key="Repetition", label="Repetition", type="int"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="n", label="n", type="int"),
                jasp.TableColumn(key="sd", label="Std. Dev.", type="number"),
                jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=pct),
                jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=pct),
                jasp.TableColumn(key="successfulCI", label="CI contains μ?", type="string"),
            ],
            rows=t_rows,
        )

    if opts.data_plot:
        if opts.ci_sample_show_type == "first":
            lo_s, hi_s = 1, min(opts.n_reps, opts.ci_first_or_last_samples)
        elif opts.ci_sample_show_type == "last":
            k = min(opts.n_reps, opts.ci_first_or_last_samples)
            lo_s, hi_s = max(1, opts.n_reps - k + 1), opts.n_reps
        elif opts.ci_sample_show_type == "range":
            lo_s = max(1, min(opts.n_reps, opts.ci_from_sample))
            hi_s = max(lo_s, min(opts.n_reps, opts.ci_to_sample))
        else:
            lo_s, hi_s = 1, opts.n_reps

        max_panels = 6
        show_indices = list(range(lo_s - 1, hi_s))[:max_panels]
        rc_groups: list[str] = []
        rc_vals: list[float] = []
        for idx in show_indices:
            arr = sim["samples"][idx]
            rc_groups.extend([f"Rep {idx + 1}"] * len(arr))
            rc_vals.extend(arr.tolist())
        rc_chart = jg.raincloud(
            groups=rc_groups,
            values=rc_vals,
            value_label="Value",
            group_label="Repetition",
            horizontal=False,
            selectable=False,
            width=520,
            height=300,
        )
        cap = (
            f"Displaying first {max_panels} of {hi_s - lo_s + 1} selected repetitions."
            if (hi_s - lo_s + 1) > max_panels
            else None
        )
        report.plot(
            "plots/data_distribution",
            title="Data Distribution Plots",
            spec_or_chart=rc_chart,
            caption=cap,
            width=520,
            height=300,
        )

    if opts.convergence_plot:
        hpd_data = _step_convergence_hpd(sim["covered"])
        report.plot(
            "plots/convergence",
            title="Convergence Plot",
            spec_or_chart=_build_ci_convergence_chart(hpd_data, opts),
            width=500,
            height=300,
        )

    return report


__all__ = [
    "LSTConfidenceIntervalsOptions",
    "PValuesOptions",
    "lst_confidence_intervals",
    "p_values",
]

"""Learn Stats Descriptive Statistics (`LSTdescriptives`)."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

import altair as alt
import numpy as np
import polars as pl
from pydantic import Field, field_validator, model_validator
from scipy import stats

import jasp
from jasp_stats import safe_mean, safe_std, safe_var

from ._common import (
    _discrete_palette_scale,
    _normalize_vlines,
    extract_numeric_column,
    histogram_bin_edges,
    prebinned_histogram_chart,
    promote_radio_names,
    r_quantile,
    stacked_dotplot_coords,
)


class LSTDescriptivesOptions(jasp.OptionsModel):
    lst_desc_data_type: Literal["dataSequence", "dataRandom", "dataVariable"] = "dataSequence"
    lst_desc_sample_n: jasp.QmlInt = Field(default=100, ge=1, le=50_000)
    lst_desc_sample_seed: jasp.QmlInt = 123
    lst_desc_sample_dist_type: Literal["lstSampleDistDiscrete", "lstSampleDistCont"] = "lstSampleDistDiscrete"
    ls_desc_discrete_distributions: Literal["binomialDist", "poissonDist"] = Field(
        default="binomialDist", alias="LSdescDiscreteDistributions"
    )
    ls_desc_continuous_distributions: Literal["skewedNormal", "uniform", "normal"] = Field(
        default="skewedNormal", alias="LSdescContinuousDistributions"
    )
    lst_desc_data_sequence_input: jasp.QmlStr = ""
    selected_variable: jasp.QmlVar = ""

    ls_desc_statistics: Literal[
        "LSdescMean",
        "LSdescMedian",
        "LSdescMode",
        "LSdescMMM",
        "LSdescRange",
        "LSdescQR",
        "LSdescSD",
        "none",
    ] = Field(default="none", alias="LSdescStatistics")
    # Individual RadioButton names present in LSTdescriptives.qml
    opt_ls_desc_mean: bool | None = Field(default=None, alias="LSdescMean")
    opt_ls_desc_median: bool | None = Field(default=None, alias="LSdescMedian")
    opt_ls_desc_mode: bool | None = Field(default=None, alias="LSdescMode")
    opt_ls_desc_mmm: bool | None = Field(default=None, alias="LSdescMMM")
    opt_ls_desc_range: bool | None = Field(default=None, alias="LSdescRange")
    opt_ls_desc_qr: bool | None = Field(default=None, alias="LSdescQR")
    opt_ls_desc_sd: bool | None = Field(default=None, alias="LSdescSD")
    opt_none: bool | None = Field(default=None, alias="none")

    ls_desc_explanation: jasp.QmlBool = Field(default=False, alias="LSdescExplanation")
    ls_desc_hist_bar: jasp.QmlBool = Field(default=False, alias="LSdescHistBar")
    ls_desc_hist_count_or_dens: Literal["LSdescHistCount", "LSdescHistDens"] = Field(
        default="LSdescHistCount", alias="LSdescHistCountOrDens"
    )
    opt_ls_desc_hist_count: bool | None = Field(default=None, alias="LSdescHistCount")
    opt_ls_desc_hist_dens: bool | None = Field(default=None, alias="LSdescHistDens")

    ls_desc_hist_bar_rugs: jasp.QmlBool = Field(default=True, alias="LSdescHistBarRugs")
    desc_bin_width_type: Literal["sturges", "scott", "doane", "fd", "manual"] = "sturges"
    desc_number_of_bins: jasp.QmlInt = Field(default=30, ge=3, le=10_000)
    ls_desc_dot_plot: jasp.QmlBool = Field(default=True, alias="LSdescDotPlot")
    ls_desc_dot_plot_rugs: jasp.QmlBool = Field(default=True, alias="LSdescDotPlotRugs")
    desc_color_palette: jasp.QmlStr = "colorblind"

    binomial_p: jasp.QmlFloat = Field(
        default=0.5, ge=0.0, le=1.0, alias="binomialDistributionSuccessProbability"
    )
    binomial_n: jasp.QmlInt = Field(default=10, ge=1, alias="binomialDistributionNumberOfTrials")
    poisson_lambda: jasp.QmlFloat = Field(default=1.0, ge=0.0, alias="poissonDistributionLambda")
    skewed_normal_location: jasp.QmlFloat = Field(
        default=0.0, alias="skewedNormalDistributionLocation"
    )
    skewed_normal_scale: jasp.QmlFloat = Field(
        default=1.0, ge=0.0, alias="skewedNormalDistributionScale"
    )
    skewed_normal_shape: jasp.QmlFloat = Field(
        default=100.0, alias="skewedNormalDistributionShape"
    )
    uniform_lower: jasp.QmlFloat = Field(default=0.0, alias="uniformDistributionLowerBound")
    uniform_upper: jasp.QmlFloat = Field(default=5.0, alias="uniformDistributionUpperBound")
    normal_mean: jasp.QmlFloat = Field(default=0.0, alias="normalDistributionMean")
    normal_sd: jasp.QmlFloat = Field(default=10.0, ge=0.0, alias="normalDistributionStdDev")

    @model_validator(mode="before")
    @classmethod
    def _promote_radios(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        promote_radio_names(
            out,
            "LSdescStatistics",
            ("LSdescMean", "LSdescMedian", "LSdescMode", "LSdescMMM", "LSdescRange", "LSdescQR", "LSdescSD", "none"),
            default="none",
        )
        promote_radio_names(
            out,
            "LSdescHistCountOrDens",
            ("LSdescHistCount", "LSdescHistDens"),
            default="LSdescHistCount",
        )
        return out

    @field_validator("lst_desc_sample_seed", mode="after")
    @classmethod
    def _v_seed(cls, v: int) -> int:
        return abs(v)

    @field_validator("lst_desc_sample_n", "binomial_n", mode="before")
    @classmethod
    def _v_pos_int(cls, v: Any) -> int:
        parsed = jasp.qml.coerce_optional_int(v)
        return 10 if parsed is None else max(1, parsed)

    @field_validator("desc_number_of_bins", mode="before")
    @classmethod
    def _v_bins(cls, v: Any) -> int:
        parsed = jasp.qml.coerce_optional_int(v)
        return 30 if parsed is None else max(3, min(10_000, parsed))


@jasp.step(cache="always")
def _step_sample_desc_random(
    dist_type: str,
    disc_dist: str | None,
    cont_dist: str | None,
    n: int,
    seed: int,
    binom_n: int | None,
    binom_p: float | None,
    pois_lam: float | None,
    sn_loc: float | None,
    sn_scale: float | None,
    sn_shape: float | None,
    unif_lo: float | None,
    unif_hi: float | None,
    norm_mean: float | None,
    norm_sd: float | None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if dist_type == "lstSampleDistDiscrete":
        if disc_dist == "binomialDist":
            assert binom_n is not None and binom_p is not None
            return rng.binomial(binom_n, binom_p, size=n).astype(np.float64)
        assert pois_lam is not None
        return rng.poisson(pois_lam, size=n).astype(np.float64)
    if cont_dist == "skewedNormal":
        assert sn_loc is not None and sn_scale is not None and sn_shape is not None
        if sn_scale <= 0.0:
            return np.full(n, sn_loc, dtype=np.float64)
        return stats.skewnorm.rvs(
            a=sn_shape, loc=sn_loc, scale=sn_scale, size=n, random_state=rng
        ).astype(np.float64)
    if cont_dist == "uniform":
        assert unif_lo is not None and unif_hi is not None
        lo, hi = min(unif_lo, unif_hi), max(unif_lo, unif_hi)
        if lo == hi:
            hi = lo + 1.0
        return rng.uniform(lo, hi, size=n).astype(np.float64)
    assert norm_mean is not None and norm_sd is not None
    return rng.normal(norm_mean, norm_sd, size=n).astype(np.float64)


@jasp.step(cache="auto")
def _step_compute_desc_stats(values: np.ndarray) -> dict[str, Any]:
    n = int(len(values))
    mean = safe_mean(values)
    q0, q1, med, q3, q4 = r_quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0], qtype=2).tolist()
    sd = safe_std(values, ddof=1) if n > 1 else math.nan
    var = safe_var(values, ddof=1) if n > 1 else math.nan
    uniq, counts = np.unique(values, return_counts=True)
    max_c = int(np.max(counts))
    if max_c <= 1 and len(uniq) == n:
        modes: list[float] = []
        mode_count = 0
    else:
        modes = [float(v) for v in uniq[counts == max_c].tolist()]
        mode_count = max_c

    discrete = bool(np.all((values % 1.0) == 0.0))
    return {
        "n": n,
        "mean": mean,
        "median": float(med),
        "modes": modes,
        "mode_count": mode_count,
        "sd": sd,
        "var": var,
        "min": float(q0),
        "q1": float(q1),
        "q3": float(q3),
        "max": float(q4),
        "range": float(q4 - q0),
        "iqr": float(q3 - q1),
        "discrete": discrete,
    }


def _stat_overlay_vlines(summary: dict[str, Any], stat_opt: str) -> list[dict[str, Any]]:
    if stat_opt == "LSdescMean":
        lbl = f"Mean = {summary['mean']:.2f}"
        return [{"x": summary["mean"], "series": lbl, "label": lbl, "tag": ""}]
    if stat_opt == "LSdescMedian":
        lbl = f"Median = {summary['median']:.2f}"
        return [{"x": summary["median"], "series": lbl, "label": lbl, "tag": ""}]
    if stat_opt == "LSdescMode":
        return [
            {"x": m, "series": f"Mode = {m:.2f}", "label": f"Mode = {m:.2f}", "tag": ""}
            for m in summary["modes"][:4]
        ]
    if stat_opt == "LSdescMMM":
        out = [
            {"x": summary["mean"], "series": f"Mean = {summary['mean']:.2f}", "label": f"Mean = {summary['mean']:.2f}", "tag": ""},
            {"x": summary["median"], "series": f"Median = {summary['median']:.2f}", "label": f"Median = {summary['median']:.2f}", "tag": ""},
        ]
        for m in summary["modes"][:2]:
            lbl = f"Mode = {m:.2f}"
            out.append({"x": m, "series": lbl, "label": lbl, "tag": ""})
        return out
    if stat_opt == "LSdescRange":
        return [
            {"x": summary["min"], "series": f"Min = {summary['min']:.2f}", "label": f"Min = {summary['min']:.2f}", "tag": ""},
            {"x": summary["max"], "series": f"Max = {summary['max']:.2f}", "label": f"Max = {summary['max']:.2f}", "tag": ""},
        ]
    if stat_opt == "LSdescQR":
        return [
            {"x": summary["q1"], "series": f"Q1 = {summary['q1']:.2f}", "label": f"Q1 = {summary['q1']:.2f}", "tag": ""},
            {"x": summary["median"], "series": f"Median = {summary['median']:.2f}", "label": f"Median = {summary['median']:.2f}", "tag": ""},
            {"x": summary["q3"], "series": f"Q3 = {summary['q3']:.2f}", "label": f"Q3 = {summary['q3']:.2f}", "tag": ""},
        ]
    if stat_opt == "LSdescSD" and math.isfinite(summary["sd"]) and summary["sd"] > 0.0:
        m, s = float(summary["mean"]), float(summary["sd"])
        lo, hi = float(summary["min"]), float(summary["max"])
        k_lo = max(-4, min(-1, math.floor((lo - m) / s)))
        k_hi = min(4, max(1, math.ceil((hi - m) / s)))
        # Emit Mean first, then symmetric ±1 SD, ±2 SD, ... so legend order matches abs(k).
        ks_ordered: list[int] = [0]
        for step in range(1, max(abs(k_lo), abs(k_hi)) + 1):
            if -step >= k_lo:
                ks_ordered.append(-step)
            if step <= k_hi:
                ks_ordered.append(step)
        out_sd: list[dict[str, Any]] = []
        for k in ks_ordered:
            xv = m + k * s
            if k == 0:
                out_sd.append(
                    {
                        "x": xv,
                        "series": f"Mean = {m:.2f}",
                        "label": f"Mean = {m:.2f} (SD = {s:.2f})",
                        "tag": "Mean",
                    }
                )
            else:
                out_sd.append(
                    {
                        "x": xv,
                        "series": f"±{abs(k)} SD",
                        "label": f"{k:+d} SD = {xv:.2f}",
                        "tag": f"{k:+d} SD",
                    }
                )
        return out_sd
    return []


def _build_desc_barplot_chart(
    values: np.ndarray,
    *,
    x_label: str,
    vlines: list[dict[str, Any]],
    color_palette: str | None = None,
) -> alt.LayerChart | alt.Chart:
    uniq, counts = np.unique(values, return_counts=True)
    max_c = int(np.max(counts)) if len(counts) > 0 else 1
    v_rows, series_order, has_tags = _normalize_vlines(vlines)
    y_top = float(max_c) * (1.18 if has_tags else 1.08)
    y_scale = alt.Scale(domain=[0.0, y_top])

    df = pl.DataFrame({"x": uniq.tolist(), "count": counts.astype(int).tolist()})
    bars = (
        alt.Chart(df)
        .mark_bar(opacity=0.80, strokeWidth=0.6, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_label),
            y=alt.Y("count:Q", title="Count", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", title=x_label),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
    )
    if not v_rows:
        return bars.properties(width=520, height=320)
    v_df = pl.DataFrame(v_rows)
    c_scale = _discrete_palette_scale(color_palette, series_order)
    c_kw: dict[str, Any] = {
        "title": "Summary",
        "sort": series_order,
        "legend": alt.Legend(title="Summary"),
    }
    if c_scale is not alt.Undefined:
        c_kw["scale"] = c_scale
    color_enc = alt.Color("series:N", **c_kw)
    layers: list[alt.Chart] = [bars]
    if has_tags:
        v_rule_df = v_df.with_columns(
            pl.lit(0.0).alias("y0"),
            pl.lit(float(max_c) * 1.04).alias("y1"),
        )
        layers.append(
            alt.Chart(v_rule_df)
            .mark_rule(strokeWidth=2.0, strokeDash=[5, 3], clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label),
                y=alt.Y("y0:Q", title="Count", scale=y_scale),
                y2="y1:Q",
                color=color_enc,
                tooltip=[
                    alt.Tooltip("label:N", title="Statistic"),
                    alt.Tooltip("x:Q", format=".3f", title="Value"),
                ],
            )
        )
        tag_df = v_df.filter(pl.col("tag") != "").with_columns(
            pl.lit(float(max_c) * 1.06).alias("y_lbl")
        )
        if tag_df.height > 0:
            layers.append(
                alt.Chart(tag_df)
                .mark_text(align="center", baseline="bottom", fontSize=9.5, fontWeight="bold")
                .encode(
                    x=alt.X("x:Q", title=x_label),
                    y=alt.Y("y_lbl:Q", title="Count", scale=y_scale),
                    text="tag:N",
                    color=color_enc,
                )
            )
    else:
        layers.append(
            alt.Chart(v_df)
            .mark_rule(strokeWidth=2.0, strokeDash=[5, 3], clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("label:N", title="Statistic"),
                    alt.Tooltip("x:Q", format=".3f", title="Value"),
                ],
            )
        )
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=520, height=320)
    )


def _build_desc_dotplot_chart(
    values: np.ndarray,
    *,
    x_label: str,
    row_ids: np.ndarray | None,
    show_rugs: bool,
    vlines: list[dict[str, Any]],
    color_palette: str | None = None,
) -> alt.LayerChart | alt.Chart:
    n_bins = max(8, min(40, int(round(math.sqrt(len(values)) * 2))))
    coords = stacked_dotplot_coords(values, n_bins=n_bins, row_ids=row_ids)
    max_y = int(coords.get_column("y").max()) if coords.height > 0 else 1
    v_rows, series_order, has_tags = _normalize_vlines(vlines)
    y_pad = max(1.5, math.ceil(max_y * (0.22 if has_tags else 0.14)))
    y_top = float(max_y) + float(y_pad)
    y_scale = alt.Scale(domain=[0.0, y_top])

    tt = [
        alt.Tooltip("raw_x:Q", format=".3f", title=x_label),
        alt.Tooltip("y:Q", title="Stack Count"),
    ]
    if row_ids is not None:
        tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
    dots = (
        alt.Chart(coords)
        .mark_circle(size=55, opacity=0.82, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False)),
            y=alt.Y("y:Q", title="Count", scale=y_scale),
            tooltip=tt,
        )
    )
    layers: list[alt.Chart] = [dots]
    if show_rugs:
        rug_vals = values[:2000]
        rug_df = pl.DataFrame({"x": rug_vals.tolist(), "y": [0.0] * len(rug_vals)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(thickness=1.2, size=8, opacity=0.55, clip=True)
            .encode(x=alt.X("x:Q", title=x_label), y=alt.Y("y:Q", title="Count", scale=y_scale))
        )
    if v_rows:
        v_df = pl.DataFrame(v_rows)
        c_scale = _discrete_palette_scale(color_palette, series_order)
        c_kw: dict[str, Any] = {
            "title": "Summary",
            "sort": series_order,
            "legend": alt.Legend(title="Summary"),
        }
        if c_scale is not alt.Undefined:
            c_kw["scale"] = c_scale
        color_enc = alt.Color("series:N", **c_kw)
        if has_tags:
            v_rule_df = v_df.with_columns(
                pl.lit(0.0).alias("y0"),
                pl.lit(float(max_y) + 0.45 * float(y_pad)).alias("y1"),
            )
            layers.append(
                alt.Chart(v_rule_df)
                .mark_rule(strokeWidth=2.0, strokeDash=[5, 3], clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_label),
                    y=alt.Y("y0:Q", title="Count", scale=y_scale),
                    y2="y1:Q",
                    color=color_enc,
                    tooltip=[
                        alt.Tooltip("label:N", title="Statistic"),
                        alt.Tooltip("x:Q", format=".3f", title="Value"),
                    ],
                )
            )
            tag_df = v_df.filter(pl.col("tag") != "").with_columns(
                pl.lit(float(max_y) + 0.55 * float(y_pad)).alias("y_lbl")
            )
            if tag_df.height > 0:
                layers.append(
                    alt.Chart(tag_df)
                    .mark_text(align="center", baseline="bottom", fontSize=9.5, fontWeight="bold")
                    .encode(
                        x=alt.X("x:Q", title=x_label),
                        y=alt.Y("y_lbl:Q", title="Count", scale=y_scale),
                        text="tag:N",
                        color=color_enc,
                    )
                )
        else:
            layers.append(
                alt.Chart(v_df)
                .mark_rule(strokeWidth=2.0, strokeDash=[5, 3], clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_label),
                    color=color_enc,
                    tooltip=[
                        alt.Tooltip("label:N", title="Statistic"),
                        alt.Tooltip("x:Q", format=".3f", title="Value"),
                    ],
                )
            )
    if len(layers) == 1:
        return dots.properties(width=520, height=320)
    chart = alt.layer(*layers).properties(width=520, height=320)
    if v_rows:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


def _parse_sequence(raw: str) -> np.ndarray:
    tokens = [tok for tok in re.split(r"[\s,;]+", raw.strip()) if tok]
    if not tokens:
        return np.empty(0, dtype=np.float64)
    vals: list[float] = []
    for tok in tokens:
        try:
            f = float(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric token in sequence: {tok!r}") from exc
        if math.isfinite(f):
            vals.append(f)
    return np.asarray(vals, dtype=np.float64)


@jasp.analysis("LSTdescriptives")
def lst_descriptives(data: jasp.Dataset, opts: LSTDescriptivesOptions) -> jasp.Report:
    report = jasp.Report()

    row_ids: np.ndarray | None = None
    var_label = "Observations"

    if opts.lst_desc_data_type == "dataRandom":
        is_disc = opts.lst_desc_sample_dist_type == "lstSampleDistDiscrete"
        is_binom = is_disc and opts.ls_desc_discrete_distributions == "binomialDist"
        is_pois = is_disc and not is_binom
        is_skew = (not is_disc) and opts.ls_desc_continuous_distributions == "skewedNormal"
        is_unif = (not is_disc) and opts.ls_desc_continuous_distributions == "uniform"
        is_norm = (not is_disc) and not is_skew and not is_unif
        values = _step_sample_desc_random(
            opts.lst_desc_sample_dist_type,
            (opts.ls_desc_discrete_distributions if is_disc else None),
            (opts.ls_desc_continuous_distributions if not is_disc else None),
            opts.lst_desc_sample_n,
            opts.lst_desc_sample_seed,
            (opts.binomial_n if is_binom else None),
            (opts.binomial_p if is_binom else None),
            (opts.poisson_lambda if is_pois else None),
            (opts.skewed_normal_location if is_skew else None),
            (opts.skewed_normal_scale if is_skew else None),
            (opts.skewed_normal_shape if is_skew else None),
            (opts.uniform_lower if is_unif else None),
            (opts.uniform_upper if is_unif else None),
            (opts.normal_mean if is_norm else None),
            (opts.normal_sd if is_norm else None),
        )
    elif opts.lst_desc_data_type == "dataSequence":
        if not opts.lst_desc_data_sequence_input.strip():
            report.callout(
                "empty_sequence",
                "Enter a comma-separated sequence of numbers (e.g., `2, 4, 4, 5, 7, 9`), or switch to Random sample / Select variable.",
                level="info",
                title="Input Sequence Needed",
            )
            return report
        try:
            values = _parse_sequence(opts.lst_desc_data_sequence_input)
        except ValueError as exc:
            report.callout("invalid_sequence", str(exc), level="warning", title="Invalid Sequence")
            return report
        if len(values) == 0:
            report.callout("empty_sequence", "No finite numbers found in the entered sequence.", level="warning")
            return report
    else:
        if not opts.selected_variable:
            report.callout(
                "no_variable",
                "Select a scale variable from the dataset to compute descriptive statistics.",
                level="info",
                title="Select Variable",
            )
            return report
        if opts.selected_variable not in data.columns:
            report.callout(
                "missing_variable",
                f"Selected variable '{opts.selected_variable}' was not found in the active dataset.",
                level="warning",
                title="Missing Variable",
            )
            return report
        values, row_ids, var_label = extract_numeric_column(data, opts.selected_variable)
        if len(values) == 0:
            report.callout(
                "empty_variable",
                f"Variable '{var_label}' has no finite observations.",
                level="warning",
                title="No Observations",
            )
            return report

    summary = _step_compute_desc_stats(values)
    mode_str = (
        "All unique"
        if not summary["modes"]
        else ", ".join(f"{m:g}" for m in summary["modes"][:5])
    )
    report.table(
        "descriptives_table",
        title=f"Descriptive Statistics — {var_label}",
        columns=[
            jasp.TableColumn(key="n", label="n", type="int"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="median", label="Median", type="number"),
            jasp.TableColumn(key="mode", label="Mode", type="string"),
            jasp.TableColumn(key="sd", label="Std. Dev.", type="number"),
            jasp.TableColumn(key="var", label="Variance", type="number"),
            jasp.TableColumn(key="range", label="Range", type="number"),
            jasp.TableColumn(key="iqr", label="IQR", type="number"),
            jasp.TableColumn(key="q1", label="Q1", type="number"),
            jasp.TableColumn(key="q3", label="Q3", type="number"),
            jasp.TableColumn(key="min", label="Min", type="number"),
            jasp.TableColumn(key="max", label="Max", type="number"),
        ],
        rows=[
            {
                "n": summary["n"],
                "mean": summary["mean"],
                "median": summary["median"],
                "mode": mode_str,
                "sd": summary["sd"],
                "var": summary["var"],
                "range": summary["range"],
                "iqr": summary["iqr"],
                "q1": summary["q1"],
                "q3": summary["q3"],
                "min": summary["min"],
                "max": summary["max"],
            }
        ],
    )

    if opts.ls_desc_statistics == "LSdescSD" and (
        not math.isfinite(summary["sd"]) or summary["sd"] == 0.0
    ):
        report.callout(
            "zero_variance",
            "No variance: All values are equal.",
            level="warning",
            title="Zero Variance",
        )
        return report

    vlines = _stat_overlay_vlines(summary, opts.ls_desc_statistics)

    if opts.ls_desc_hist_bar:
        if summary["discrete"]:
            report.plot(
                "plots/barplot",
                title="Barplot",
                spec_or_chart=_build_desc_barplot_chart(
                    values,
                    x_label=var_label,
                    vlines=vlines,
                    color_palette=opts.desc_color_palette,
                ),
                width=520,
                height=320,
            )
        else:
            use_dens = opts.ls_desc_hist_count_or_dens == "LSdescHistDens"
            hist_chart = prebinned_histogram_chart(
                values,
                x_label=var_label,
                bin_width_type=opts.desc_bin_width_type,
                manual_bins=opts.desc_number_of_bins,
                density=use_dens,
                show_density_curve=use_dens,
                show_rugs=opts.ls_desc_hist_bar_rugs,
                vlines=vlines,
                color_palette=opts.desc_color_palette,
                width=520,
                height=320,
            )
            report.plot(
                "plots/histogram",
                title="Histogram",
                spec_or_chart=hist_chart,
                width=520,
                height=320,
            )

    if opts.ls_desc_dot_plot:
        report.plot(
            "plots/dotplot",
            title="Dotplot",
            spec_or_chart=_build_desc_dotplot_chart(
                values,
                x_label=var_label,
                row_ids=row_ids,
                show_rugs=opts.ls_desc_dot_plot_rugs,
                vlines=vlines,
                color_palette=opts.desc_color_palette,
            ),
            width=520,
            height=320,
        )

    if opts.ls_desc_explanation and opts.ls_desc_statistics != "none":
        explanations = {
            "LSdescMean": f"**Mean ({summary['mean']:.3f})**: The arithmetic average (balance point) of all observations: Σxᵢ / n.",
            "LSdescMedian": f"**Median ({summary['median']:.3f})**: The 50th percentile splitting the ordered data into two equal halves (50% below, 50% above).",
            "LSdescMode": f"**Mode ({mode_str})**: The most frequently occurring value(s) in the dataset.",
            "LSdescMMM": f"**Central Tendency Comparison**: Mean = {summary['mean']:.3f}, Median = {summary['median']:.3f}, Mode = {mode_str}. In skewed data, the mean is pulled toward the tail relative to the median and mode.",
            "LSdescRange": f"**Range ({summary['range']:.3f})**: The full spread between maximum ({summary['max']:.3f}) and minimum ({summary['min']:.3f}).",
            "LSdescQR": f"**Quartiles & IQR ({summary['iqr']:.3f})**: Q1 = {summary['q1']:.3f}, Median (Q2) = {summary['median']:.3f}, Q3 = {summary['q3']:.3f}; IQR = Q3 − Q1 covers the middle 50% of observations.",
            "LSdescSD": f"**Standard Deviation ({summary['sd']:.3f})**: Typical deviation of observations from the mean ({summary['mean']:.3f}); Variance = {summary['var']:.3f}.",
        }
        report.text(
            "explanation_text",
            explanations[opts.ls_desc_statistics],
            title="Explanation",
        )

    return report


__all__ = ["LSTDescriptivesOptions", "lst_descriptives"]

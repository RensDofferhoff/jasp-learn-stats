"""Central Limit Theorem, Standard Error, and Sample Variability (`LSTcentralLimitTheorem`, `LSTstandardError`, `LSTsampleVariability`)."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats

import jasp

from ._common import (
    coerce_int_seed,
    histogram_bin_edges,
    prebinned_histogram_chart,
    promote_radio_names,
    stacked_dotplot_coords,
    unwrap_qml,
)


# ── Option Models ────────────────────────────────────────────────────────────


class _CLTBaseOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    clt_parent_distribution: Literal["normal", "uniform", "skewed"] = Field(
        default="normal", alias="cltParentDistribution"
    )
    parent_show: bool = Field(default=True, alias="parentShow")
    parent_explain: bool = Field(default=False, alias="parentExplain")

    clt_mean: float = Field(default=0.0, alias="cltMean")
    clt_std_dev: float = Field(default=1.0, gt=0.0, alias="cltStdDev")
    clt_range: float = Field(default=1.0, gt=0.0, alias="cltRange")
    clt_skew_direction: Literal["left", "right"] = Field(
        default="left", alias="cltSkewDirection"
    )
    clt_skew_intensity: Literal["low", "medium", "high"] = Field(
        default="low", alias="cltSkewIntensity"
    )

    clt_sample_size: int = Field(default=30, ge=1, le=50_000, alias="cltSampleSize")
    clt_sample_amount: int = Field(default=100, ge=1, le=50_000, alias="cltSampleAmount")
    samples_show: bool = Field(default=True, alias="samplesShow")
    samples_show_rugs: bool = Field(default=True, alias="samplesShowRugs")
    samples_explain: bool = Field(default=False, alias="samplesExplain")
    clt_sample_seed: int = Field(default=1, alias="cltSampleSeed")

    clt_sample_show_type: Literal["first", "last", "range", "all"] = Field(
        default="first", alias="cltSampleShowType"
    )
    clt_first_or_last_samples: int = Field(
        default=7, ge=1, alias="cltFirstOrLastSamples"
    )
    clt_from_sample: int = Field(default=1, ge=1, alias="cltFromSample")
    clt_to_sample: int = Field(default=7, ge=1, alias="cltToSample")

    sampling_dist_show: bool = Field(default=True, alias="samplingDistShow")
    sampling_dist_show_normal: bool = Field(default=True, alias="samplingDistShowNormal")
    sampling_dist_show_rugs: bool = Field(default=True, alias="samplingDistShowRugs")
    sampling_dist_explain: bool = Field(default=False, alias="samplingDistExplain")

    clt_color_palette: str = Field(default="colorblind", alias="cltColorPalette")
    clt_bin_width_type: Literal["sturges", "scott", "doane", "fd", "manual"] = Field(
        default="sturges", alias="cltBinWidthType"
    )
    clt_number_of_bins: int = Field(default=30, ge=3, le=10_000, alias="cltNumberOfBins")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {k: unwrap_qml(v) for k, v in data.items()}

    @field_validator("clt_sample_seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)

    @field_validator("clt_number_of_bins", mode="before")
    @classmethod
    def _v_bins(cls, v: Any) -> int:
        val = unwrap_qml(v)
        if isinstance(val, (int, float)):
            return max(3, min(10_000, int(round(float(val)))))
        return 30


class LSTCentralLimitTheoremOptions(_CLTBaseOptions):
    pass


class LSTStandardErrorOptions(_CLTBaseOptions):
    pass


class LSTSampleVariabilityOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    sv_parent_size_type: Literal["svParentInfinite", "svParentFinite"] = Field(
        default="svParentInfinite", alias="svParentSizeType"
    )
    sv_parent_size: int = Field(default=100, ge=1, le=100_000, alias="svParentSize")
    clt_parent_distribution: Literal["normal", "uniform", "skewed", "binomial"] = Field(
        default="normal", alias="cltParentDistribution"
    )
    parent_show: bool = Field(default=True, alias="parentShow")
    parent_explain: bool = Field(default=False, alias="parentExplain")

    clt_mean: float = Field(default=0.0, alias="cltMean")
    clt_std_dev: float = Field(default=1.0, gt=0.0, alias="cltStdDev")
    clt_range: float = Field(default=1.0, gt=0.0, alias="cltRange")
    clt_skew_direction: Literal["left", "right"] = Field(
        default="left", alias="cltSkewDirection"
    )
    clt_skew_intensity: Literal["low", "medium", "high"] = Field(
        default="low", alias="cltSkewIntensity"
    )
    binom_prob: float = Field(default=0.5, gt=0.0, le=1.0, alias="binomProb")

    clt_sample_size: int = Field(default=10, ge=1, le=50_000, alias="cltSampleSize")
    clt_sample_amount: int = Field(default=10, ge=1, le=50_000, alias="cltSampleAmount")
    samples_show: bool = Field(default=True, alias="samplesShow")
    samples_show_rugs: bool = Field(default=True, alias="samplesShowRugs")
    samples_explain: bool = Field(default=False, alias="samplesExplain")
    clt_sample_seed: int = Field(default=1, alias="cltSampleSeed")

    sv_sample_show_type: Literal["first", "last", "range", "all"] = Field(
        default="first", alias="svSampleShowType"
    )
    sv_first_or_last_samples: int = Field(
        default=7, ge=1, alias="svFirstOrLastSamples"
    )
    sv_from_sample: int = Field(default=1, ge=1, alias="svFromSample")
    sv_to_sample: int = Field(default=7, ge=1, alias="svToSample")

    clt_color_palette: str = Field(default="colorblind", alias="cltColorPalette")
    clt_bin_width_type: Literal["sturges", "scott", "doane", "fd", "manual"] = Field(
        default="sturges", alias="cltBinWidthType"
    )
    clt_number_of_bins: int = Field(default=30, ge=3, le=10_000, alias="cltNumberOfBins")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        promote_radio_names(
            out, "svParentSizeType", ("svParentInfinite", "svParentFinite"), default="svParentInfinite"
        )
        return out

    @field_validator("sv_parent_size", mode="before")
    @classmethod
    def _v_int_field(cls, v: Any) -> int:
        val = unwrap_qml(v)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(1, int(round(float(val))))
        return 100

    @field_validator("clt_number_of_bins", mode="before")
    @classmethod
    def _v_bins(cls, v: Any) -> int:
        val = unwrap_qml(v)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(3, min(10_000, int(round(float(val)))))
        return 30

    @field_validator("clt_sample_seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)


# ── Cached Simulation Steps ──────────────────────────────────────────────────


def _theoretical_parent_sd(
    distribution: str,
    sd_param: float,
    range_param: float,
    binom_prob: float,
) -> float:
    if distribution == "uniform":
        return range_param / math.sqrt(12.0)
    if distribution == "binomial":
        return math.sqrt(binom_prob * (1.0 - binom_prob))
    return sd_param


def _skew_alpha(direction: str, intensity: str, *, for_plot: bool = False) -> float:
    if for_plot:
        mag = {"low": 2.0, "medium": 5.0, "high": 50.0}[intensity]
    else:
        mag = {"low": 1.5, "medium": 3.0, "high": 10.0}[intensity]
    return -mag if direction == "left" else mag


@jasp.step(cache="always")
def _step_generate_and_sample(
    distribution: str,
    mean: float | None,
    sd: float | None,
    range_val: float | None,
    skew_dir: str | None,
    skew_intensity: str | None,
    binom_prob: float | None,
    sample_size: int,
    sample_amount: int,
    seed: int,
    finite_pop_size: int | None,
) -> dict[str, Any]:
    """Generate parent population and draw `sample_amount` samples of size `sample_size`."""
    rng = np.random.default_rng(seed)
    pop_n = int(finite_pop_size) if finite_pop_size is not None else 100_000

    if distribution == "normal":
        assert mean is not None and sd is not None
        raw = rng.normal(mean, sd, size=pop_n)
        s = float(np.std(raw, ddof=1)) if pop_n > 1 else 1.0
        pop = mean + sd * (raw - float(np.mean(raw))) / (s if s > 0 else 1.0)
    elif distribution == "uniform":
        assert mean is not None and range_val is not None
        lo = mean - range_val / 2.0
        hi = mean + range_val / 2.0
        raw = rng.uniform(lo, hi, size=pop_n)
        pop = mean + (raw - float(np.mean(raw)))
    elif distribution == "skewed":
        assert mean is not None and sd is not None and skew_dir is not None and skew_intensity is not None
        alpha = _skew_alpha(skew_dir, skew_intensity, for_plot=False)
        raw = stats.skewnorm.rvs(a=alpha, loc=mean, scale=sd, size=pop_n, random_state=rng)
        s = float(np.std(raw, ddof=1)) if pop_n > 1 else 1.0
        pop = mean + sd * (raw - float(np.mean(raw))) / (s if s > 0 else 1.0)
    elif distribution == "binomial":
        assert binom_prob is not None
        n_ones = int(round(pop_n * binom_prob))
        n_ones = max(0, min(pop_n, n_ones))
        pop = np.concatenate([np.ones(n_ones, dtype=np.float64), np.full(pop_n - n_ones, 2.0)])
    else:
        raise ValueError(f"Unknown distribution: {distribution!r}")

    samples = np.empty((sample_amount, sample_size), dtype=np.float64)
    sample_indices: np.ndarray | None = None

    if finite_pop_size is None:
        for i in range(sample_amount):
            if i % 100 == 0:
                jasp.check_cancelled()
            samples[i] = rng.choice(pop, size=sample_size, replace=True)
    else:
        perm = rng.permutation(pop_n)
        sample_indices = np.empty((sample_amount, sample_size), dtype=np.int64)
        for i in range(sample_amount):
            if i % 50 == 0:
                jasp.check_cancelled()
            start = i * sample_size
            idx = perm[start : start + sample_size]
            sample_indices[i] = idx
            samples[i] = pop[idx]

    means = np.mean(samples, axis=1)
    sds = np.std(samples, axis=1, ddof=1) if sample_size > 1 else np.zeros(sample_amount)
    ses = sds / math.sqrt(sample_size)

    return {
        "pop": pop,
        "samples": samples,
        "sample_indices": sample_indices,
        "sample_means": means,
        "sample_sds": sds,
        "sample_ses": ses,
    }


# ── Helpers & Plot Builders (Theme-Free Vega-Lite v6) ────────────────────────


def _visible_sample_range(
    show_type: str,
    max_samples: int,
    first_or_last: int,
    from_sample: int,
    to_sample: int,
) -> tuple[int, int]:
    if max_samples <= 0:
        return 1, 0
    if show_type == "first":
        return 1, min(max_samples, max(1, first_or_last))
    if show_type == "last":
        k = min(max_samples, max(1, first_or_last))
        return max(1, max_samples - k + 1), max_samples
    if show_type == "range":
        lo = max(1, min(max_samples, from_sample))
        hi = max(lo, min(max_samples, to_sample))
        return lo, hi
    return 1, max_samples


def _build_parent_dist_chart(
    distribution: str,
    mean: float,
    sd_param: float,
    range_val: float,
    skew_dir: str,
    skew_intensity: str,
    binom_prob: float,
    *,
    show_sd: bool = False,
) -> alt.Chart | alt.LayerChart:
    eff_sd = _theoretical_parent_sd(distribution, sd_param, range_val, binom_prob)
    if distribution == "binomial":
        df = pl.DataFrame(
            {
                "category": ["1", "2"],
                "prob": [binom_prob, 1.0 - binom_prob],
                "label": [f"P(1) = {binom_prob:.2f}", f"P(2) = {1.0 - binom_prob:.2f}"],
            }
        )
        bars = (
            alt.Chart(df)
            .mark_bar(opacity=0.82, width={"band": 0.5})
            .encode(
                x=alt.X("category:N", title="Outcome"),
                y=alt.Y("prob:Q", title="Probability", scale=alt.Scale(domain=[0.0, 1.0])),
                color=alt.Color("category:N", title="Outcome", legend=alt.Legend(title="Outcome")),
                tooltip=[
                    alt.Tooltip("category:N", title="Category"),
                    alt.Tooltip("prob:Q", format=".4f", title="Probability"),
                ],
            )
        )
        txt = (
            alt.Chart(df)
            .mark_text(dy=-8, fontSize=11)
            .encode(
                x=alt.X("category:N", title="Outcome"),
                y=alt.Y("prob:Q", title="Probability"),
                text="label:N",
            )
        )
        return alt.layer(bars, txt).properties(width=520, height=280)

    lo_x = mean - 3.5 * eff_sd
    hi_x = mean + 3.5 * eff_sd
    xs = np.linspace(lo_x, hi_x, 240)
    if distribution == "normal":
        ys = stats.norm.pdf(xs, loc=mean, scale=eff_sd)
    elif distribution == "uniform":
        u_lo = mean - range_val / 2.0
        u_hi = mean + range_val / 2.0
        ys = stats.uniform.pdf(xs, loc=u_lo, scale=range_val)
    else:
        alpha = _skew_alpha(skew_dir, skew_intensity, for_plot=True)
        # Standardize skewnorm density to exact mean & eff_sd
        delta = alpha / math.sqrt(1.0 + alpha**2)
        sn_sd = math.sqrt(max(1.0 - 2.0 * delta**2 / math.pi, 1e-6))
        sn_mean = delta * math.sqrt(2.0 / math.pi)
        z = (xs - mean) / eff_sd * sn_sd + sn_mean
        ys = stats.skewnorm.pdf(z, a=alpha) * (sn_sd / eff_sd)

    max_y = max(float(np.max(ys)), 1e-6)
    df = pl.DataFrame({"x": xs.tolist(), "y": ys.tolist()})
    area = (
        alt.Chart(df)
        .mark_area(opacity=0.32)
        .encode(
            x=alt.X("x:Q", title="Value", scale=alt.Scale(domain=[lo_x, hi_x])),
            y=alt.Y("y:Q", title="Density", scale=alt.Scale(domain=[0.0, max_y * 1.18])),
        )
    )
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("x:Q", title="Value"),
            y=alt.Y("y:Q", title="Density"),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title="Value"),
                alt.Tooltip("y:Q", format=".4f", title="Density"),
            ],
        )
    )
    layers: list[alt.Chart] = [area, line]

    mean_df = pl.DataFrame({"x": [mean, mean], "y": [0.0, max_y * 1.05]})
    mean_lbl = pl.DataFrame({"x": [mean], "y": [max_y * 1.08], "text": [f"μ = {mean:.2f}"]})
    layers.append(
        alt.Chart(mean_df)
        .mark_line(strokeDash=[5, 3], strokeWidth=1.8)
        .encode(x=alt.X("x:Q", title="Value"), y=alt.Y("y:Q", title="Density"))
    )
    layers.append(
        alt.Chart(mean_lbl)
        .mark_text(fontSize=11, fontWeight="bold")
        .encode(x=alt.X("x:Q", title="Value"), y=alt.Y("y:Q", title="Density"), text="text:N")
    )

    if show_sd:
        sd_df = pl.DataFrame({"x": [mean - eff_sd, mean + eff_sd], "y": [max_y * 0.65, max_y * 0.65]})
        sd_lbl = pl.DataFrame(
            {"x": [mean + eff_sd], "y": [max_y * 0.72], "text": [f"σ = {eff_sd:.2f}"]}
        )
        layers.append(
            alt.Chart(sd_df)
            .mark_line(strokeWidth=2.4)
            .encode(x=alt.X("x:Q", title="Value"), y=alt.Y("y:Q", title="Density"))
        )
        layers.append(
            alt.Chart(sd_lbl)
            .mark_text(dx=4, align="left", fontSize=11)
            .encode(x=alt.X("x:Q", title="Value"), y=alt.Y("y:Q", title="Density"), text="text:N")
        )

    return alt.layer(*layers).properties(width=520, height=280)


def _build_samples_grid_chart(
    samples: np.ndarray,
    from_idx: int,
    to_idx: int,
    *,
    distribution: str,
    bin_width_type: str,
    manual_bins: int,
    show_rugs: bool,
    show_sd: bool = False,
    show_se: bool = False,
) -> tuple[alt.Chart | alt.ConcatChart, str | None]:
    max_panels = 12
    indices = list(range(from_idx - 1, to_idx))
    caption: str | None = None
    if len(indices) > max_panels:
        indices = indices[:max_panels]
        caption = f"Displaying first {max_panels} of {to_idx - from_idx + 1} selected samples (full table below)."

    if distribution == "binomial":
        panels: list[alt.Chart] = []
        for idx in indices:
            s_arr = samples[idx]
            c1 = int(np.sum(s_arr == 1.0))
            c2 = int(np.sum(s_arr == 2.0))
            df = pl.DataFrame({"cat": ["1", "2"], "count": [c1, c2]})
            p = (
                alt.Chart(df)
                .mark_bar(opacity=0.82)
                .encode(
                    x=alt.X("cat:N", title="Outcome"),
                    y=alt.Y("count:Q", title="Count"),
                    tooltip=[alt.Tooltip("cat:N", title="Outcome"), alt.Tooltip("count:Q", title="Count")],
                )
                .properties(width=230, height=150, title=f"Sample {idx + 1} (1: {c1}, 2: {c2})")
            )
            panels.append(p)
        if len(panels) == 1:
            return panels[0], caption
        return alt.concat(*panels, columns=2), caption

    selected_flat = samples[indices].ravel()
    edges, _ = histogram_bin_edges(
        selected_flat, bin_width_type=bin_width_type, manual_bins=manual_bins
    )
    x_dom = [float(edges[0]), float(edges[-1])]
    panels_l: list[alt.LayerChart] = []
    for idx in indices:
        s_arr = samples[idx]
        counts, _ = np.histogram(s_arr, bins=edges)
        hist_df = pl.DataFrame(
            {
                "bin_start": edges[:-1].tolist(),
                "bin_end": edges[1:].tolist(),
                "count": counts.astype(int).tolist(),
            }
        )
        m_val = float(np.mean(s_arr))
        sd_val = float(np.std(s_arr, ddof=1)) if len(s_arr) > 1 else 0.0
        se_val = sd_val / math.sqrt(len(s_arr))
        parts = [f"Mean={m_val:.2f}"]
        if show_sd:
            parts.append(f"SD={sd_val:.2f}")
        if show_se:
            parts.append(f"SE={se_val:.2f}")
        title = f"Sample {idx + 1} ({', '.join(parts)})"

        bars = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.78, strokeWidth=0.5)
            .encode(
                x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title="Value", scale=alt.Scale(domain=x_dom)),
                x2="bin_end:Q",
                y=alt.Y("count:Q", title="Count"),
                tooltip=[
                    alt.Tooltip("bin_start:Q", format=".2f", title="Bin Start"),
                    alt.Tooltip("bin_end:Q", format=".2f", title="Bin End"),
                    alt.Tooltip("count:Q", title="Count"),
                ],
            )
        )
        sub_layers: list[alt.Chart] = [bars]
        mean_rule = (
            alt.Chart(pl.DataFrame({"x": [m_val]}))
            .mark_rule(strokeWidth=1.8, strokeDash=[4, 3])
            .encode(x=alt.X("x:Q", title="Value"))
        )
        sub_layers.append(mean_rule)
        if show_rugs:
            rug_df = pl.DataFrame({"x": s_arr[:500].tolist(), "y": [0.0] * min(len(s_arr), 500)})
            sub_layers.append(
                alt.Chart(rug_df)
                .mark_tick(thickness=1.0, size=6, opacity=0.55)
                .encode(x=alt.X("x:Q", title="Value"), y=alt.Y("y:Q", title="Count"))
            )
        panels_l.append(alt.layer(*sub_layers).properties(width=230, height=150, title=title))

    if len(panels_l) == 1:
        return panels_l[0], caption
    return alt.concat(*panels_l, columns=2), caption


def _build_sampling_dist_chart(
    sample_means: np.ndarray,
    *,
    bin_width_type: str,
    manual_bins: int,
    show_normal: bool,
    show_rugs: bool,
    show_sd: bool = False,
    parent_x_domain: list[float] | None = None,
) -> alt.LayerChart:
    edges, _ = histogram_bin_edges(
        sample_means, bin_width_type=bin_width_type, manual_bins=manual_bins
    )
    counts, _ = np.histogram(sample_means, bins=edges)
    widths = np.diff(edges)
    bin_w = float(np.mean(widths)) if len(widths) > 0 else 1.0
    n_k = len(sample_means)
    mean_of_means = float(np.mean(sample_means))
    sd_of_means = float(np.std(sample_means, ddof=1)) if n_k > 1 else 0.0

    x_dom = parent_x_domain if parent_x_domain is not None else [
        float(min(edges[0], mean_of_means - 3.0 * sd_of_means)),
        float(max(edges[-1], mean_of_means + 3.0 * sd_of_means)),
    ]
    if x_dom[1] <= x_dom[0]:
        x_dom = [x_dom[0] - 1.0, x_dom[1] + 1.0]

    max_count = max(int(np.max(counts)), 1)
    y_top = float(max_count) * 1.18

    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "count": counts.astype(int).tolist(),
        }
    )
    bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.76, strokeWidth=0.6)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title="Sample Mean", scale=alt.Scale(domain=x_dom)),
            x2="bin_end:Q",
            y=alt.Y("count:Q", title="Count", scale=alt.Scale(domain=[0.0, y_top])),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]

    if show_normal and sd_of_means > 0.0:
        gx = np.linspace(x_dom[0], x_dom[1], 200)
        gy = stats.norm.pdf(gx, loc=mean_of_means, scale=sd_of_means) * bin_w * float(n_k)
        norm_df = pl.DataFrame({"x": gx.tolist(), "y": gy.tolist()})
        layers.append(
            alt.Chart(norm_df)
            .mark_line(strokeWidth=2.0)
            .encode(x=alt.X("x:Q", title="Sample Mean"), y=alt.Y("y:Q", title="Count"))
        )

    if show_rugs:
        rug_df = pl.DataFrame({"x": sample_means[:2000].tolist(), "y": [0.0] * min(n_k, 2000)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(thickness=1.2, size=8, opacity=0.6)
            .encode(x=alt.X("x:Q", title="Sample Mean"), y=alt.Y("y:Q", title="Count"))
        )

    mean_df = pl.DataFrame({"x": [mean_of_means, mean_of_means], "y": [0.0, y_top * 0.92]})
    mean_lbl = pl.DataFrame(
        {"x": [mean_of_means], "y": [y_top * 0.95], "text": [f"Mean = {mean_of_means:.2f}"]}
    )
    layers.append(
        alt.Chart(mean_df)
        .mark_line(strokeDash=[5, 3], strokeWidth=1.8)
        .encode(x=alt.X("x:Q", title="Sample Mean"), y=alt.Y("y:Q", title="Count"))
    )
    layers.append(
        alt.Chart(mean_lbl)
        .mark_text(fontSize=11, fontWeight="bold")
        .encode(x=alt.X("x:Q", title="Sample Mean"), y=alt.Y("y:Q", title="Count"), text="text:N")
    )

    if show_sd and sd_of_means > 0.0:
        se_df = pl.DataFrame(
            {"x": [mean_of_means - sd_of_means, mean_of_means + sd_of_means], "y": [y_top * 0.78, y_top * 0.78]}
        )
        se_lbl = pl.DataFrame(
            {"x": [mean_of_means + sd_of_means], "y": [y_top * 0.83], "text": [f"SE = {sd_of_means:.2f}"]}
        )
        layers.append(
            alt.Chart(se_df)
            .mark_line(strokeWidth=2.4)
            .encode(x=alt.X("x:Q", title="Sample Mean"), y=alt.Y("y:Q", title="Count"))
        )
        layers.append(
            alt.Chart(se_lbl)
            .mark_text(dx=4, align="left", fontSize=11)
            .encode(x=alt.X("x:Q", title="Sample Mean"), y=alt.Y("y:Q", title="Count"), text="text:N")
        )

    return alt.layer(*layers).properties(width=520, height=300)


def _emit_clt_summary_table(
    report: jasp.Report,
    *,
    distribution: str,
    pop_mean: float,
    pop_sd: float,
    sample_size: int,
    sample_means: np.ndarray,
) -> None:
    theo_se = pop_sd / math.sqrt(sample_size)
    emp_mean = float(np.mean(sample_means))
    emp_se = float(np.std(sample_means, ddof=1)) if len(sample_means) > 1 else math.nan
    report.table(
        "sampling_summary",
        title="Sampling Distribution Summary",
        columns=[
            jasp.TableColumn(key="quantity", label="Quantity", type="string"),
            jasp.TableColumn(key="theoretical", label="Theoretical (Parent)", type="number"),
            jasp.TableColumn(key="empirical", label="Empirical (Simulated)", type="number"),
        ],
        rows=[
            {"quantity": "Mean", "theoretical": pop_mean, "empirical": emp_mean},
            {"quantity": "Std. Dev. / Standard Error", "theoretical": theo_se, "empirical": emp_se},
        ],
        footnotes=[
            {
                "id": "clt_note",
                "text": (
                    f"Parent distribution: {distribution} (σ = {pop_sd:.3f}), "
                    f"n = {sample_size} observations per sample, k = {len(sample_means)} samples."
                ),
            }
        ],
    )


# ── Analysis 3: LSTcentralLimitTheorem ───────────────────────────────────────


@jasp.analysis("LSTcentralLimitTheorem")
def lst_central_limit_theorem(
    data: jasp.Dataset, opts: LSTCentralLimitTheoremOptions
) -> jasp.Report:
    report = jasp.Report()
    dist = opts.clt_parent_distribution
    sim = _step_generate_and_sample(
        dist,
        (opts.clt_mean if dist != "binomial" else None),
        (opts.clt_std_dev if dist in ("normal", "skewed") else None),
        (opts.clt_range if dist == "uniform" else None),
        (opts.clt_skew_direction if dist == "skewed" else None),
        (opts.clt_skew_intensity if dist == "skewed" else None),
        None,
        opts.clt_sample_size,
        opts.clt_sample_amount,
        opts.clt_sample_seed,
        None,
    )

    pop_sd = _theoretical_parent_sd(
        opts.clt_parent_distribution, opts.clt_std_dev, opts.clt_range, 0.5
    )
    _emit_clt_summary_table(
        report,
        distribution=opts.clt_parent_distribution,
        pop_mean=opts.clt_mean,
        pop_sd=pop_sd,
        sample_size=opts.clt_sample_size,
        sample_means=sim["sample_means"],
    )

    if opts.parent_show:
        report.plot(
            "plots/parent_distribution",
            title="Parent Distribution",
            spec_or_chart=_build_parent_dist_chart(
                opts.clt_parent_distribution,
                opts.clt_mean,
                opts.clt_std_dev,
                opts.clt_range,
                opts.clt_skew_direction,
                opts.clt_skew_intensity,
                0.5,
                show_sd=False,
            ),
            width=520,
            height=280,
        )
    if opts.parent_explain:
        report.text(
            "parent_explanation",
            (
                f"**Parent Distribution ({opts.clt_parent_distribution.title()})**\n\n"
                f"The parent population has mean μ = {opts.clt_mean:.3f} and standard deviation σ = {pop_sd:.3f}. "
                "Regardless of the parent distribution shape (normal, uniform, or skewed), "
                "the Central Limit Theorem guarantees that the distribution of sample means approaches a Normal "
                "distribution as sample size n grows."
            ),
            title="Parent Distribution Explanation",
        )

    if opts.samples_show:
        lo_s, hi_s = _visible_sample_range(
            opts.clt_sample_show_type,
            len(sim["samples"]),
            opts.clt_first_or_last_samples,
            opts.clt_from_sample,
            opts.clt_to_sample,
        )
        chart, cap = _build_samples_grid_chart(
            sim["samples"],
            lo_s,
            hi_s,
            distribution=opts.clt_parent_distribution,
            bin_width_type=opts.clt_bin_width_type,
            manual_bins=opts.clt_number_of_bins,
            show_rugs=opts.samples_show_rugs,
        )
        report.plot("plots/samples", title="Samples", spec_or_chart=chart, caption=cap, width=520, height=340)
    if opts.samples_explain:
        report.text(
            "samples_explanation",
            (
                f"**Individual Samples**\n\n"
                f"Each sample draws n = {opts.clt_sample_size} independent observations from the parent population. "
                "Individual sample histograms reflect the parent distribution's shape, while each sample's mean "
                "(vertical dashed line) fluctuates around μ."
            ),
            title="Samples Explanation",
        )

    if opts.sampling_dist_show:
        report.plot(
            "plots/sampling_distribution",
            title="Sampling Distribution of the Mean",
            spec_or_chart=_build_sampling_dist_chart(
                sim["sample_means"],
                bin_width_type=opts.clt_bin_width_type,
                manual_bins=opts.clt_number_of_bins,
                show_normal=opts.sampling_dist_show_normal,
                show_rugs=opts.sampling_dist_show_rugs,
            ),
            width=520,
            height=300,
        )
    if opts.sampling_dist_explain:
        theo_se = pop_sd / math.sqrt(opts.clt_sample_size)
        report.text(
            "sampling_dist_explanation",
            (
                f"**Sampling Distribution of the Mean**\n\n"
                f"Collecting k = {opts.clt_sample_amount} sample means yields an approximately Normal distribution "
                f"centered at μ = {opts.clt_mean:.3f} with theoretical standard error σ / √n = {theo_se:.3f}."
            ),
            title="Sampling Distribution Explanation",
        )

    return report


# ── Analysis 4: LSTstandardError ─────────────────────────────────────────────


@jasp.analysis("LSTstandardError")
def lst_standard_error(data: jasp.Dataset, opts: LSTStandardErrorOptions) -> jasp.Report:
    report = jasp.Report()
    dist = opts.clt_parent_distribution
    sim = _step_generate_and_sample(
        dist,
        (opts.clt_mean if dist != "binomial" else None),
        (opts.clt_std_dev if dist in ("normal", "skewed") else None),
        (opts.clt_range if dist == "uniform" else None),
        (opts.clt_skew_direction if dist == "skewed" else None),
        (opts.clt_skew_intensity if dist == "skewed" else None),
        None,
        opts.clt_sample_size,
        opts.clt_sample_amount,
        opts.clt_sample_seed,
        None,
    )

    pop_sd = _theoretical_parent_sd(
        opts.clt_parent_distribution, opts.clt_std_dev, opts.clt_range, 0.5
    )
    _emit_clt_summary_table(
        report,
        distribution=opts.clt_parent_distribution,
        pop_mean=opts.clt_mean,
        pop_sd=pop_sd,
        sample_size=opts.clt_sample_size,
        sample_means=sim["sample_means"],
    )

    if opts.parent_show:
        report.plot(
            "plots/se_parent_distribution",
            title="Parent Distribution",
            spec_or_chart=_build_parent_dist_chart(
                opts.clt_parent_distribution,
                opts.clt_mean,
                opts.clt_std_dev,
                opts.clt_range,
                opts.clt_skew_direction,
                opts.clt_skew_intensity,
                0.5,
                show_sd=True,
            ),
            width=520,
            height=280,
        )
    if opts.parent_explain:
        report.text(
            "parent_explanation",
            (
                f"**Parent Distribution & Population SD**\n\n"
                f"The parent distribution has spread σ = {pop_sd:.3f} around mean μ = {opts.clt_mean:.3f}."
            ),
            title="Parent Distribution Explanation",
        )

    if opts.samples_show:
        lo_s, hi_s = _visible_sample_range(
            opts.clt_sample_show_type,
            len(sim["samples"]),
            opts.clt_first_or_last_samples,
            opts.clt_from_sample,
            opts.clt_to_sample,
        )
        chart, cap = _build_samples_grid_chart(
            sim["samples"],
            lo_s,
            hi_s,
            distribution=opts.clt_parent_distribution,
            bin_width_type=opts.clt_bin_width_type,
            manual_bins=opts.clt_number_of_bins,
            show_rugs=opts.samples_show_rugs,
            show_sd=True,
            show_se=True,
        )
        report.plot("plots/se_samples", title="Samples (Mean, SD, SE)", spec_or_chart=chart, caption=cap, width=520, height=340)
    if opts.samples_explain:
        report.text(
            "samples_explanation",
            (
                f"**Sample SD vs. Standard Error**\n\n"
                f"For each sample of size n = {opts.clt_sample_size}, the sample standard deviation s estimates σ, "
                f"while the estimated standard error SE = s / √n quantifies the uncertainty of that sample's mean."
            ),
            title="Samples Explanation",
        )

    if opts.sampling_dist_show:
        report.plot(
            "plots/se_sampling_distribution",
            title="Sampling Distribution of the Mean",
            spec_or_chart=_build_sampling_dist_chart(
                sim["sample_means"],
                bin_width_type=opts.clt_bin_width_type,
                manual_bins=opts.clt_number_of_bins,
                show_normal=opts.sampling_dist_show_normal,
                show_rugs=opts.sampling_dist_show_rugs,
                show_sd=True,
                parent_x_domain=[opts.clt_mean - 3.5 * pop_sd, opts.clt_mean + 3.5 * pop_sd],
            ),
            width=520,
            height=300,
        )
    if opts.sampling_dist_explain:
        report.text(
            "sampling_dist_explanation",
            (
                f"**Standard Error as the SD of Sample Means**\n\n"
                f"Plotted on the parent scale [μ ± 3.5σ], the sampling distribution of the mean is much narrower "
                f"(SD = SE = {pop_sd / math.sqrt(opts.clt_sample_size):.3f})."
            ),
            title="Sampling Distribution Explanation",
        )

    return report


# ── Analysis 5: LSTsampleVariability ─────────────────────────────────────────


def _build_finite_dotplot_chart(
    pop: np.ndarray,
    *,
    distribution: str,
    sampled_idx: np.ndarray | None = None,
    removed_idx: set[int] | None = None,
    title: str = "Population",
    width: int = 500,
    height: int = 240,
) -> alt.LayerChart:
    n = len(pop)
    if distribution == "binomial":
        rng = np.random.default_rng(123)
        x_plot = np.sort(rng.uniform(-3.0, 3.0, size=n))
        coords = stacked_dotplot_coords(x_plot, n_bins=min(30, max(10, n // 3)))
    else:
        coords = stacked_dotplot_coords(pop, n_bins=min(30, max(10, n // 3)))

    sampled_set = set(sampled_idx.tolist()) if sampled_idx is not None else set()
    rem_set = removed_idx or set()

    statuses: list[str] = []
    for orig_i in coords.get_column("idx").to_list():
        if orig_i in sampled_set:
            statuses.append("Current Sample")
        elif orig_i in rem_set:
            statuses.append("Already Sampled")
        elif distribution == "binomial":
            statuses.append("Category 1" if pop[orig_i] == 1.0 else "Category 2")
        else:
            statuses.append("Population")

    df = coords.with_columns(pl.Series("status", statuses))
    pts = (
        alt.Chart(df)
        .mark_circle(size=55, opacity=0.88)
        .encode(
            x=alt.X("x:Q", title="Value" if distribution != "binomial" else ""),
            y=alt.Y("y:Q", title="Count", scale=alt.Scale(zero=True)),
            color=alt.Color("status:N", title="Status", legend=alt.Legend(title="Status")),
            tooltip=[
                alt.Tooltip("raw_x:Q", format=".3f", title="Value"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )
    layers: list[alt.Chart] = [pts]
    if distribution != "binomial":
        focus_vals = pop[sampled_idx] if sampled_idx is not None and len(sampled_idx) > 0 else pop
        m_val = float(np.mean(focus_vals))
        layers.append(
            alt.Chart(pl.DataFrame({"x": [m_val]}))
            .mark_rule(strokeDash=[4, 3], strokeWidth=1.8)
            .encode(x=alt.X("x:Q", title="Value"))
        )
    return alt.layer(*layers).properties(width=width, height=height, title=title)


@jasp.analysis("LSTsampleVariability")
def lst_sample_variability(
    data: jasp.Dataset, opts: LSTSampleVariabilityOptions
) -> jasp.Report:
    report = jasp.Report()

    is_finite = opts.sv_parent_size_type == "svParentFinite"
    if is_finite and (opts.clt_sample_size * opts.clt_sample_amount) > opts.sv_parent_size:
        report.callout(
            "finite_population_too_small",
            (
                f"Population size too small. Cannot draw {opts.clt_sample_amount} samples "
                f"with size {opts.clt_sample_size} from a finite population of {opts.sv_parent_size}."
            ),
            level="warning",
            title="Population Size Too Small",
        )
        return report

    dist = opts.clt_parent_distribution
    sim = _step_generate_and_sample(
        dist,
        (opts.clt_mean if dist != "binomial" else None),
        (opts.clt_std_dev if dist in ("normal", "skewed") else None),
        (opts.clt_range if dist == "uniform" else None),
        (opts.clt_skew_direction if dist == "skewed" else None),
        (opts.clt_skew_intensity if dist == "skewed" else None),
        (opts.binom_prob if dist == "binomial" else None),
        opts.clt_sample_size,
        opts.clt_sample_amount,
        opts.clt_sample_seed,
        opts.sv_parent_size if is_finite else None,
    )

    samples: np.ndarray = sim["samples"]
    lo_s, hi_s = _visible_sample_range(
        opts.sv_sample_show_type,
        len(samples),
        opts.sv_first_or_last_samples,
        opts.sv_from_sample,
        opts.sv_to_sample,
    )

    # Summary table of simulated samples
    rows = []
    for i in range(lo_s - 1, hi_s):
        row: dict[str, Any] = {
            "sample": i + 1,
            "n": opts.clt_sample_size,
            "mean": float(sim["sample_means"][i]),
            "sd": float(sim["sample_sds"][i]),
        }
        if opts.clt_parent_distribution == "binomial":
            row["prop1"] = float(np.mean(samples[i] == 1.0))
        rows.append(row)

    cols = [
        jasp.TableColumn(key="sample", label="Sample", type="int"),
        jasp.TableColumn(key="n", label="n", type="int"),
        jasp.TableColumn(key="mean", label="Mean", type="number"),
        jasp.TableColumn(key="sd", label="Std. Dev.", type="number"),
    ]
    if opts.clt_parent_distribution == "binomial":
        cols.append(jasp.TableColumn(key="prop1", label="Prop (Category 1)", type="number"))
    report.table("sample_variability_summary", title="Sample Variability Summary", columns=cols, rows=rows)

    if not is_finite:
        if opts.parent_show:
            report.plot(
                "plots/parent_distribution",
                title="Parent Distribution",
                spec_or_chart=_build_parent_dist_chart(
                    opts.clt_parent_distribution,
                    opts.clt_mean,
                    opts.clt_std_dev,
                    opts.clt_range,
                    opts.clt_skew_direction,
                    opts.clt_skew_intensity,
                    opts.binom_prob,
                    show_sd=False,
                ),
                width=520,
                height=280,
            )
        if opts.parent_explain:
            report.text(
                "parent_explanation",
                "Infinite parent population: sampling with replacement preserves the same population distribution across every draw.",
                title="Parent Distribution Explanation",
            )
        if opts.samples_show:
            chart, cap = _build_samples_grid_chart(
                samples,
                lo_s,
                hi_s,
                distribution=opts.clt_parent_distribution,
                bin_width_type=opts.clt_bin_width_type,
                manual_bins=opts.clt_number_of_bins,
                show_rugs=opts.samples_show_rugs,
            )
            report.plot("plots/samples", title="Samples", spec_or_chart=chart, caption=cap, width=520, height=340)
        if opts.samples_explain:
            report.text(
                "samples_explanation",
                "Each sample differs due to random sampling variability around the true parent mean/proportion.",
                title="Samples Explanation",
            )
    else:
        pop = sim["pop"]
        sample_indices = sim["sample_indices"]
        if opts.parent_show:
            report.plot(
                "plots/parent_distribution",
                title="Finite Population",
                spec_or_chart=_build_finite_dotplot_chart(
                    pop,
                    distribution=opts.clt_parent_distribution,
                    title=f"Finite Population (N = {opts.sv_parent_size})",
                ),
                width=520,
                height=260,
            )
        if opts.parent_explain:
            report.text(
                "parent_explanation",
                f"Finite parent population of size N = {opts.sv_parent_size}: observations are drawn without replacement.",
                title="Parent Distribution Explanation",
            )
        if opts.samples_show:
            removed: set[int] = set()
            for idx in range(lo_s - 1):
                removed.update(sample_indices[idx].tolist())
            sub_charts: list[alt.LayerChart] = []
            max_panels = 8
            show_indices = list(range(lo_s - 1, hi_s))[:max_panels]
            for idx in show_indices:
                cur = sample_indices[idx]
                c_title = f"Sample {idx + 1} (Mean = {float(sim['sample_means'][idx]):.2f})"
                sub_charts.append(
                    _build_finite_dotplot_chart(
                        pop,
                        distribution=opts.clt_parent_distribution,
                        sampled_idx=cur,
                        removed_idx=set(removed),
                        title=c_title,
                        width=240,
                        height=170,
                    )
                )
                removed.update(cur.tolist())
            grid = (
                sub_charts[0]
                if len(sub_charts) == 1
                else alt.concat(*sub_charts, columns=2).resolve_scale(color="shared").resolve_legend(color="shared")
            )
            cap = (
                f"Displaying first {max_panels} of {hi_s - lo_s + 1} selected samples."
                if (hi_s - lo_s + 1) > max_panels
                else None
            )
            report.plot("plots/samples", title="Samples (Without Replacement)", spec_or_chart=grid, caption=cap, width=520, height=340)
        if opts.samples_explain:
            report.text(
                "samples_explanation",
                "Sampling without replacement removes drawn units from the remaining population, altering subsequent draws.",
                title="Samples Explanation",
            )

    return report


__all__ = [
    "LSTCentralLimitTheoremOptions",
    "LSTSampleVariabilityOptions",
    "LSTStandardErrorOptions",
    "lst_central_limit_theorem",
    "lst_sample_variability",
    "lst_standard_error",
]

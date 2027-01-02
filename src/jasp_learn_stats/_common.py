"""Shared QML option unwrapping, R-parity math helpers, and theme-free Vega-Lite utilities."""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import optimize, stats

import jasp
import jasp_graphs as jg
from jasp_graphs import histogram_bin_edges
from jasp_stats import (
    ad_norm_test,
    cvm_norm_test,
    lilliefors_test,
    noncentral_t_ci_for_d as _jasp_noncentral_t_ci_for_d,
    r_quantile,
    shapiro_francia as shapiro_francia_test,
    shapiro_wilk_safe as shapiro_wilk_test,
)


# ── QML Envelope & Option Coercion ───────────────────────────────────────────


def promote_radio_names(
    data: dict[str, Any],
    group_key: str,
    radio_names: Sequence[str],
    *,
    default: str | None = None,
) -> None:
    """Support both `{group: 'radioName'}` and `{radioName: True}` QML payloads."""
    raw_group = data.get(group_key)
    if isinstance(raw_group, str) and raw_group:
        return
    for rname in radio_names:
        if data.get(rname) is True:
            data[group_key] = rname
            return
    if default is not None and (
        group_key not in data or raw_group is None or isinstance(raw_group, bool) or raw_group == ""
    ):
        data[group_key] = default


# ── Dataset Projection & D11 Label Decoding ──────────────────────────────────


def display_label(data: jasp.Dataset | jasp.DatasetView | None, col: str) -> str:
    """Decode D11 storage tokens using dataset schema metadata with stateless fallback."""
    if not col:
        return ""
    if data is not None:
        if isinstance(data, jasp.Dataset):
            if col in data.columns:
                return data.display_name(col)
        elif col in data.columns:
            return data.display_name(col)
    return jg.decode_label(col)


def extract_numeric_column(
    data: jasp.Dataset,
    col: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Project `col` strictly via `data.select([col])` and return `(finite_vals, row_ids, label)`.

    Returns empty float64 / int64 arrays if the column is missing or has no finite numeric values.
    """
    if not col or col not in data.columns:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            display_label(data, col),
        )
    sub = data.select([col])
    label = sub.display_name(col)
    df = sub.to_polars(include_row_id=True)
    if df.height == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            label,
        )
    series_num = jasp.series_to_numeric(df.get_column(col))
    rids_raw = df.get_column("__row_id").cast(pl.Int64).to_numpy()
    vals_raw = series_num.to_numpy()
    mask = np.isfinite(vals_raw)
    return vals_raw[mask].astype(np.float64), rids_raw[mask].astype(np.int64), label


# ── R-Parity Mathematical & Statistical Helpers ──────────────────────────────
# `r_quantile`, `lilliefors_test`, `cvm_norm_test`, `ad_norm_test`,
# `shapiro_wilk_test`, and `shapiro_francia_test` are imported from
# `jasp_stats`; `histogram_bin_edges` is imported from `jasp_graphs`.


def noncentral_t_ci_for_d(
    t_stat: float,
    df: float,
    scale_factor: float,
    ci_level: float = 0.95,
) -> tuple[float, float]:
    """Exact noncentral-t CI for Cohen's d matching R `psych::d.ci` / `MBESS::conf.limits.nct`."""
    lo, hi = _jasp_noncentral_t_ci_for_d(t_stat, df, scale_factor, ci_level)
    return (math.nan if lo is None else lo, math.nan if hi is None else hi)


def beta_hpd(a: float, b: float, cred_mass: float = 0.95) -> tuple[float, float]:
    """Exact unimodal highest posterior density (HPD) interval for Beta(a, b) with a >= 1, b >= 1."""
    if a <= 1.0 and b > 1.0:
        return 0.0, float(stats.beta.ppf(cred_mass, a, b))
    if b <= 1.0 and a > 1.0:
        return float(stats.beta.ppf(1.0 - cred_mass, a, b)), 1.0
    if a <= 1.0 and b <= 1.0:
        return 0.0, float(stats.beta.ppf(cred_mass, a, b))
    tail_mass = 1.0 - cred_mass
    res = optimize.minimize_scalar(
        lambda u: float(stats.beta.ppf(u + cred_mass, a, b) - stats.beta.ppf(u, a, b)),
        bounds=(0.0, tail_mass),
        method="bounded",
        options={"xatol": 1e-8},
    )
    u_opt = float(res.x)
    return float(stats.beta.ppf(u_opt, a, b)), float(stats.beta.ppf(u_opt + cred_mass, a, b))


def phi_ci(f00: float, f01: float, f10: float, f11: float, ci_level: float = 0.95) -> tuple[float, float, float]:
    """Phi coefficient and asymptotic CI matching R `statpsych::ci.phi` used in `LSeffectSizes.R`."""
    n = f00 + f01 + f10 + f11
    if n <= 0:
        return math.nan, math.nan, math.nan
    p00, p01, p10, p11 = f00 / n, f01 / n, f10 / n, f11 / n
    p0x = p00 + p01
    p1x = p10 + p11
    px0 = p00 + p10
    px1 = p01 + p11
    denom = math.sqrt(max(p1x * p0x * px1 * px0, 0.0))
    if denom <= 0.0:
        return math.nan, math.nan, math.nan
    phi = (p11 * p00 - p10 * p01) / denom
    v1 = 1.0 - phi**2
    v2 = phi + 0.5 * (phi**3)
    v3 = (p0x - p1x) * (px0 - px1) / denom
    v4 = 0.75 * (phi**2) * (((p0x - p1x) ** 2) / (p0x * p1x) + ((px0 - px1) ** 2) / (px0 * px1))
    se = math.sqrt(max(0.0, (v1 + v2 * v3 + v4) / n))
    z = float(stats.norm.ppf(1.0 - (1.0 - ci_level) / 2.0))
    return phi, max(-1.0, phi - z * se), min(1.0, phi + z * se)


def stacked_dotplot_coords(
    values: np.ndarray,
    *,
    n_bins: int = 30,
    row_ids: np.ndarray | None = None,
) -> pl.DataFrame:
    """Bin `values` and compute stacked integer y-positions for theme-free Altair dotplots."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return pl.DataFrame({"x": [], "y": [], "idx": []})

    lo, hi = float(np.min(arr)), float(np.max(arr))
    if lo == hi:
        edges = np.array([lo - 0.5, hi + 0.5], dtype=np.float64)
        bin_idx = np.zeros(n, dtype=np.int64)
        centers = np.array([lo], dtype=np.float64)
    else:
        eff_bins = max(5, min(60, n_bins))
        edges = np.linspace(lo, hi, eff_bins + 1)
        bin_idx = np.clip(np.digitize(arr, edges[:-1], right=False) - 1, 0, eff_bins - 1)
        centers = 0.5 * (edges[:-1] + edges[1:])

    order = np.argsort(arr, kind="mergesort")
    counts: dict[int, int] = {}
    rows: list[dict[str, Any]] = []
    for orig_i in order.tolist():
        b = int(bin_idx[orig_i])
        counts[b] = counts.get(b, 0) + 1
        rec: dict[str, Any] = {
            "x": float(centers[b]),
            "raw_x": float(arr[orig_i]),
            "y": counts[b],
            "idx": int(orig_i),
        }
        if row_ids is not None:
            rec["_row_id"] = int(row_ids[orig_i])
        rows.append(rec)
    return pl.DataFrame(rows)


def pretty_axis_limits(lo: float, hi: float, pad_frac: float = 0.05) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [-3.0, 3.0]
    if lo == hi:
        pad = abs(lo) * 0.25 if lo != 0.0 else 1.0
        return [lo - pad, hi + pad]
    span = hi - lo
    return [lo - span * pad_frac, hi + span * pad_frac]


# ── Theme-Free Vega-Lite v6 Plot Builders ────────────────────────────────────


def _gaussian_kde_nrd0(arr: np.ndarray, n_grid: int = 200, *, x_min: float | None = None, x_max: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Gaussian KDE using Silverman's `bw.nrd0` bandwidth (matching R `stats::density`)."""
    vals = np.asarray(arr, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    sd = float(np.std(vals, ddof=1))
    q75, q25 = np.percentile(vals, [75.0, 25.0])
    iqr = float(q75 - q25)
    lo_spread = min(sd, iqr / 1.34) if (iqr > 0.0 and sd > 0.0) else (sd or (iqr / 1.34) or 1.0)
    bw = max(0.9 * lo_spread * (n ** (-0.2)), 1e-6)

    lo_v = float(np.min(vals)) - 3.0 * bw
    hi_v = float(np.max(vals)) + 3.0 * bw
    if x_min is not None and math.isfinite(x_min):
        lo_v = min(lo_v, float(x_min))
    if x_max is not None and math.isfinite(x_max):
        hi_v = max(hi_v, float(x_max))
    grid = np.linspace(lo_v, hi_v, max(16, int(n_grid)))

    if n <= 4000:
        diff = (grid[:, None] - vals[None, :]) / bw
        dens = np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))
        return grid, dens

    # Fast histogram-binned Gaussian convolution for very large n
    n_fine = 512
    fine_edges = np.linspace(lo_v, hi_v, n_fine + 1)
    fine_mids = 0.5 * (fine_edges[:-1] + fine_edges[1:])
    weights, _ = np.histogram(vals, bins=fine_edges)
    weights = weights.astype(np.float64) / float(n)
    diff = (grid[:, None] - fine_mids[None, :]) / bw
    dens = (np.exp(-0.5 * diff * diff) @ weights) / (bw * math.sqrt(2.0 * math.pi))
    return grid, dens


def _normalize_vlines(
    vlines: Sequence[Any] | None,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Normalize vline entries into `{x, series, label, tag}` dicts plus ordered series domain."""
    if not vlines:
        return [], [], False
    rows: list[dict[str, Any]] = []
    series_order: list[str] = []
    has_tags = False
    for item in vlines:
        if isinstance(item, dict):
            vx = float(item["x"])
            if not math.isfinite(vx):
                continue
            series = str(item.get("series", item.get("label", "")))
            label = str(item.get("label", series))
            tag = str(item.get("tag", ""))
        elif len(item) >= 4:
            vx = float(item[0])
            if not math.isfinite(vx):
                continue
            series = str(item[1])
            tag = str(item[2])
            label = str(item[3])
        else:
            vx = float(item[0])
            if not math.isfinite(vx):
                continue
            series = str(item[1])
            label = series
            tag = ""
        if tag:
            has_tags = True
        if series not in series_order:
            series_order.append(series)
        rows.append({"x": vx, "series": series, "label": label, "tag": tag})
    return rows, series_order, has_tags


def _discrete_palette_scale(color_palette: str | None, domain: Sequence[str]) -> Any:
    if not color_palette:
        return alt.Undefined
    p_key = str(color_palette).strip().lower()
    if p_key == "colorblind2":
        p_key = "colorblindalt"
    pal = jg.resolve_palette(p_key)
    if not pal:
        return alt.Undefined
    dom = [str(x) for x in domain]
    rng = [pal[i % len(pal)] for i in range(max(1, len(dom)))]
    return alt.Scale(domain=dom, range=rng)


def prebinned_histogram_chart(
    values: np.ndarray,
    *,
    x_label: str = "Value",
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
    density: bool = False,
    show_density_curve: bool = False,
    show_rugs: bool = False,
    vlines: Sequence[Any] | None = None,
    color_palette: str | None = None,
    width: int = 440,
    height: int = 300,
) -> alt.LayerChart | alt.Chart:
    """Build a theme-free pre-binned histogram with optional KDE density curve, rug ticks, and reference lines."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        raise ValueError("Cannot build histogram from empty values")

    edges, _ = histogram_bin_edges(arr, bin_width_type=bin_width_type, manual_bins=manual_bins)
    counts, _ = np.histogram(arr, bins=edges)
    widths = np.maximum(np.diff(edges), 1e-12)
    densities = counts / (len(arr) * widths)

    y_vals = densities.tolist() if density else counts.astype(int).tolist()
    y_title = "Density" if density else "Count"
    max_y = max((float(v) for v in y_vals), default=1.0)

    kde_grid = np.empty(0, dtype=np.float64)
    kde_y = np.empty(0, dtype=np.float64)
    if show_density_curve and density and len(arr) >= 2 and float(np.ptp(arr)) > 0.0:
        kde_grid, kde_y = _gaussian_kde_nrd0(
            arr, n_grid=200, x_min=float(edges[0]), x_max=float(edges[-1])
        )
        if len(kde_y) > 0:
            max_y = max(max_y, float(np.max(kde_y)))

    v_rows, series_order, has_tags = _normalize_vlines(vlines)
    max_y = max(max_y, 1e-6)
    y_top = max_y * (1.16 if has_tags else (1.08 if len(kde_y) > 0 else 1.05))
    y_scale = alt.Scale(domain=[0.0, y_top])

    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "y": y_vals,
            "count": counts.astype(int).tolist(),
        }
    )

    bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.78, strokeWidth=0.6, clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_label),
            x2="bin_end:Q",
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("y:Q", format=".4f" if density else "d", title=y_title),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]

    if len(kde_grid) > 1:
        kde_df = pl.DataFrame({"x": kde_grid.tolist(), "y": kde_y.tolist()})
        layers.append(
            alt.Chart(kde_df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title="Density"),
                ],
            )
        )

    if show_rugs:
        rug_vals = arr
        if len(rug_vals) > 2000:
            rng = np.random.default_rng(42)
            rug_vals = rng.choice(rug_vals, size=2000, replace=False)
        rug_df = pl.DataFrame({"x": rug_vals.tolist(), "y": [0.0] * len(rug_vals)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(thickness=1.2, size=8, opacity=0.6, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
            )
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
                pl.lit(max_y * 1.04).alias("y1"),
            )
            layers.append(
                alt.Chart(v_rule_df)
                .mark_rule(strokeWidth=2.0, strokeDash=[5, 3], clip=True)
                .encode(
                    x=alt.X("x:Q", title=x_label),
                    y=alt.Y("y0:Q", title=y_title, scale=y_scale),
                    y2="y1:Q",
                    color=color_enc,
                    tooltip=[
                        alt.Tooltip("label:N", title="Statistic"),
                        alt.Tooltip("x:Q", format=".3f", title="Value"),
                    ],
                )
            )
            tag_df = v_df.filter(pl.col("tag") != "").with_columns(
                pl.lit(max_y * 1.06).alias("y_lbl")
            )
            if tag_df.height > 0:
                layers.append(
                    alt.Chart(tag_df)
                    .mark_text(align="center", baseline="bottom", fontSize=9.5, fontWeight="bold")
                    .encode(
                        x=alt.X("x:Q", title=x_label),
                        y=alt.Y("y_lbl:Q", title=y_title, scale=y_scale),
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
        return bars.properties(width=width, height=height)
    chart = alt.layer(*layers).properties(width=width, height=height)
    if v_rows:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


__all__ = [
    "ad_norm_test",
    "beta_hpd",
    "cvm_norm_test",
    "display_label",
    "extract_numeric_column",
    "histogram_bin_edges",
    "lilliefors_test",
    "noncentral_t_ci_for_d",
    "phi_ci",
    "prebinned_histogram_chart",
    "pretty_axis_limits",
    "promote_radio_names",
    "r_quantile",
    "shapiro_francia_test",
    "shapiro_wilk_test",
    "stacked_dotplot_coords",
]

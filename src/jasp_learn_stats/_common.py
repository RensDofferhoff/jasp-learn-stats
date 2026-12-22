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
    noncentral_t_ci_for_d as _jasp_noncentral_t_ci_for_d,
    r_quantile,
    shapiro_francia as shapiro_francia_test,
    shapiro_wilk_safe as shapiro_wilk_test,
)


# ── QML Envelope & Option Coercion ───────────────────────────────────────────


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML `{value, types}` or `{value, optionKey}` payloads."""
    if isinstance(val, dict) and "value" in val and ("types" in val or "optionKey" in val):
        return val["value"]
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, list):
        return str(unwrap_qml(v[0])) if v else ""
    return str(v)


def normalize_ci_level(val: Any) -> Any:
    """Normalize CI level in `(0, 1)` (accepting 1..100 percentages from QML)."""
    v = unwrap_qml(val)
    if isinstance(v, (int, float)) and 1.0 < float(v) < 100.0:
        return float(v) / 100.0
    return v


def normalize_percent_prob(val: Any) -> Any:
    """Normalize PercentField values (`[0, 1]` Qt decimals kept intact; `(1, 100]` scaled by `/ 100`).

    Contract: Qt QML `PercentField` transmits `[0.0, 1.0]` floats (`0.01` = 1%, `1.0` = 100%).
    Values strictly above `1.0` up to `100.0` (e.g. raw integer `5` or `50`) are divided by `100.0`.
    """
    v = unwrap_qml(val)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 1.0 < float(v) <= 100.0:
        return float(v) / 100.0
    return v


def coerce_int_seed(val: Any, default: int = 1) -> int:
    """Coerce float/int/str seed inputs safely to a non-negative integer seed."""
    v = unwrap_qml(val)
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
        if not math.isfinite(f):
            return default
        return abs(int(round(f)))
    except (TypeError, ValueError):
        return default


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
    series_num = df.get_column(col).cast(pl.Float64, strict=False)
    rids_raw = df.get_column("__row_id").cast(pl.Int64).to_numpy()
    vals_raw = series_num.to_numpy()
    mask = np.isfinite(vals_raw)
    return vals_raw[mask].astype(np.float64), rids_raw[mask].astype(np.int64), label


# ── R-Parity Mathematical & Statistical Helpers ──────────────────────────────
# `r_quantile`, `shapiro_wilk_test`, and `shapiro_francia_test` are imported from
# `jasp_stats`; `histogram_bin_edges` is imported from `jasp_graphs`.


def lilliefors_test(x: np.ndarray) -> tuple[float, float]:
    """Lilliefors (Kolmogorov-Smirnov) test for normality matching R `nortest::lillie.test`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return math.nan, math.nan
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return math.nan, math.nan

    z = np.sort((arr - float(np.mean(arr))) / sd)
    p = stats.norm.cdf(z)
    d_plus = float(np.max(np.arange(1, n + 1, dtype=np.float64) / n - p))
    d_minus = float(np.max(p - np.arange(0, n, dtype=np.float64) / n))
    d_stat = max(d_plus, d_minus)

    if n > 100:
        kd = d_stat * ((n / 100.0) ** 0.49)
        nd = 100.0
    else:
        kd = d_stat
        nd = float(n)

    pval = math.exp(
        -7.01256 * (kd**2) * (nd + 2.78019)
        + 2.99587 * kd * math.sqrt(nd + 2.78019)
        - 0.122119
        + 0.974598 / math.sqrt(nd)
        + 1.67997 / nd
    )
    if pval > 0.1:
        kk = (math.sqrt(n) - 0.01 + 0.85 / math.sqrt(n)) * d_stat
        if kk <= 0.302:
            pval = 1.0
        elif kk <= 0.5:
            pval = 2.76773 - 19.828315 * kk + 80.709644 * (kk**2) - 138.55152 * (kk**3) + 81.218052 * (kk**4)
        elif kk <= 0.9:
            pval = -4.901232 + 40.662806 * kk - 97.490286 * (kk**2) + 94.029866 * (kk**3) - 32.355711 * (kk**4)
        elif kk <= 1.31:
            pval = 6.198765 - 19.558097 * kk + 23.186922 * (kk**2) - 12.234627 * (kk**3) + 2.423045 * (kk**4)
        else:
            pval = 0.0
    return d_stat, float(max(0.0, min(1.0, pval)))


def _ad_inf(z: float) -> float:
    """Asymptotic Anderson-Darling CDF (Marsaglia & Marsaglia, 2004, `adinf`)."""
    if not math.isfinite(z) or z <= 0.0:
        return 0.0
    if z >= 100.0:
        return 1.0
    if z < 2.0:
        return math.exp(-1.2337141 / z) / math.sqrt(z) * (
            2.00012 + (0.247105 - (0.0649821 - (0.0347962 - (0.0116720 - 0.00168691 * z) * z) * z) * z) * z
        )
    return math.exp(-math.exp(1.0776 - (2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * z) * z) * z) * z) * z))


def _ad_errfix(n: int, x: float) -> float:
    """Finite-sample Anderson-Darling CDF correction (Marsaglia & Marsaglia, 2004, `errfix`)."""
    c = 0.01265 + 0.1757 / n
    if x >= 0.8:
        return x + (-130.2137 + (745.2337 - (1705.091 - (1950.646 - (1116.360 - 255.7844 * x) * x) * x) * x) * x) / n
    if x < c:
        t = x / c
        t = math.sqrt(max(0.0, t)) * (1.0 - t) * (49.0 * t - 102.0)
        return x + t * (0.0037 / (n * n) + 0.00078 / n + 0.00006) / n
    t = (x - c) / (0.8 - c)
    t = -0.00022633 + (6.54034 - (14.6538 - (14.458 - (8.259 - 1.91864 * t) * t) * t) * t) * t
    return x + t * (0.04213 + 0.01365 / n) / n


def _simple_cvm_unif_test(u_arr: np.ndarray) -> tuple[float, float]:
    res = stats.cramervonmises(u_arr, "uniform")
    pval = float(res.pvalue)
    if pval < 2e-10:
        pval = 0.0
    elif 1.0 - pval < 2e-10:
        pval = 1.0
    return float(res.statistic), float(max(0.0, min(1.0, pval)))


def _simple_ad_norm_test(z_arr: np.ndarray) -> tuple[float, float]:
    n_g = len(z_arr)
    z_sorted = np.sort(z_arr)
    logp1 = stats.norm.logcdf(z_sorted)
    logp2 = stats.norm.logsf(z_sorted)
    h = (2.0 * np.arange(1, n_g + 1, dtype=np.float64) - 1.0) * (logp1 + logp2[::-1])
    a2 = float(-n_g - float(np.mean(h)))
    cdf = _ad_errfix(n_g, _ad_inf(a2))
    return a2, float(max(0.0, min(1.0, 1.0 - cdf)))


def _braun_split_groups(n: int) -> tuple[int, np.ndarray]:
    m = int(round(math.sqrt(n)))
    rng = np.random.default_rng(1)
    groups = rng.permutation(np.arange(n, dtype=np.int64) % m)
    return m, groups


def cvm_norm_test(x: np.ndarray, *, mu_est: float | None = None, sd_est: float | None = None) -> tuple[float, float]:
    """Cramer-von Mises normality test matching R `nortest::cvm.test` (`n > 7`) and `goftest::cvm.test` (`n <= 7`)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return math.nan, math.nan
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return math.nan, math.nan

    if n <= 7:
        loc = mu_est if mu_est is not None else float(np.mean(arr))
        scale = sd_est if (sd_est is not None and math.isfinite(sd_est) and sd_est > 0.0) else sd
        u_raw = stats.norm.cdf(arr, loc=loc, scale=scale)
        if n <= 4:
            return _simple_cvm_unif_test(u_raw)
        m, groups = _braun_split_groups(n)
        sub_stats: list[float] = []
        sub_pvals: list[float] = []
        for g in range(m):
            sg, pg = _simple_cvm_unif_test(u_raw[groups == g])
            sub_stats.append(sg)
            sub_pvals.append(pg)
        p_comb = 1.0 - (1.0 - min(sub_pvals)) ** m
        return float(max(sub_stats)), float(max(0.0, min(1.0, p_comb)))

    z = np.sort((arr - float(np.mean(arr))) / sd)
    p = stats.norm.cdf(z)
    w = 1.0 / (12.0 * n) + float(np.sum((p - (2.0 * np.arange(1, n + 1, dtype=np.float64) - 1.0) / (2.0 * n)) ** 2))
    ww = (1.0 + 0.5 / n) * w
    if ww < 0.0275:
        pval = 1.0 - math.exp(-13.953 + 775.5 * ww - 12542.61 * (ww**2))
    elif ww < 0.051:
        pval = 1.0 - math.exp(-5.903 + 179.546 * ww - 1515.29 * (ww**2))
    elif ww < 0.092:
        pval = math.exp(0.886 - 31.62 * ww + 10.897 * (ww**2))
    elif ww < 1.1:
        pval = math.exp(1.111 - 34.242 * ww + 12.832 * (ww**2))
    else:
        pval = 7.37e-10
    return float(w), float(max(0.0, min(1.0, pval)))


def ad_norm_test(x: np.ndarray, *, mu_est: float | None = None, sd_est: float | None = None) -> tuple[float, float]:
    """Anderson-Darling normality test matching R `nortest::ad.test` (`n > 7`) and `goftest::ad.test` (`n <= 7`)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return math.nan, math.nan
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return math.nan, math.nan

    if n <= 7:
        loc = mu_est if mu_est is not None else float(np.mean(arr))
        scale = sd_est if (sd_est is not None and math.isfinite(sd_est) and sd_est > 0.0) else sd
        z_raw = (arr - loc) / scale
        if n <= 4:
            return _simple_ad_norm_test(z_raw)
        m, groups = _braun_split_groups(n)
        sub_stats: list[float] = []
        sub_pvals: list[float] = []
        for g in range(m):
            sg, pg = _simple_ad_norm_test(z_raw[groups == g])
            sub_stats.append(sg)
            sub_pvals.append(pg)
        p_comb = 1.0 - (1.0 - min(sub_pvals)) ** m
        return float(max(sub_stats)), float(max(0.0, min(1.0, p_comb)))

    z = np.sort((arr - float(np.mean(arr))) / sd)
    logp1 = stats.norm.logcdf(z)
    logp2 = stats.norm.logsf(z)
    h = (2.0 * np.arange(1, n + 1, dtype=np.float64) - 1.0) * (logp1 + logp2[::-1])
    a2 = -n - float(np.mean(h))
    aa = (1.0 + 0.75 / n + 2.25 / (n**2)) * a2
    if aa < 0.2:
        pval = 1.0 - math.exp(-13.436 + 101.14 * aa - 223.73 * (aa**2))
    elif aa < 0.34:
        pval = 1.0 - math.exp(-8.318 + 42.796 * aa - 59.938 * (aa**2))
    elif aa < 0.6:
        pval = math.exp(0.9177 - 4.279 * aa - 1.38 * (aa**2))
    elif aa < 10.0:
        pval = math.exp(1.2937 - 5.709 * aa + 0.0186 * (aa**2))
    else:
        pval = 3.7e-24
    return float(a2), float(max(0.0, min(1.0, pval)))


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


def prebinned_histogram_chart(
    values: np.ndarray,
    *,
    x_label: str = "Value",
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
    density: bool = False,
    show_rugs: bool = False,
    vlines: Sequence[tuple[float, str]] | None = None,
    width: int = 440,
    height: int = 300,
) -> alt.LayerChart | alt.Chart:
    """Build a theme-free pre-binned histogram with optional rug ticks and vertical reference lines."""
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
        .mark_bar(opacity=0.78, strokeWidth=0.6)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_label),
            x2="bin_end:Q",
            y=alt.Y("y:Q", title=y_title),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("y:Q", format=".4f" if density else "d", title=y_title),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]

    if show_rugs:
        rug_vals = arr
        if len(rug_vals) > 2000:
            rng = np.random.default_rng(42)
            rug_vals = rng.choice(rug_vals, size=2000, replace=False)
        rug_df = pl.DataFrame({"x": rug_vals.tolist(), "y": [0.0] * len(rug_vals)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(thickness=1.2, size=8, opacity=0.6)
            .encode(
                x=alt.X("x:Q", title=x_label),
                y=alt.Y("y:Q", title=y_title),
            )
        )

    if vlines:
        v_df = pl.DataFrame(
            [{"x": float(vx), "label": str(vl)} for vx, vl in vlines if math.isfinite(vx)]
        )
        if v_df.height > 0:
            layers.append(
                alt.Chart(v_df)
                .mark_rule(strokeWidth=2.0, strokeDash=[5, 3])
                .encode(
                    x=alt.X("x:Q", title=x_label),
                    color=alt.Color("label:N", title="Summary", legend=alt.Legend(title="Summary")),
                    tooltip=[
                        alt.Tooltip("label:N", title="Statistic"),
                        alt.Tooltip("x:Q", format=".3f", title="Value"),
                    ],
                )
            )

    if len(layers) == 1:
        return bars.properties(width=width, height=height)
    chart = alt.layer(*layers).properties(width=width, height=height)
    if vlines:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart


__all__ = [
    "ad_norm_test",
    "beta_hpd",
    "coerce_int_seed",
    "coerce_single_str",
    "coerce_str_list",
    "cvm_norm_test",
    "display_label",
    "extract_numeric_column",
    "histogram_bin_edges",
    "lilliefors_test",
    "noncentral_t_ci_for_d",
    "normalize_ci_level",
    "normalize_percent_prob",
    "phi_ci",
    "prebinned_histogram_chart",
    "pretty_axis_limits",
    "promote_radio_names",
    "r_quantile",
    "shapiro_francia_test",
    "shapiro_wilk_test",
    "stacked_dotplot_coords",
    "unwrap_qml",
]

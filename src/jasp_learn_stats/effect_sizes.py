"""Effect Sizes demonstration and simulation (`LSeffectSizes`: delta, rho, phi)."""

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
    coerce_int_seed,
    histogram_bin_edges,
    noncentral_t_ci_for_d,
    normalize_percent_prob,
    phi_ci,
    unwrap_qml,
)


class LSEffectSizesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    effect_size: Literal["delta", "rho", "phi"] = Field(
        default="delta", alias="effectSize"
    )

    # Cohen's delta
    effect_size_value_delta: float = Field(default=0.5, alias="effectSizeValueDelta")
    mu_c: float = Field(default=0.0, alias="muC")
    mu_e: float = Field(default=0.0, alias="muE")
    sigma: float = Field(default=1.0, gt=0.0)

    # Pearson's rho
    effect_size_value_rho: float = Field(
        default=0.5, ge=-1.0, le=1.0, alias="effectSizeValueRho"
    )
    mu1: float = 0.0
    mu2: float = 0.0
    sigma1: float = Field(default=1.0, gt=0.0)
    sigma2: float = Field(default=1.0, gt=0.0)

    # Contingency phi
    effect_size_value_phi: float = Field(
        default=0.5, ge=-1.0, le=1.0, alias="effectSizeValuePhi"
    )
    p_x: float = Field(default=0.5, gt=0.0, lt=1.0, alias="pX")
    p_y: float = Field(default=0.5, gt=0.0, lt=1.0, alias="pY")
    p_x1_y1: float = Field(default=0.25, ge=0.0, alias="pX1Y1")
    p_x1_y0: float = Field(default=0.25, ge=0.0, alias="pX1Y0")
    p_x0_y1: float = Field(default=0.25, ge=0.0, alias="pX0Y1")
    p_x0_y0: float = Field(default=0.25, ge=0.0, alias="pX0Y0")

    explanatory_texts: bool = Field(default=False, alias="explanatoryTexts")
    simulate_data: bool = Field(default=False, alias="simulateData")
    simulate_data_n: int = Field(default=100, ge=0, le=100_000, alias="simulateDataN")

    # Additional statistics
    delta_cohens_u3: bool = Field(default=False, alias="deltaCohensU3")
    delta_overlap: bool = Field(default=False, alias="deltaOverlap")
    delta_prob_super: bool = Field(
        default=False, alias="deltaProbabilityOfSuperiority"
    )
    delta_nnt: bool = Field(default=False, alias="deltaNumberNeededToTreat")
    event_rate: float = Field(default=0.5, ge=0.0, le=1.0, alias="eventRate")

    rho_shared_variance: bool = Field(default=False, alias="rhoSharedVariance")

    phi_or: bool = Field(default=False, alias="phiOR")
    phi_rr: bool = Field(default=False, alias="phiRR")
    phi_rd: bool = Field(default=False, alias="phiRD")

    # Plot options
    plot_combine: bool = Field(default=False, alias="plotCombine")
    plot_delta_raincloud: bool = Field(default=False, alias="plotDeltaRaincloud")
    plot_rho_regression: bool = Field(default=False, alias="plotRhoRegression")
    plot_phi_mosaic: bool = Field(default=False, alias="plotPhiMosaic")
    plot_phi_proportions: bool = Field(default=False, alias="plotPhiProportions")

    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    input_population: bool = Field(default=False, alias="inputPopulation")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        for k in ("eventRate", "event_rate"):
            if k in out:
                out[k] = normalize_percent_prob(out[k])
        return out

    @field_validator("seed", mode="before")
    @classmethod
    def _v_seed(cls, v: Any) -> int:
        return coerce_int_seed(v, default=1)


# ── Cached Simulation Steps ──────────────────────────────────────────────────


def _simulate_delta_impl(
    mu_c: float,
    delta: float,
    sigma: float,
    n: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    x_ctrl = rng.normal(mu_c, sigma, size=n)
    x_exp = rng.normal(mu_c + delta * sigma, sigma, size=n)

    m_c, m_e = float(np.mean(x_ctrl)), float(np.mean(x_exp))
    v_c, v_e = float(np.var(x_ctrl, ddof=1)), float(np.var(x_exp, ddof=1))
    sp = math.sqrt(max(0.5 * (v_c + v_e), 1e-18))
    scale_factor = math.sqrt(2.0 / float(n))
    d_sim = (m_e - m_c) / sp
    t_stat = d_sim / scale_factor
    d_lo, d_hi = noncentral_t_ci_for_d(t_stat, float(2 * n - 2), scale_factor, 0.95)
    return {
        "x_ctrl": x_ctrl,
        "x_exp": x_exp,
        "d_sim": d_sim,
        "d_lo": d_lo,
        "d_hi": d_hi,
    }


@jasp.step(cache="always")
def _step_simulate_delta(
    mu_c: float,
    delta: float,
    sigma: float,
    n: int,
    seed: int,
) -> dict[str, Any]:
    return _simulate_delta_impl(mu_c, delta, sigma, n, seed)


def _simulate_rho_impl(
    mu1: float,
    mu2: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    n: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cov = np.array(
        [
            [sigma1**2, sigma1 * sigma2 * rho],
            [sigma1 * sigma2 * rho, sigma2**2],
        ],
        dtype=np.float64,
    )
    pts = rng.multivariate_normal([mu1, mu2], cov, size=n)
    x, y = pts[:, 0], pts[:, 1]
    if float(np.std(x, ddof=1)) <= 0.0 or float(np.std(y, ddof=1)) <= 0.0:
        r_sim = math.nan
        r_lo, r_hi = math.nan, math.nan
    else:
        r_sim = float(stats.pearsonr(x, y).statistic)
        if abs(r_sim) >= 1.0 - 1e-15 or n <= 3:
            r_lo, r_hi = r_sim, r_sim
        else:
            z_r = math.atanh(r_sim)
            se_z = 1.0 / math.sqrt(float(n - 3))
            z_crit = float(stats.norm.ppf(0.975))
            r_lo = math.tanh(z_r - z_crit * se_z)
            r_hi = math.tanh(z_r + z_crit * se_z)
    return {"x": x, "y": y, "r_sim": r_sim, "r_lo": r_lo, "r_hi": r_hi}


@jasp.step(cache="always")
def _step_simulate_rho(
    mu1: float,
    mu2: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    n: int,
    seed: int,
) -> dict[str, Any]:
    return _simulate_rho_impl(mu1, mu2, sigma1, sigma2, rho, n, seed)


def _simulate_phi_impl(
    a_prob: float,
    b_prob: float,
    c_prob: float,
    d_prob: float,
    n: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    probs = np.array([a_prob, b_prob, c_prob, d_prob], dtype=np.float64)
    probs = np.maximum(probs, 0.0)
    probs = probs / float(np.sum(probs))
    counts = rng.multinomial(n, probs)
    ca, cb, cc, cd = [int(v) for v in counts.tolist()]
    n_tot = float(n)
    px_hat = (ca + cb) / n_tot
    py_hat = (ca + cc) / n_tot
    z_crit = float(stats.norm.ppf(0.975))

    px_se = math.sqrt(max(0.0, px_hat * (1.0 - px_hat) / n_tot))
    py_se = math.sqrt(max(0.0, py_hat * (1.0 - py_hat) / n_tot))
    px_ci = (max(0.0, px_hat - z_crit * px_se), min(1.0, px_hat + z_crit * px_se))
    py_ci = (max(0.0, py_hat - z_crit * py_se), min(1.0, py_hat + z_crit * py_se))

    # Layout in statpsych::ci.phi: f00=A, f01=B, f10=C, f11=D
    phi_hat, phi_lo, phi_hi = phi_ci(float(ca), float(cb), float(cc), float(cd), ci_level=0.95)

    # metafor::escalc OR, RR, RD with Haldane (+0.5) only when a cell is 0
    fa, fb, fc, fd = float(ca), float(cb), float(cc), float(cd)
    if min(ca, cb, cc, cd) == 0:
        fa_l, fb_l, fc_l, fd_l = fa + 0.5, fb + 0.5, fc + 0.5, fd + 0.5
    else:
        fa_l, fb_l, fc_l, fd_l = fa, fb, fc, fd

    log_or = math.log((fa_l * fd_l) / (fb_l * fc_l))
    se_or = math.sqrt(1.0 / fa_l + 1.0 / fb_l + 1.0 / fc_l + 1.0 / fd_l)
    or_est = math.exp(log_or)
    or_ci = (math.exp(log_or - z_crit * se_or), math.exp(log_or + z_crit * se_or))

    log_rr = math.log((fa_l / (fa_l + fb_l)) / (fc_l / (fc_l + fd_l)))
    se_rr = math.sqrt(1.0 / fa_l - 1.0 / (fa_l + fb_l) + 1.0 / fc_l - 1.0 / (fc_l + fd_l))
    rr_est = math.exp(log_rr)
    rr_ci = (math.exp(log_rr - z_crit * se_rr), math.exp(log_rr + z_crit * se_rr))

    p1 = fa_l / (fa_l + fb_l)
    p2 = fc_l / (fc_l + fd_l)
    rd_est = p1 - p2
    rd_se = math.sqrt(
        (fa_l * fb_l) / ((fa_l + fb_l) ** 3) + (fc_l * fd_l) / ((fc_l + fd_l) ** 3)
    )
    rd_ci = (rd_est - z_crit * rd_se, rd_est + z_crit * rd_se)

    return {
        "counts": {"A": ca, "B": cb, "C": cc, "D": cd},
        "props": {"A": ca / n_tot, "B": cb / n_tot, "C": cc / n_tot, "D": cd / n_tot},
        "px_hat": px_hat,
        "px_ci": px_ci,
        "py_hat": py_hat,
        "py_ci": py_ci,
        "phi_hat": phi_hat,
        "phi_ci": (phi_lo, phi_hi),
        "or": (or_est, or_ci[0], or_ci[1]),
        "rr": (rr_est, rr_ci[0], rr_ci[1]),
        "rd": (rd_est, rd_ci[0], rd_ci[1]),
    }


@jasp.step(cache="always")
def _step_simulate_phi(
    a_prob: float,
    b_prob: float,
    c_prob: float,
    d_prob: float,
    n: int,
    seed: int,
) -> dict[str, Any]:
    return _simulate_phi_impl(a_prob, b_prob, c_prob, d_prob, n, seed)


# ── Delta Helpers & Plots ────────────────────────────────────────────────────


def _nnt(delta: float, event_rate: float) -> float:
    if delta < 0.0 or event_rate <= 0.0 or event_rate >= 1.0:
        return math.inf
    denom = float(stats.norm.cdf(delta + stats.norm.ppf(event_rate))) - event_rate
    if abs(denom) < 1e-12:
        return math.inf
    return 1.0 / denom


def _delta_population_layers(
    delta: float,
    mu_c: float,
    sigma: float,
    *,
    x_dom: list[float],
) -> tuple[list[alt.Chart], float]:
    mu_e = mu_c + delta * sigma
    xs = np.linspace(x_dom[0], x_dom[1], 220)
    y_c = stats.norm.pdf(xs, loc=mu_c, scale=sigma)
    y_e = stats.norm.pdf(xs, loc=mu_e, scale=sigma)
    max_y = max(float(np.max(y_c)), float(np.max(y_e)), 1e-6)

    rows = []
    for xv, yv in zip(xs.tolist(), y_c.tolist()):
        rows.append({"x": xv, "y": yv, "Group": "Control"})
    for xv, yv in zip(xs.tolist(), y_e.tolist()):
        rows.append({"x": xv, "y": yv, "Group": "Experimental"})
    df = pl.DataFrame(rows)

    areas = (
        alt.Chart(df)
        .mark_area(opacity=0.22)
        .encode(
            x=alt.X("x:Q", title="X", scale=alt.Scale(domain=x_dom)),
            y=alt.Y("y:Q", title="Density"),
            color=alt.Color("Group:N", title="Group", legend=alt.Legend(title="Group")),
        )
    )
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("x:Q", title="X", scale=alt.Scale(domain=x_dom)),
            y=alt.Y("y:Q", title="Density"),
            color=alt.Color("Group:N", title="Group", legend=alt.Legend(title="Group")),
            tooltip=[
                alt.Tooltip("Group:N", title="Group"),
                alt.Tooltip("x:Q", format=".3f", title="X"),
                alt.Tooltip("y:Q", format=".4f", title="Density"),
            ],
        )
    )
    means_df = pl.DataFrame({"x": [mu_c, mu_e], "Group": ["Control", "Experimental"]})
    rules = (
        alt.Chart(means_df)
        .mark_rule(strokeDash=[5, 3], strokeWidth=1.4)
        .encode(
            x=alt.X("x:Q", title="X"),
            color=alt.Color("Group:N", title="Group", legend=alt.Legend(title="Group")),
        )
    )
    return [areas, lines, rules], max_y


def _delta_simulation_hist_layer(
    x_ctrl: np.ndarray,
    x_exp: np.ndarray,
    *,
    x_dom: list[float] | None = None,
    density: bool = False,
) -> alt.Chart:
    all_x = np.concatenate([x_ctrl, x_exp])
    edges, _ = histogram_bin_edges(all_x, bin_width_type="sturges")
    if x_dom is None:
        x_dom = [float(edges[0]), float(edges[-1])]
    widths = np.maximum(np.diff(edges), 1e-12)
    rows: list[dict[str, Any]] = []
    for grp, arr in (("Control", x_ctrl), ("Experimental", x_exp)):
        counts, _ = np.histogram(arr, bins=edges)
        vals = counts / (len(arr) * widths) if density else counts.astype(float)
        for i in range(len(counts)):
            rows.append(
                {
                    "bin_start": float(edges[i]),
                    "bin_end": float(edges[i + 1]),
                    "y": float(vals[i]),
                    "count": int(counts[i]),
                    "Group": grp,
                }
            )
    y_title = "Density" if density else "Count"
    return (
        alt.Chart(pl.DataFrame(rows))
        .mark_bar(opacity=0.45, strokeWidth=0.5)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title="X", scale=alt.Scale(domain=x_dom)),
            x2="bin_end:Q",
            y=alt.Y("y:Q", title=y_title, stack=None),
            color=alt.Color("Group:N", title="Group", legend=alt.Legend(title="Group")),
            tooltip=[
                alt.Tooltip("Group:N", title="Group"),
                alt.Tooltip("bin_start:Q", format=".2f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".2f", title="Bin End"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
    )


def _run_delta_mode(report: jasp.Report, opts: LSEffectSizesOptions) -> None:
    delta = (
        (opts.mu_e - opts.mu_c) / opts.sigma
        if opts.input_population
        else opts.effect_size_value_delta
    )
    mu_e = opts.mu_c + delta * opts.sigma

    sim: dict[str, Any] | None = None
    if opts.simulate_data:
        eff_seed = opts.seed if opts.set_seed else 1
        delta_fn = _step_simulate_delta if opts.set_seed else _simulate_delta_impl
        sim = delta_fn(opts.mu_c, delta, opts.sigma, opts.simulate_data_n, eff_seed)

    # Plots
    q_lo = min(
        float(stats.norm.ppf(0.005, loc=opts.mu_c, scale=opts.sigma)),
        float(stats.norm.ppf(0.005, loc=mu_e, scale=opts.sigma)),
    )
    q_hi = max(
        float(stats.norm.ppf(0.995, loc=opts.mu_c, scale=opts.sigma)),
        float(stats.norm.ppf(0.995, loc=mu_e, scale=opts.sigma)),
    )
    if sim is not None:
        q_lo = min(q_lo, float(np.min(sim["x_ctrl"])), float(np.min(sim["x_exp"])))
        q_hi = max(q_hi, float(np.max(sim["x_ctrl"])), float(np.max(sim["x_exp"])))
    x_dom = [q_lo, q_hi]

    if opts.plot_combine and sim is not None:
        hist_l = _delta_simulation_hist_layer(sim["x_ctrl"], sim["x_exp"], x_dom=x_dom, density=True)
        pop_layers, _ = _delta_population_layers(delta, opts.mu_c, opts.sigma, x_dom=x_dom)
        comb = (
            alt.layer(hist_l, *pop_layers)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=500, height=320)
        )
        report.plot("plots/combined", title="Population and Simulation Distribution", spec_or_chart=comb, width=500, height=320)
    else:
        pop_layers, _ = _delta_population_layers(delta, opts.mu_c, opts.sigma, x_dom=x_dom)
        pop_chart = (
            alt.layer(*pop_layers)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=500, height=300)
        )
        report.plot("plots/population", title="Population Distribution", spec_or_chart=pop_chart, width=500, height=300)
        if sim is not None:
            sim_hist = _delta_simulation_hist_layer(sim["x_ctrl"], sim["x_exp"], density=False).properties(width=500, height=300)
            report.plot("plots/simulation", title="Simulation Distribution", spec_or_chart=sim_hist, width=500, height=300)

    if sim is not None and opts.plot_delta_raincloud:
        groups = ["Control"] * len(sim["x_ctrl"]) + ["Experimental"] * len(sim["x_exp"])
        vals = np.concatenate([sim["x_ctrl"], sim["x_exp"]])
        rc = jg.raincloud(
            groups=groups,
            values=vals,
            group_label="Group",
            value_label="X",
            horizontal=False,
            selectable=False,
            width=500,
            height=300,
        )
        report.plot("plots/raincloud", title="Raincloud Plot", spec_or_chart=rc, width=500, height=300)

    # Summary Table
    rows: list[dict[str, Any]] = []
    d_sim = float(sim["d_sim"]) if sim is not None else None
    d_lo = float(sim["d_lo"]) if sim is not None else None
    d_hi = float(sim["d_hi"]) if sim is not None else None

    def _add_delta_row(label: str, pop_v: float, sim_fn: Any) -> None:
        r: dict[str, Any] = {"variable": label, "population": pop_v}
        if sim is not None and d_sim is not None and d_lo is not None and d_hi is not None:
            s_est, s_lo, s_hi = sim_fn(d_sim, d_lo, d_hi)
            r["simulation"] = s_est
            r["lower"] = s_lo
            r["upper"] = s_hi
        rows.append(r)

    _add_delta_row("Cohen's d", delta, lambda s, lo, hi: (s, lo, hi))
    if opts.delta_cohens_u3:
        _add_delta_row(
            "Cohen's U₃",
            float(stats.norm.cdf(delta)),
            lambda s, lo, hi: (
                float(stats.norm.cdf(s)),
                float(stats.norm.cdf(lo)),
                float(stats.norm.cdf(hi)),
            ),
        )
    if opts.delta_overlap:
        _add_delta_row(
            "Overlap",
            2.0 * float(stats.norm.cdf(-abs(delta) / 2.0)),
            lambda s, lo, hi: (
                2.0 * float(stats.norm.cdf(-abs(s) / 2.0)),
                2.0 * float(stats.norm.cdf(-max(abs(lo), abs(hi)) / 2.0)),
                1.0 if (lo <= 0.0 <= hi) else 2.0 * float(stats.norm.cdf(-min(abs(lo), abs(hi)) / 2.0)),
            ),
        )
    if opts.delta_prob_super:
        _add_delta_row(
            "Probability of superiority",
            float(stats.norm.cdf(delta / math.sqrt(2.0))),
            lambda s, lo, hi: (
                float(stats.norm.cdf(s / math.sqrt(2.0))),
                float(stats.norm.cdf(lo / math.sqrt(2.0))),
                float(stats.norm.cdf(hi / math.sqrt(2.0))),
            ),
        )
    if opts.delta_nnt:
        _add_delta_row(
            "Number needed to treat*",
            _nnt(delta, opts.event_rate),
            lambda s, lo, hi: (
                _nnt(s, opts.event_rate),
                _nnt(hi, opts.event_rate),
                _nnt(lo, opts.event_rate),
            ),
        )

    cols = [
        jasp.TableColumn(key="variable", label="Statistic", type="string"),
        jasp.TableColumn(key="population", label="Population", type="number"),
    ]
    if sim is not None:
        cols.extend(
            [
                jasp.TableColumn(key="simulation", label="Simulation", type="number"),
                jasp.TableColumn(key="lower", label="Lower", type="number", overtitle="95% CI"),
                jasp.TableColumn(key="upper", label="Upper", type="number", overtitle="95% CI"),
            ]
        )
    footnotes = (
        [{"id": "nnt_note", "text": f"The number needed to treat is based on a {opts.event_rate:g} event rate."}]
        if opts.delta_nnt
        else []
    )
    report.table("statistics_summary", title="Statistics Summary", columns=cols, rows=rows, footnotes=footnotes)

    if opts.explanatory_texts:
        parts = [
            f"Cohen's δ ({delta:.3f}) measures the standardized difference between two group means (Small: 0.20, Medium: 0.50, Large: 0.80)."
        ]
        if opts.delta_cohens_u3:
            parts.append("- **Cohen's U₃**: proportion of the control group surpassed by the experimental group median.")
        if opts.delta_overlap:
            parts.append("- **Overlap**: shared area under the control and experimental density curves.")
        if opts.delta_prob_super:
            parts.append("- **Probability of superiority**: probability that a random experimental observation exceeds a random control observation.")
        if opts.delta_nnt:
            parts.append("- **Number needed to treat**: experimental participants needed to observe one additional favorable outcome.")
        report.text("explanatory_text", "\n".join(parts), title="Explanatory Text")


# ── Rho Helpers & Plots ──────────────────────────────────────────────────────


def _build_rho_population_layers(
    opts: LSEffectSizesOptions,
    *,
    x_dom: list[float],
    y_dom: list[float],
) -> list[alt.Chart]:
    rho = opts.effect_size_value_rho
    layers: list[alt.Chart] = []
    if abs(rho) >= 1.0 - 1e-9:
        sign = 1.0 if rho >= 0 else -1.0
        xs = np.linspace(x_dom[0], x_dom[1], 50)
        ys = opts.mu2 + sign * (opts.sigma2 / opts.sigma1) * (xs - opts.mu1)
        df = pl.DataFrame({"x": xs.tolist(), "y": ys.tolist()})
        layers.append(
            alt.Chart(df)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("x:Q", title="X₁", scale=alt.Scale(domain=x_dom)),
                y=alt.Y("y:Q", title="X₂", scale=alt.Scale(domain=y_dom)),
            )
        )
    else:
        nx = 36
        gx = np.linspace(x_dom[0], x_dom[1], nx)
        gy = np.linspace(y_dom[0], y_dom[1], nx)
        dx = (x_dom[1] - x_dom[0]) / float(nx - 1)
        dy = (y_dom[1] - y_dom[0]) / float(nx - 1)
        cov = np.array(
            [
                [opts.sigma1**2, opts.sigma1 * opts.sigma2 * rho],
                [opts.sigma1 * opts.sigma2 * rho, opts.sigma2**2],
            ],
            dtype=np.float64,
        )
        rv = stats.multivariate_normal([opts.mu1, opts.mu2], cov)
        xx, yy = np.meshgrid(gx, gy)
        pos = np.dstack((xx, yy))
        zz = rv.pdf(pos)
        grid_rows = []
        for i in range(nx):
            for j in range(nx):
                cx = float(xx[i, j])
                cy = float(yy[i, j])
                grid_rows.append(
                    {
                        "x0": cx - 0.5 * dx,
                        "x1": cx + 0.5 * dx,
                        "y0": cy - 0.5 * dy,
                        "y1": cy + 0.5 * dy,
                        "density": float(zz[i, j]),
                    }
                )
        layers.append(
            alt.Chart(pl.DataFrame(grid_rows))
            .mark_rect(opacity=0.75)
            .encode(
                x=alt.X("x0:Q", title="X₁", scale=alt.Scale(domain=x_dom)),
                x2="x1:Q",
                y=alt.Y("y0:Q", title="X₂", scale=alt.Scale(domain=y_dom)),
                y2="y1:Q",
                color=alt.Color("density:Q", title="Density", scale=alt.Scale(scheme="blues")),
            )
        )
    if opts.plot_rho_regression:
        slope = rho * (opts.sigma2 / opts.sigma1)
        intercept = opts.mu2 - slope * opts.mu1
        reg_df = pl.DataFrame(
            {"x": x_dom, "y": [intercept + slope * x_dom[0], intercept + slope * x_dom[1]]}
        )
        layers.append(
            alt.Chart(reg_df)
            .mark_line(strokeDash=[5, 3], strokeWidth=2.0)
            .encode(
                x=alt.X("x:Q", title="X₁"),
                y=alt.Y("y:Q", title="X₂"),
            )
        )
    return layers


def _run_rho_mode(report: jasp.Report, opts: LSEffectSizesOptions) -> None:
    rho = opts.effect_size_value_rho
    sim: dict[str, Any] | None = None
    if opts.simulate_data:
        eff_seed = opts.seed if opts.set_seed else 1
        rho_fn = _step_simulate_rho if opts.set_seed else _simulate_rho_impl
        sim = rho_fn(
            opts.mu1, opts.mu2, opts.sigma1, opts.sigma2, rho, opts.simulate_data_n, eff_seed
        )

    x_dom = [opts.mu1 - 3.2 * opts.sigma1, opts.mu1 + 3.2 * opts.sigma1]
    y_dom = [opts.mu2 - 3.2 * opts.sigma2, opts.mu2 + 3.2 * opts.sigma2]
    if sim is not None:
        x_dom = [min(x_dom[0], float(np.min(sim["x"]))), max(x_dom[1], float(np.max(sim["x"])))]
        y_dom = [min(y_dom[0], float(np.min(sim["y"]))), max(y_dom[1], float(np.max(sim["y"])))]

    def _sim_scatter_layers(sx: np.ndarray, sy: np.ndarray) -> list[alt.Chart]:
        pts_df = pl.DataFrame({"x": sx.tolist(), "y": sy.tolist()})
        out_l: list[alt.Chart] = [
            alt.Chart(pts_df)
            .mark_circle(size=42, opacity=0.75)
            .encode(
                x=alt.X("x:Q", title="X₁", scale=alt.Scale(domain=x_dom)),
                y=alt.Y("y:Q", title="X₂", scale=alt.Scale(domain=y_dom)),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title="X₁"),
                    alt.Tooltip("y:Q", format=".3f", title="X₂"),
                ],
            )
        ]
        if opts.plot_rho_regression and float(np.ptp(sx)) > 0.0:
            slope, intercept = np.polyfit(sx, sy, 1)
            rx = [float(np.min(sx)), float(np.max(sx))]
            ry = [float(intercept + slope * rx[0]), float(intercept + slope * rx[1])]
            out_l.append(
                alt.Chart(pl.DataFrame({"x": rx, "y": ry}))
                .mark_line(strokeWidth=2.0)
                .encode(x=alt.X("x:Q", title="X₁"), y=alt.Y("y:Q", title="X₂"))
            )
        return out_l

    if opts.plot_combine and sim is not None:
        layers = _build_rho_population_layers(opts, x_dom=x_dom, y_dom=y_dom) + _sim_scatter_layers(
            sim["x"], sim["y"]
        )
        comb = alt.layer(*layers).properties(width=440, height=400)
        report.plot("plots/combined", title="Population and Simulation Distribution", spec_or_chart=comb, width=440, height=400)
    else:
        pop_layers = _build_rho_population_layers(opts, x_dom=x_dom, y_dom=y_dom)
        report.plot(
            "plots/population",
            title="Population Distribution",
            spec_or_chart=alt.layer(*pop_layers).properties(width=440, height=400),
            width=440,
            height=400,
        )
        if sim is not None:
            sim_layers = _sim_scatter_layers(sim["x"], sim["y"])
            report.plot(
                "plots/simulation",
                title="Simulation Distribution",
                spec_or_chart=alt.layer(*sim_layers).properties(width=440, height=400),
                width=440,
                height=400,
            )

    rows: list[dict[str, Any]] = []
    r_row: dict[str, Any] = {"variable": "Pearson correlation", "population": rho}
    if sim is not None:
        r_row.update({"simulation": sim["r_sim"], "lower": sim["r_lo"], "upper": sim["r_hi"]})
    rows.append(r_row)

    if opts.rho_shared_variance:
        r2_row: dict[str, Any] = {"variable": "Shared variance (R²)", "population": rho**2}
        if sim is not None:
            r_sim, r_lo, r_hi = sim["r_sim"], sim["r_lo"], sim["r_hi"]
            r2_lo = 0.0 if (r_lo <= 0.0 <= r_hi) else min(r_lo**2, r_hi**2)
            r2_hi = max(r_lo**2, r_hi**2)
            r2_row.update({"simulation": r_sim**2, "lower": r2_lo, "upper": r2_hi})
        rows.append(r2_row)

    cols = [
        jasp.TableColumn(key="variable", label="Statistic", type="string"),
        jasp.TableColumn(key="population", label="Population", type="number"),
    ]
    if sim is not None:
        cols.extend(
            [
                jasp.TableColumn(key="simulation", label="Simulation", type="number"),
                jasp.TableColumn(key="lower", label="Lower", type="number", overtitle="95% CI"),
                jasp.TableColumn(key="upper", label="Upper", type="number", overtitle="95% CI"),
            ]
        )
    report.table("statistics_summary", title="Statistics Summary", columns=cols, rows=rows)

    if opts.explanatory_texts:
        txt = f"Pearson correlation ρ ({rho:.3f}) measures linear association (Small: 0.10, Medium: 0.30, Large: 0.50)."
        if opts.rho_shared_variance:
            txt += f"\n- **Shared variance (R²)**: {rho**2:.3f}, the proportion of variance shared between X₁ and X₂."
        report.text("explanatory_text", txt, title="Explanatory Text")


# ── Phi Helpers & Plots ──────────────────────────────────────────────────────


def _phi_rect_df(a: float, b: float, c: float, d: float, mosaic: bool) -> pl.DataFrame:
    if mosaic:
        px = max(a + b, 1e-12)
        qpx = max(c + d, 1e-12)
        h_b = b / px
        h_d = d / qpx
        rows = [
            {"x0": 0.0, "x1": px, "y0": 0.0, "y1": h_b, "Outcome": "P(X=1,Y=0)", "prop": b, "lx": px / 2.0, "ly": h_b / 2.0},
            {"x0": 0.0, "x1": px, "y0": h_b, "y1": 1.0, "Outcome": "P(X=1,Y=1)", "prop": a, "lx": px / 2.0, "ly": (h_b + 1.0) / 2.0},
            {"x0": px, "x1": 1.0, "y0": 0.0, "y1": h_d, "Outcome": "P(X=0,Y=0)", "prop": d, "lx": (px + 1.0) / 2.0, "ly": h_d / 2.0},
            {"x0": px, "x1": 1.0, "y0": h_d, "y1": 1.0, "Outcome": "P(X=0,Y=1)", "prop": c, "lx": (px + 1.0) / 2.0, "ly": (h_d + 1.0) / 2.0},
        ]
    else:
        sa, sb, sc, sd = math.sqrt(max(a, 0.0)), math.sqrt(max(b, 0.0)), math.sqrt(max(c, 0.0)), math.sqrt(max(d, 0.0))
        rows = [
            {"x0": -sa, "x1": 0.0, "y0": 0.0, "y1": sa, "Outcome": "P(X=1,Y=1)", "prop": a, "lx": -sa / 2.0, "ly": sa / 2.0},
            {"x0": 0.0, "x1": sb, "y0": 0.0, "y1": sb, "Outcome": "P(X=1,Y=0)", "prop": b, "lx": sb / 2.0, "ly": sb / 2.0},
            {"x0": -sc, "x1": 0.0, "y0": -sc, "y1": 0.0, "Outcome": "P(X=0,Y=1)", "prop": c, "lx": -sc / 2.0, "ly": -sc / 2.0},
            {"x0": 0.0, "x1": sd, "y0": -sd, "y1": 0.0, "Outcome": "P(X=0,Y=0)", "prop": d, "lx": sd / 2.0, "ly": -sd / 2.0},
        ]
    for r in rows:
        r["label"] = f"{r['prop']:.2f}"
    return pl.DataFrame(rows)


def _build_phi_chart(
    a: float,
    b: float,
    c: float,
    d: float,
    *,
    mosaic: bool,
    show_props: bool,
    title: str = "",
) -> alt.LayerChart | alt.Chart:
    df = _phi_rect_df(a, b, c, d, mosaic)
    rects = (
        alt.Chart(df)
        .mark_rect(opacity=0.65, strokeWidth=1.0)
        .encode(
            x=alt.X("x0:Q", title=""),
            x2="x1:Q",
            y=alt.Y("y0:Q", title=""),
            y2="y1:Q",
            color=alt.Color("Outcome:N", title="Outcome", legend=alt.Legend(title="Outcome")),
            tooltip=[
                alt.Tooltip("Outcome:N", title="Cell"),
                alt.Tooltip("prop:Q", format=".3f", title="Proportion"),
            ],
        )
    )
    if not show_props:
        return rects.properties(width=420, height=380, title=title)
    txt = (
        alt.Chart(df)
        .mark_text(fontSize=11, fontWeight="bold")
        .encode(x=alt.X("lx:Q", title=""), y=alt.Y("ly:Q", title=""), text="label:N")
    )
    return alt.layer(rects, txt).properties(width=420, height=380, title=title)


def _run_phi_mode(report: jasp.Report, opts: LSEffectSizesOptions) -> None:
    if opts.input_population:
        tot = opts.p_x1_y1 + opts.p_x1_y0 + opts.p_x0_y1 + opts.p_x0_y0
        if tot <= 0.0:
            report.callout(
                "invalid_phi",
                "Joint probabilities must sum to a strictly positive value.",
                level="warning",
                title="Invalid Contingency Table",
            )
            return
        a = opts.p_x1_y1 / tot
        b = opts.p_x1_y0 / tot
        c = opts.p_x0_y1 / tot
        d = opts.p_x0_y0 / tot
        px = a + b
        py = a + c
        denom = math.sqrt(max((a + b) * (c + d) * (a + c) * (b + d), 0.0))
        if denom <= 0.0:
            report.callout(
                "invalid_phi",
                "Marginal probabilities cannot be 0 or 1.",
                level="warning",
                title="Invalid Contingency Table",
            )
            return
        phi = (a * d - b * c) / denom
    else:
        px = opts.p_x
        py = opts.p_y
        phi = opts.effect_size_value_phi
        a = phi * math.sqrt(px * py * (1.0 - px) * (1.0 - py)) + px * py
        b = px - a
        c = py - a
        d = 1.0 - a - b - c
        if min(a, b, c, d) < -1e-9 or max(a, b, c, d) > 1.0 + 1e-9:
            report.callout(
                "invalid_phi",
                "The specified phi, P(X=1), and P(Y=1) do not yield a valid contingency table. One of the cell probabilities would be negative.",
                level="warning",
                title="Invalid Contingency Table",
            )
            return
        a = max(0.0, min(1.0, a))
        b = max(0.0, min(1.0, b))
        c = max(0.0, min(1.0, c))
        d = max(0.0, min(1.0, d))

    sim: dict[str, Any] | None = None
    if opts.simulate_data:
        eff_seed = opts.seed if opts.set_seed else 1
        phi_fn = _step_simulate_phi if opts.set_seed else _simulate_phi_impl
        sim = phi_fn(a, b, c, d, opts.simulate_data_n, eff_seed)

    # Plots
    if opts.plot_combine and sim is not None:
        df_pop = _phi_rect_df(a, b, c, d, opts.plot_phi_mosaic).with_columns(pl.lit("Population").alias("source"))
        sp = sim["props"]
        df_sim = _phi_rect_df(sp["A"], sp["B"], sp["C"], sp["D"], opts.plot_phi_mosaic).with_columns(pl.lit("Simulation").alias("source"))
        p_layer = (
            alt.Chart(df_pop)
            .mark_rect(opacity=0.50, strokeWidth=1.2)
            .encode(
                x=alt.X("x0:Q", title=""),
                x2="x1:Q",
                y=alt.Y("y0:Q", title=""),
                y2="y1:Q",
                color=alt.Color("Outcome:N", title="Outcome", legend=alt.Legend(title="Outcome")),
            )
        )
        s_layer = (
            alt.Chart(df_sim)
            .mark_rect(opacity=0.25, strokeDash=[4, 3], strokeWidth=1.2)
            .encode(
                x=alt.X("x0:Q", title=""),
                x2="x1:Q",
                y=alt.Y("y0:Q", title=""),
                y2="y1:Q",
                color=alt.Color("Outcome:N", title="Outcome", legend=alt.Legend(title="Outcome")),
            )
        )
        comb = (
            alt.layer(s_layer, p_layer)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=420, height=380)
        )
        report.plot("plots/combined", title="Population and Simulation Distribution", spec_or_chart=comb, width=420, height=380)
    else:
        report.plot(
            "plots/population",
            title="Population Distribution",
            spec_or_chart=_build_phi_chart(a, b, c, d, mosaic=opts.plot_phi_mosaic, show_props=opts.plot_phi_proportions),
            width=420,
            height=380,
        )
        if sim is not None:
            sp = sim["props"]
            report.plot(
                "plots/simulation",
                title="Simulation Distribution",
                spec_or_chart=_build_phi_chart(
                    sp["A"], sp["B"], sp["C"], sp["D"], mosaic=opts.plot_phi_mosaic, show_props=opts.plot_phi_proportions
                ),
                width=420,
                height=380,
            )

    # Frequencies table
    freq_cols = [
        jasp.TableColumn(key="x", label="", type="string"),
        jasp.TableColumn(key="populationY1", label="P(Y=1)", type="number", overtitle="Population"),
        jasp.TableColumn(key="populationY0", label="P(Y=0)", type="number", overtitle="Population"),
    ]
    row1: dict[str, Any] = {"x": "P(X=1)", "populationY1": a, "populationY0": b}
    row2: dict[str, Any] = {"x": "P(X=0)", "populationY1": c, "populationY0": d}
    if sim is not None:
        freq_cols.extend(
            [
                jasp.TableColumn(key="simulationY1", label="P(Y=1)", type="number", overtitle="Simulation"),
                jasp.TableColumn(key="simulationY0", label="P(Y=0)", type="number", overtitle="Simulation"),
            ]
        )
        sp = sim["props"]
        row1.update({"simulationY1": sp["A"], "simulationY0": sp["B"]})
        row2.update({"simulationY1": sp["C"], "simulationY0": sp["D"]})
    report.table("frequencies", title="Frequencies", columns=freq_cols, rows=[row1, row2])

    # Statistics summary table
    or_pop = (a * d) / (b * c) if (b * c) > 0.0 else math.inf
    rr_pop = (a / (a + b)) / (c / (c + d)) if ((a + b) > 0.0 and c > 0.0) else math.inf
    rd_pop = (a / (a + b)) - (c / (c + d)) if ((a + b) > 0.0 and (c + d) > 0.0) else math.nan

    stat_rows: list[dict[str, Any]] = [
        {"variable": "P(X=1)", "population": px},
        {"variable": "P(Y=1)", "population": py},
        {"variable": "Phi coefficient", "population": phi},
    ]
    if sim is not None:
        stat_rows[0].update({"simulation": sim["px_hat"], "lower": sim["px_ci"][0], "upper": sim["px_ci"][1]})
        stat_rows[1].update({"simulation": sim["py_hat"], "lower": sim["py_ci"][0], "upper": sim["py_ci"][1]})
        stat_rows[2].update({"simulation": sim["phi_hat"], "lower": sim["phi_ci"][0], "upper": sim["phi_ci"][1]})

    if opts.phi_or:
        r_or: dict[str, Any] = {"variable": "Odds ratio", "population": or_pop}
        if sim is not None:
            r_or.update({"simulation": sim["or"][0], "lower": sim["or"][1], "upper": sim["or"][2]})
        stat_rows.append(r_or)
    if opts.phi_rr:
        r_rr: dict[str, Any] = {"variable": "Risk ratio", "population": rr_pop}
        if sim is not None:
            r_rr.update({"simulation": sim["rr"][0], "lower": sim["rr"][1], "upper": sim["rr"][2]})
        stat_rows.append(r_rr)
    if opts.phi_rd:
        r_rd: dict[str, Any] = {"variable": "Risk difference", "population": rd_pop}
        if sim is not None:
            r_rd.update({"simulation": sim["rd"][0], "lower": sim["rd"][1], "upper": sim["rd"][2]})
        stat_rows.append(r_rd)

    stat_cols = [
        jasp.TableColumn(key="variable", label="Statistic", type="string"),
        jasp.TableColumn(key="population", label="Population", type="number"),
    ]
    if sim is not None:
        stat_cols.extend(
            [
                jasp.TableColumn(key="simulation", label="Simulation", type="number"),
                jasp.TableColumn(key="lower", label="Lower", type="number", overtitle="95% CI"),
                jasp.TableColumn(key="upper", label="Upper", type="number", overtitle="95% CI"),
            ]
        )
    report.table("statistics_summary", title="Statistics Summary", columns=stat_cols, rows=stat_rows)

    if opts.explanatory_texts:
        parts = [f"Contingency coefficient φ ({phi:.3f}) measures association between two binary variables (Weak: 0.20, Moderate: 0.30, Strong: 0.40, Very strong: 0.70)."]
        if opts.phi_or:
            parts.append("- **Odds ratio**: ratio of odds of Y=1 when X=1 vs. X=0.")
        if opts.phi_rr:
            parts.append("- **Risk ratio**: ratio of P(Y=1 | X=1) to P(Y=1 | X=0).")
        if opts.phi_rd:
            parts.append("- **Risk difference**: difference P(Y=1 | X=1) − P(Y=1 | X=0).")
        report.text("explanatory_text", "\n".join(parts), title="Explanatory Text")


# ── Analysis 9: LSeffectSizes ────────────────────────────────────────────────


@jasp.analysis("LSeffectSizes")
def ls_effect_sizes(data: jasp.Dataset, opts: LSEffectSizesOptions) -> jasp.Report:
    report = jasp.Report()
    if opts.simulate_data and opts.simulate_data_n < 2:
        report.callout(
            "insufficient_sim_n",
            "Simulation requires at least 2 observations (simulateDataN ≥ 2).",
            level="warning",
            title="Insufficient Sample Size",
        )
        return report
    if opts.effect_size == "delta":
        _run_delta_mode(report, opts)
    elif opts.effect_size == "rho":
        _run_rho_mode(report, opts)
    else:
        _run_phi_mode(report, opts)
    return report


__all__ = ["LSEffectSizesOptions", "ls_effect_sizes"]

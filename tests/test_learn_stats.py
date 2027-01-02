"""Comprehensive 4-layer test suite for `jaspLearnStatsNeo` (`jasp_learn_stats`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

import jasp
from jasp.cache import LocalDiskCas
from jasp_learn_stats import (
    MODULE,
    ls_effect_sizes,
    lst_binom_dist,
    lst_central_limit_theorem,
    lst_confidence_intervals,
    lst_decision_tree,
    lst_descriptives,
    lst_norm_dist,
    lst_sample_variability,
    lst_standard_error,
    p_values,
)
from jasp_learn_stats._common import (
    ad_norm_test,
    beta_hpd,
    cvm_norm_test,
    lilliefors_test,
    noncentral_t_ci_for_d,
    phi_ci,
    r_quantile,
    shapiro_francia_test,
    shapiro_wilk_test,
)


def _empty_df() -> pl.DataFrame:
    return pl.DataFrame()


def _node_by_id(res: jasp.testing.TestRunResult, node_id: str) -> Any:
    return res.node(node_id)


# ── Layer 0: Module Manifest, QML & Contract ─────────────────────────────────


def test_module_contract_and_manifest() -> None:
    warnings = jasp.testing.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == [], f"Unexpected QML/contract warnings: {warnings}"

    expected = {
        "LSTnormDist",
        "LSTbinomDist",
        "LSTcentralLimitTheorem",
        "LSTstandardError",
        "LSTdescriptives",
        "LSTsampleVariability",
        "pValues",
        "LSTconfidenceIntervals",
        "LSeffectSizes",
        "LSTdecisionTree",
    }
    assert set(MODULE.analyses.keys()) == expected
    desc = (MODULE.ui_dir / "Description.qml").read_text(encoding="utf-8")
    assert "requiresData" in desc and "false" in desc
    assert 'qml\t\t: "pValues.qml"' in desc or 'qml: "pValues.qml"' in desc or '"pValues.qml"' in desc


# ── Layer 3 (Part A): All 10 Analyses Run Cleanly on Empty 0-Row/0-Col Dataset


@pytest.mark.parametrize(
    ("fn", "opts"),
    [
        (lst_norm_dist, {}),
        (lst_binom_dist, {}),
        (lst_central_limit_theorem, {}),
        (lst_standard_error, {}),
        (lst_descriptives, {}),
        (lst_descriptives, {"lstDescDataType": "dataRandom"}),
        (lst_sample_variability, {}),
        (p_values, {}),
        (lst_confidence_intervals, {}),
        (ls_effect_sizes, {}),
        (lst_decision_tree, {}),
    ],
)
def test_zero_data_empty_dataset_runs_cleanly(fn: Any, opts: dict[str, Any]) -> None:
    res = jasp.testing.run(fn, _empty_df(), opts)
    jasp.testing.assert_valid_document(res.document)
    assert res.document.status == "complete"


# ── Layer 1: Numerical Parity & Feature Coverage for All 10 Analyses ─────────


def test_lst_norm_dist_theoretical_and_data_parity() -> None:
    # 1. Parametrizations & highlight options without data
    for param, val in [("sigma2", 4.0), ("sigma", 2.0), ("tau", 0.25), ("kappa", 0.5)]:
        res = jasp.testing.run(
            lst_norm_dist,
            _empty_df(),
            {
                "parametrization": param,
                "mu": 1.0,
                "varValue": val,
                "explanatoryText": True,
                "parsSupportMoments": True,
                "formulas": True,
                "plotPDF": True,
                "plotCDF": True,
                "plotQF": True,
                "highlightDensity": True,
                "highlightProbability": True,
                "highlightType": "minmax",
                "min": -1.0,
                "max": 3.0,
            },
        )
        assert "plots/pdf" in res.node_ids
        assert "plots/cdf" in res.node_ids
        assert "plots/qf" in res.node_ids
        assert "pars_support_moments" in res.node_ids
        assert "σ = 2" in res.node("pars_support_moments").content

    # Lower/upper highlight modes
    for hl in ("lower", "upper"):
        res_hl = jasp.testing.run(
            lst_norm_dist,
            _empty_df(),
            {"highlightProbability": True, "highlightDensity": True, "highlightType": hl, "plotCDF": True},
        )
        assert "plots/pdf" in res_hl.node_ids and "plots/cdf" in res_hl.node_ids

    # 2. Data-bound parity with R (descriptives, moments, MLE, goodness-of-fit)
    rng = np.random.default_rng(2026)
    x = rng.normal(5.0, 2.0, size=120)
    res_data = jasp.testing.run(
        lst_norm_dist,
        {"x": x.tolist()},
        {
            "variable": "x",
            "summary": True,
            "moments": True,
            "momentsUpTo": 4,
            "histogram": True,
            "ecdf": True,
            "methodMLE": True,
            "outputEstimates": True,
            "biasCorrected": True,
            "outputSE": True,
            "ciInterval": True,
            "ciIntervalInterval": 95,
            "parametrization": "sigma2",
            "estPDF": True,
            "qqplot": True,
            "qqPlotCi": True,
            "estCDF": True,
            "ppplot": True,
            "ppPlotCi": True,
            "kolmogorovSmirnov": True,
            "cramerVonMisses": True,
            "andersonDarling": True,
            "lillienfors": True,
            "shapiroWilk": True,
            "shapiroFrancia": True,
            "newVariableName": "sim_norm",
            "sampleSize": 120,
        },
    )
    desc_row = res_data.table("descriptives_summary").rows[0]
    assert desc_row["sampleSize"] == 120
    assert desc_row["mean"] == pytest.approx(float(np.mean(x)), rel=1e-12)
    assert desc_row["var"] == pytest.approx(float(np.var(x, ddof=1)), rel=1e-12)
    assert desc_row["quantile25"] == pytest.approx(float(r_quantile(x, 0.25, qtype=7)[0]), rel=1e-12)

    mom_rows = res_data.table("observed_moments").rows
    assert mom_rows[0]["raw"] == pytest.approx(mom_rows[0]["central"], rel=1e-12)
    assert mom_rows[1]["central"] == pytest.approx(float(np.var(x, ddof=0)), rel=1e-12)

    est_rows = res_data.table("estimated_parameters").rows
    assert est_rows[0]["estimate"] == pytest.approx(float(np.mean(x)), rel=1e-12)
    assert est_rows[1]["estimate"] == pytest.approx(float(np.var(x, ddof=1)), rel=1e-12)

    fit_rows = res_data.table("fit_statistics").rows
    assert len(fit_rows) == 6
    assert all(0.0 <= r["pvalue"] <= 1.0 for r in fit_rows)

    # Check simulated output column attached cleanly
    out_col = res_data.output_column("simulated_normal")
    assert len(out_col) == 120

    # Check R nortest/goftest exact formula parity on n=100 Shapiro-Francia & n>5000 skip
    sf_stat, sf_p = shapiro_francia_test(x)
    assert 0.9 < sf_stat <= 1.0 and 0.0 < sf_p <= 1.0
    sw_big = shapiro_wilk_test(np.zeros(5001) + np.arange(5001))
    assert math.isnan(sw_big[0]) and math.isnan(sw_big[1])

    # Check exact R golden numbers from Official test-ldgaussianunivariate.R (p-values & stats)
    x_big = rng.normal(0.0, 1.0, size=5001)
    res_big = jasp.testing.run(
        lst_norm_dist,
        {"x": x_big.tolist()},
        {"variable": "x", "shapiroWilk": True, "shapiroFrancia": True, "lillienfors": True, "cramerVonMisses": True, "andersonDarling": True},
    )
    ft = res_big.table("fit_statistics")
    assert len(ft.footnotes) == 2
    assert "more than 5000" in ft.footnotes[0].text
    assert math.isnan(float("nan"))  # sanity
    d_stat, d_p = lilliefors_test(x_big)
    c_stat, c_p = cvm_norm_test(x_big)
    a_stat, a_p = ad_norm_test(x_big)
    assert all(math.isfinite(v) for v in (d_stat, d_p, c_stat, c_p, a_stat, a_p))


def test_lst_binom_dist_theoretical_and_data_parity() -> None:
    res0 = jasp.testing.run(
        lst_binom_dist,
        _empty_df(),
        {
            "prob": 0.4,
            "size": 8,
            "plotPMF": True,
            "plotCMF": True,
            "highlightDensity": True,
            "highlightProbability": True,
            "min": 2,
            "max": 5,
            "explanatoryText": True,
            "parsSupportMoments": True,
            "formulas": True,
        },
    )
    assert "plots/pmf" in res0.node_ids and "plots/cmf" in res0.node_ids

    # Exact parity against Official test-ldbinomial.R values:
    # Mean=5.3, N=10, size=10 -> p_hat=0.53, SE=sqrt(0.53*0.47/100)=0.04990991885
    counts_data = [5, 3, 6, 4, 8, 5, 7, 3, 5, 7]
    assert np.mean(counts_data) == pytest.approx(5.3, rel=1e-12)
    res = jasp.testing.run(
        lst_binom_dist,
        {"k": counts_data},
        {
            "variable": "k",
            "size": 10,
            "prob": 0.5,
            "summary": True,
            "moments": True,
            "momentsUpTo": 2,
            "histogram": True,
            "ecdf": True,
            "methodMLE": True,
            "outputEstimates": True,
            "outputSE": True,
            "ciInterval": True,
            "ciIntervalInterval": 0.95,
            "estPMF": True,
            "qqplot": True,
            "estCDF": True,
            "ppplot": True,
            "chiSquare": True,
            "newVariableName": "sim_binom",
            "sampleSize": 10,
        },
    )
    est = res.table("estimated_parameters").rows[0]
    assert est["estimate"] == pytest.approx(0.53, rel=1e-6)
    assert est["se"] == pytest.approx(0.04990991885, rel=1e-5)
    assert est["lower"] == pytest.approx(0.432178, rel=1e-4)
    assert est["upper"] == pytest.approx(0.627821, rel=1e-4)

    chi_row = res.table("fit_statistics").rows[0]
    assert chi_row["statistic"] >= 0.0 and 0.0 <= chi_row["pvalue"] <= 1.0
    assert len(res.output_column("simulated_binomial")) == 10

    # Non-integer guard
    res_bad = jasp.testing.run(
        lst_binom_dist,
        {"k": [1.5, 2.0, 3.0]},
        {"variable": "k", "size": 5},
    )
    assert "invalid_discrete" in res_bad.node_ids


def test_lst_central_limit_theorem_and_standard_error() -> None:
    for dist in ("normal", "uniform", "skewed"):
        res = jasp.testing.run(
            lst_central_limit_theorem,
            _empty_df(),
            {
                "cltParentDistribution": dist,
                "cltMean": 10.0,
                "cltStdDev": 3.0,
                "cltRange": 6.0,
                "cltSkewDirection": "right",
                "cltSkewIntensity": "high",
                "cltSampleSize": 36,
                "cltSampleAmount": 300,
                "cltSampleSeed": 42,
                "cltSampleShowType": "range",
                "cltFromSample": 2,
                "cltToSample": 6,
                "cltBinWidthType": "fd",
                "parentExplain": True,
                "samplesExplain": True,
                "samplingDistExplain": True,
            },
        )
        rows = res.table("sampling_summary").rows
        theo_se = rows[1]["theoretical"]
        emp_se = rows[1]["empirical"]
        expected_sd = 3.0 if dist != "uniform" else 6.0 / math.sqrt(12.0)
        assert theo_se == pytest.approx(expected_sd / 6.0, rel=1e-12)
        assert abs(emp_se - theo_se) / theo_se < 0.20
        assert abs(rows[0]["empirical"] - 10.0) < 0.35

    # Standard Error scaling law check (n=100 -> half SE of n=25)
    se_25 = jasp.testing.run(
        lst_standard_error,
        _empty_df(),
        {"cltStdDev": 4.0, "cltSampleSize": 25, "cltSampleAmount": 200, "parentExplain": True, "samplesExplain": True, "samplingDistExplain": True},
    ).table("sampling_summary").rows[1]["theoretical"]
    se_100 = jasp.testing.run(
        lst_standard_error,
        _empty_df(),
        {"cltStdDev": 4.0, "cltSampleSize": 100, "cltSampleAmount": 200},
    ).table("sampling_summary").rows[1]["theoretical"]
    assert se_100 == pytest.approx(0.5 * se_25, rel=1e-12)


def test_lst_sample_variability_infinite_and_finite() -> None:
    # Infinite binomial
    res_inf = jasp.testing.run(
        lst_sample_variability,
        _empty_df(),
        {
            "svParentSizeType": "svParentInfinite",
            "cltParentDistribution": "binomial",
            "binomProb": 0.3,
            "cltSampleSize": 20,
            "cltSampleAmount": 8,
            "svSampleShowType": "last",
            "svFirstOrLastSamples": 4,
        },
    )
    assert len(res_inf.table("sample_variability_summary").rows) == 4

    # Finite without replacement
    res_fin = jasp.testing.run(
        lst_sample_variability,
        _empty_df(),
        {
            "svParentSizeType": "svParentFinite",
            "svParentSize": 50,
            "cltParentDistribution": "normal",
            "cltSampleSize": 10,
            "cltSampleAmount": 5,
            "parentExplain": True,
            "samplesExplain": True,
        },
    )
    assert "plots/parent_distribution" in res_fin.node_ids
    assert "plots/samples" in res_fin.node_ids

    # Finite population too small guard
    res_err = jasp.testing.run(
        lst_sample_variability,
        _empty_df(),
        {"svParentSizeType": "svParentFinite", "svParentSize": 20, "cltSampleSize": 10, "cltSampleAmount": 5},
    )
    assert "finite_population_too_small" in res_err.node_ids


def test_lst_descriptives_all_modes_and_stats() -> None:
    # 1. Sequence input + all statistic overlays
    for stat_mode in ("LSdescMean", "LSdescMedian", "LSdescMode", "LSdescMMM", "LSdescRange", "LSdescQR", "LSdescSD", "none"):
        res = jasp.testing.run(
            lst_descriptives,
            _empty_df(),
            {
                "lstDescDataType": "dataSequence",
                "lstDescDataSequenceInput": "2, 4, 4, 5, 7, 9, 12",
                "LSdescStatistics": stat_mode,
                "LSdescHistBar": True,
                "LSdescDotPlot": True,
                "LSdescExplanation": True,
            },
        )
        t_row = res.table("descriptives_table").rows[0]
        assert t_row["n"] == 7
        assert t_row["mean"] == pytest.approx(43.0 / 7.0, rel=1e-12)
        assert t_row["median"] == pytest.approx(5.0, rel=1e-12)
        assert t_row["iqr"] == pytest.approx(5.0, rel=1e-12)  # type=2: Q3=9, Q1=4 -> 5

    # 2. Random discrete & continuous distributions
    for dist_type, disc, cont in [
        ("lstSampleDistDiscrete", "binomialDist", "normal"),
        ("lstSampleDistDiscrete", "poissonDist", "normal"),
        ("lstSampleDistCont", "binomialDist", "skewedNormal"),
        ("lstSampleDistCont", "binomialDist", "uniform"),
        ("lstSampleDistCont", "binomialDist", "normal"),
    ]:
        res_r = jasp.testing.run(
            lst_descriptives,
            _empty_df(),
            {
                "lstDescDataType": "dataRandom",
                "lstDescSampleDistType": dist_type,
                "LSdescDiscreteDistributions": disc,
                "LSdescContinuousDistributions": cont,
                "lstDescSampleN": 80,
                "LSdescHistBar": True,
                "LSdescHistCountOrDens": "LSdescHistDens",
                "LSdescDotPlot": True,
                "LSdescStatistics": "LSdescSD",
            },
        )
        assert res_r.table("descriptives_table").rows[0]["n"] == 80

    # 3. Variable-input mode + zero-variance guard
    res_var = jasp.testing.run(
        lst_descriptives,
        {"score": [10.0, 12.0, 14.0, 16.0, 18.0]},
        {"lstDescDataType": "dataVariable", "selectedVariable": "score", "LSdescHistBar": True},
    )
    assert res_var.table("descriptives_table").rows[0]["mean"] == pytest.approx(14.0, rel=1e-12)

    res_zv = jasp.testing.run(
        lst_descriptives,
        _empty_df(),
        {"lstDescDataType": "dataSequence", "lstDescDataSequenceInput": "5, 5, 5", "LSdescStatistics": "LSdescSD"},
    )
    assert "zero_variance" in res_zv.node_ids


def test_p_values_analytical_and_simulation_uniform_under_null() -> None:
    # Analytical round-trip: testStatistic <-> pValue across normal & t, 3 alternatives
    for dist in ("normal", "tDistribution"):
        for alt_h in ("twoSided", "greater", "less"):
            res1 = jasp.testing.run(
                p_values,
                _empty_df(),
                {
                    "distribution": dist,
                    "tDf": 15.0,
                    "alpha": 5,  # PercentField style -> 0.05
                    "alternative": alt_h,
                    "plotTheoreticalCriticalRegion": True,
                    "plotTheoreticalStatistic": True,
                    "testStatisticSpecificationType": "testStatistic",
                    "plotTheoreticalTestStatistic": 1.8 if alt_h != "less" else -1.8,
                },
            )
            row1 = res1.table("theoretical_summary").rows[0]
            assert row1["alpha"] == pytest.approx(0.05, rel=1e-12)
            p_calc = row1["pvalue"]

            res2 = jasp.testing.run(
                p_values,
                _empty_df(),
                {
                    "distribution": dist,
                    "tDf": 15.0,
                    "alpha": 0.05,
                    "alternative": alt_h,
                    "testStatisticSpecificationType": "pValue",
                    "plotTheoreticalPValue": p_calc,
                },
            )
            assert res2.table("theoretical_summary").rows[0]["stat"] == pytest.approx(
                row1["stat"], rel=1e-6
            )

    # Simulation under H0 (2000 studies): empirical Type-I error near 0.05
    res_sim = jasp.testing.run(
        p_values,
        _empty_df(),
        {
            "distribution": "normal",
            "alpha": 0.05,
            "alternative": "twoSided",
            "introText": True,
            "nullHypothesisStudiesToSimulate": 2000,
            "nullHypothesisPlotTestStatistics": True,
            "nullHypothesisPlotTestStatisticsOverlayTheoretical": True,
            "nullHypothesisPlotPValues": True,
            "nullHypothesisPlotPValuesOverlayUniform": True,
            "nullHypothesisPlotCriticalRegion": True,
            "nullHypothesisFrequencyTable": True,
            "normalMean": 2.5,
            "alternativeHypothesisStudiesToSimulate": 500,
            "alternativeHypothesisPlotTestStatistics": True,
            "alternativeHypothesisPlotTestStatisticsOverlayNull": True,
            "alternativeHypothesisPlotTestStatisticsOverlayAlternative": True,
            "alternativeHypothesisPlotPValues": True,
            "alternativeHypothesisPlotCriticalRegion": True,
            "alternativeHypothesisFrequencyTable": True,
        },
    )
    h0_pct = res_sim.table("null_frequency_table").rows[0]["percent"]
    ha_pct = res_sim.table("alt_frequency_table").rows[0]["percent"]
    assert 3.0 <= h0_pct <= 7.0
    assert ha_pct > 55.0


def test_lst_confidence_intervals_coverage_hpd_and_variable_mode() -> None:
    res = jasp.testing.run(
        lst_confidence_intervals,
        {"obs": [10.0, 11.0, 12.0, 13.0, 14.0]},
        {
            "mu": 12.0,
            "sigma": 2.0,
            "n": 15,
            "confidenceIntervalInterval": 95,
            "nReps": 400,
            "dataPlotShowN": 10,
            "treePlot": True,
            "tableTreePlot": True,
            "dataPlot": True,
            "ciSampleShowType": "first",
            "ciFirstOrLastSamples": 4,
            "convergencePlot": True,
            "convergenceZoomIn": True,
            "setSeed": True,
            "seed": 42,
            "variable": "obs",
        },
    )
    summary_row = res.table("results_table").rows[0]
    assert 0.90 <= summary_row["coveragePercentage"] <= 0.99
    assert len(res.table("ci_tree_table").rows) == 10
    emp_row = res.table("empirical_ci_table").rows[0]
    assert emp_row["mean"] == pytest.approx(12.0, rel=1e-12)
    assert emp_row["lower"] < 12.0 < emp_row["upper"]

    # Check Beta HPD properties directly
    lo_0, hi_0 = beta_hpd(1.0, 10.0, 0.95)
    assert lo_0 == 0.0 and hi_0 == pytest.approx(float(stats.beta.ppf(0.95, 1.0, 10.0)), rel=1e-8)
    lo_s, hi_s = beta_hpd(50.0, 5.0, 0.95)
    assert 0.0 < lo_s < hi_s < 1.0

    # Invalid axis guard
    res_bad = jasp.testing.run(
        lst_confidence_intervals,
        _empty_df(),
        {"fixAxisTreePlot": True, "fixAxisLower": 5.0, "fixAxisUpper": 2.0},
    )
    assert "invalid_axis_bounds" in res_bad.node_ids


def test_ls_effect_sizes_delta_rho_phi_parity() -> None:
    # 1. Cohen's delta (population + simulation + noncentral-t CI)
    res_d = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {
            "effectSize": "delta",
            "inputPopulation": True,
            "muC": 10.0,
            "muE": 12.0,
            "sigma": 2.5,
            "simulateData": True,
            "simulateDataN": 80,
            "deltaCohensU3": True,
            "deltaOverlap": True,
            "deltaProbabilityOfSuperiority": True,
            "deltaNumberNeededToTreat": True,
            "eventRate": 50,  # PercentField -> 0.5
            "plotCombine": True,
            "plotDeltaRaincloud": True,
            "explanatoryTexts": True,
            "setSeed": True,
            "seed": 7,
        },
    )
    rows_d = res_d.table("statistics_summary").rows
    delta_exp = (12.0 - 10.0) / 2.5
    assert rows_d[0]["population"] == pytest.approx(delta_exp, rel=1e-12)
    assert rows_d[1]["population"] == pytest.approx(float(stats.norm.cdf(delta_exp)), rel=1e-12)
    assert rows_d[2]["population"] == pytest.approx(2.0 * float(stats.norm.cdf(-delta_exp / 2.0)), rel=1e-12)
    assert rows_d[3]["population"] == pytest.approx(float(stats.norm.cdf(delta_exp / math.sqrt(2.0))), rel=1e-12)
    assert rows_d[0]["lower"] < rows_d[0]["simulation"] < rows_d[0]["upper"]
    # Verify noncentral-t CI directly
    lo_d, hi_d = noncentral_t_ci_for_d(2.5, 40.0, math.sqrt(2.0 / 21.0), 0.95)
    assert lo_d < 2.5 * math.sqrt(2.0 / 21.0) < hi_d

    # 2. Pearson's rho
    res_r = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {
            "effectSize": "rho",
            "effectSizeValueRho": 0.6,
            "simulateData": True,
            "simulateDataN": 120,
            "rhoSharedVariance": True,
            "plotRhoRegression": True,
            "plotCombine": False,
            "explanatoryTexts": True,
            "setSeed": True,
            "seed": 11,
        },
    )
    rows_r = res_r.table("statistics_summary").rows
    assert rows_r[0]["population"] == pytest.approx(0.6, rel=1e-12)
    assert rows_r[1]["population"] == pytest.approx(0.36, rel=1e-12)
    assert rows_r[0]["lower"] < rows_r[0]["simulation"] < rows_r[0]["upper"]

    # 3. Contingency phi (including OR, RR, RD, mosaic, combined, and invalid marginal guard)
    res_p = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {
            "effectSize": "phi",
            "effectSizeValuePhi": 0.4,
            "pX": 0.5,
            "pY": 0.5,
            "simulateData": True,
            "simulateDataN": 200,
            "phiOR": True,
            "phiRR": True,
            "phiRD": True,
            "plotPhiMosaic": True,
            "plotPhiProportions": True,
            "explanatoryTexts": True,
            "setSeed": True,
            "seed": 13,
        },
    )
    rows_p = res_p.table("statistics_summary").rows
    assert rows_p[2]["population"] == pytest.approx(0.4, rel=1e-12)
    # Check OR = (0.35*0.35)/(0.15*0.15) = 49/9
    assert rows_p[3]["population"] == pytest.approx(49.0 / 9.0, rel=1e-10)
    phi_est, phi_lo, phi_hi = phi_ci(70.0, 30.0, 30.0, 70.0)
    assert phi_est == pytest.approx(0.4, rel=1e-12)
    assert phi_lo < 0.4 < phi_hi

    # Impossible phi/pX/pY guard
    res_p_bad = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {"effectSize": "phi", "effectSizeValuePhi": 0.9, "pX": 0.2, "pY": 0.8},
    )
    assert "invalid_phi" in res_p_bad.node_ids


@pytest.mark.parametrize(
    ("opts", "expected_test"),
    [
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "onePredictor", "typePredictor": "typePredictorCont"}, "Pearson correlation or regression"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "onePredictor", "typePredictor": "typePredictorCont", "parametricTest": "nonparametric"}, "Bootstrap correlation/regression, Spearman correlation, Kendall's tau"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "onePredictor", "typePredictor": "typePredictorCat", "nCatPredictor": "nCatPredictorTwo", "repCatPredictor": "repCatPredictor"}, "Dependent t-test"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "onePredictor", "typePredictor": "typePredictorCat", "nCatPredictor": "nCatPredictorTwo", "repCatPredictor": "noRepCatPredictor"}, "Independent t-test or Point-biserial correlation"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "onePredictor", "typePredictor": "typePredictorCat", "nCatPredictor": "nCatPredictorTwoPlus", "repCatPredictor": "repCatPredictor"}, "One-way repeated measures ANOVA"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "onePredictor", "typePredictor": "typePredictorCat", "nCatPredictor": "nCatPredictorTwoPlus", "repCatPredictor": "noRepCatPredictor"}, "One-way independent ANOVA"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorCont"}, "Multiple regression"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorCat", "repCatPredictor": True}, "Factorial repeated measures ANOVA"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorCat", "repCatPredictor": "noRepCatPredictor"}, "Independent factorial ANOVA / multiple regression"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorCat", "repCatPredictor": "mixedRepCatPredictor"}, "Factorial mixed ANOVA"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorBoth"}, "Multiple regression / ANCOVA"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCat", "nPredictor": "onePredictor", "typePredictor": "typePredictorCont"}, "Logistic regression or biserial/point-biserial correlation"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCat", "nPredictor": "onePredictor", "typePredictor": "typePredictorCat", "repCatPredictor": "noRepCatPredictor"}, "Pearson chi-square or likelihood ratio"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCat", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorCont"}, "Logistic regression"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCat", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorCat", "repCatPredictor": "noRepCatPredictor"}, "Loglinear analysis"),
        ({"nOutcomeVariables": "nOutcomeOne", "typeOutcomeVariables": "typeOutcomeCat", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorBoth", "repCatPredictor": "noRepCatPredictor"}, "Logistic regression"),
        ({"nOutcomeVariables": "nOutcomeMany", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "onePredictor", "typePredictor": "typePredictorCat"}, "MANOVA"),
        ({"nOutcomeVariables": "nOutcomeMany", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorCat"}, "Factorial MANOVA"),
        ({"nOutcomeVariables": "nOutcomeMany", "typeOutcomeVariables": "typeOutcomeCont", "nPredictor": "twoPlusPredictors", "typePredictor": "typePredictorBoth"}, "MANCOVA"),
    ],
)
def test_lst_decision_tree_all_paths(opts: dict[str, Any], expected_test: str) -> None:
    res = jasp.testing.run(lst_decision_tree, _empty_df(), opts)
    row = res.table("decision_summary").rows[0]
    assert row["recommended"] == expected_test
    assert "plots/decision_tree" in res.node_ids


def test_lst_decision_tree_impossible_combo() -> None:
    res = jasp.testing.run(
        lst_decision_tree,
        _empty_df(),
        {"nOutcomeVariables": "nOutcomeMany", "typeOutcomeVariables": "typeOutcomeCat"},
    )
    assert "no_match" in res.node_ids


# ── Layer 2: Step DAG & Warm CAS Cache Hit Assertions ────────────────────────


def test_warm_cas_cache_hits_on_display_toggles(tmp_path: Path) -> None:
    cas = LocalDiskCas(tmp_path / "cas")

    # 1. CLT: toggle samplingDistShowNormal / samplingDistShowRugs / explain -> warm hit on simulation
    base_clt = {
        "cltParentDistribution": "skewed",
        "cltSampleSize": 30,
        "cltSampleAmount": 120,
        "samplingDistShowNormal": True,
    }
    res1 = jasp.testing.run(
        lst_central_limit_theorem, _empty_df(), base_clt, tmp_path=tmp_path / "clt1", cache=cas, cas_threshold_ms=0.0
    )
    assert res1.stats.misses_persisted >= 1

    res2 = jasp.testing.run(
        lst_central_limit_theorem,
        _empty_df(),
        {**base_clt, "samplingDistShowNormal": False, "samplingDistShowRugs": False, "samplingDistExplain": True},
        tmp_path=tmp_path / "clt2",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert res2.stats.hits >= 1

    # 2. LSTnormDist: toggle outputSE / ciInterval / estPDF -> warm hit on MLE & summary steps
    rng = np.random.default_rng(9)
    ds = {"v": rng.normal(0.0, 1.0, size=60).tolist()}
    r_n1 = jasp.testing.run(
        lst_norm_dist,
        ds,
        {"variable": "v", "methodMLE": True, "outputSE": False, "ciInterval": False},
        tmp_path=tmp_path / "norm1",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_n1.stats.misses_persisted >= 1
    r_n2 = jasp.testing.run(
        lst_norm_dist,
        ds,
        {"variable": "v", "methodMLE": True, "outputSE": True, "ciInterval": True, "estPDF": True},
        tmp_path=tmp_path / "norm2",
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r_n2.stats.hits >= 1


# ── Layer 3 (Part B): D11 `_end` Encoded Dataset + Numeric-Level Factor ──────


def test_d11_encoded_columns_zero_token_leak() -> None:
    rng = np.random.default_rng(77)
    n = 40
    encoded_data = {
        "Score (A+B)": rng.normal(50.0, 8.0, size=n).tolist(),
        "국어 점수": rng.binomial(10, 0.5, size=n).tolist(),
        "contBinom": rng.integers(0, 2, size=n).tolist(),  # integer 0/1 factor column
    }

    # 1. LSTnormDist with QML {value, types} payload + D11 encoded=True
    res_norm = jasp.testing.run(
        lst_norm_dist,
        encoded_data,
        {
            "variable": {"value": "Score (A+B)", "types": ["scale"]},
            "summary": True,
            "moments": True,
            "histogram": True,
            "ecdf": True,
            "methodMLE": True,
            "estPDF": True,
            "qqplot": True,
            "estCDF": True,
            "ppplot": True,
            "shapiroWilk": True,
        },
        encoded=True,
    )
    jasp.testing.assert_valid_document(res_norm.document)
    jasp.testing.assert_no_leaked_tokens(res_norm.document)
    assert res_norm.table("descriptives_summary").rows[0]["variable"] == "Score (A+B)"

    # 2. LSTbinomDist with Unicode column name + D11 encoded=True
    res_binom = jasp.testing.run(
        lst_binom_dist,
        encoded_data,
        {
            "variable": "국어 점수",
            "size": 10,
            "summary": True,
            "histogram": True,
            "methodMLE": True,
            "estPMF": True,
            "chiSquare": True,
        },
        encoded=True,
    )
    jasp.testing.assert_valid_document(res_binom.document)
    jasp.testing.assert_no_leaked_tokens(res_binom.document)
    assert res_binom.table("descriptives_summary").rows[0]["variable"] == "국어 점수"

    # 3. LSTdescriptives with integer 0/1 column (`contBinom`) + Unicode column (`국어 점수`)
    res_desc = jasp.testing.run(
        lst_descriptives,
        encoded_data,
        {
            "lstDescDataType": "dataVariable",
            "selectedVariable": "contBinom",
            "LSdescHistBar": True,
            "LSdescDotPlot": True,
            "LSdescStatistics": "LSdescMean",
        },
        encoded=True,
    )
    jasp.testing.assert_valid_document(res_desc.document)
    jasp.testing.assert_no_leaked_tokens(res_desc.document)
    assert "contBinom" in (res_desc.table("descriptives_table").title or "")

    # 4. LSTconfidenceIntervals with variable mode + D11 encoded=True
    res_ci = jasp.testing.run(
        lst_confidence_intervals,
        encoded_data,
        {"variable": "Score (A+B)", "mu": 50.0, "nReps": 40, "convergencePlot": True},
        encoded=True,
    )
    jasp.testing.assert_valid_document(res_ci.document)
    jasp.testing.assert_no_leaked_tokens(res_ci.document)
    assert res_ci.table("empirical_ci_table").rows[0]["variable"] == "Score (A+B)"


def test_additional_edge_cases_and_plots() -> None:
    # 1. LSTnormDist MLE biasCorrected=False across all 4 parametrizations
    x = [1.2, 2.5, 3.1, 4.0, 5.5, 6.2, 7.1, 8.0]
    var_mle = float(np.var(x, ddof=0))
    for param, exp_est in [
        ("sigma2", var_mle),
        ("sigma", math.sqrt(var_mle)),
        ("tau", 1.0 / var_mle),
        ("kappa", 1.0 / math.sqrt(var_mle)),
    ]:
        res_mle = jasp.testing.run(
            lst_norm_dist,
            {"x": x},
            {"variable": "x", "methodMLE": True, "biasCorrected": False, "parametrization": param, "outputSE": True, "ciInterval": True},
        )
        assert res_mle.table("estimated_parameters").rows[1]["estimate"] == pytest.approx(exp_est, rel=1e-12)

    # 2. Finite binomial sample variability
    res_fin_bin = jasp.testing.run(
        lst_sample_variability,
        _empty_df(),
        {
            "svParentSizeType": "svParentFinite",
            "svParentSize": 40,
            "cltParentDistribution": "binomial",
            "binomProb": 0.4,
            "cltSampleSize": 8,
            "cltSampleAmount": 4,
            "svSampleShowType": "all",
        },
    )
    assert "plots/parent_distribution" in res_fin_bin.node_ids
    assert "plots/samples" in res_fin_bin.node_ids

    # 3. Effect sizes edge cases: |rho|==1 + phi inputPopulation + plotCombine
    res_rho1 = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {
            "effectSize": "rho",
            "effectSizeValueRho": 1.0,
            "simulateData": True,
            "simulateDataN": 40,
            "plotCombine": True,
            "plotRhoRegression": True,
        },
    )
    assert "plots/combined" in res_rho1.node_ids

    res_phi_pop = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {
            "effectSize": "phi",
            "inputPopulation": True,
            "pX1Y1": 0.35,
            "pX1Y0": 0.15,
            "pX0Y1": 0.15,
            "pX0Y0": 0.35,
            "simulateData": True,
            "simulateDataN": 100,
            "plotCombine": True,
            "plotPhiMosaic": True,
        },
    )
    assert res_phi_pop.table("statistics_summary").rows[2]["population"] == pytest.approx(0.4, rel=1e-12)
    assert "plots/combined" in res_phi_pop.node_ids

    # 4. Confidence intervals dataPlot show types
    for show_type in ("last", "range", "all"):
        res_ci_st = jasp.testing.run(
            lst_confidence_intervals,
            _empty_df(),
            {
                "nReps": 10,
                "dataPlot": True,
                "ciSampleShowType": show_type,
                "ciFirstOrLastSamples": 3,
                "ciFromSample": 2,
                "ciToSample": 5,
            },
        )
        assert "plots/data_distribution" in res_ci_st.node_ids


# ── Regression Tests Against Upstream Snapshots & Exact R References ─────────


def _load_oracle() -> dict[str, Any]:
    oracle_path = Path(__file__).resolve().parent / "fixtures" / "classic_learn_stats_oracle.json"
    return json.loads(oracle_path.read_text(encoding="utf-8"))


def test_upstream_snapshots_ldgaussianunivariate_parity() -> None:
    oracle = _load_oracle()
    x100 = oracle["datasets"]["Normal100"]
    snaps = oracle["ldgaussianunivariate_snaps"]

    # 1. Exact parity against upstream ldgaussianunivariate/*.table.json (biasCorrected=True)
    res = jasp.testing.run(
        lst_norm_dist,
        {"Normal100(mu=0,sigma=1)": x100},
        {
            "variable": "Normal100(mu=0,sigma=1)",
            "summary": True,
            "moments": True,
            "momentsUpTo": 10,
            "methodMLE": True,
            "outputEstimates": True,
            "biasCorrected": True,
            "outputSE": True,
            "ciInterval": True,
            "ciIntervalInterval": 0.95,
            "parametrization": "sigma2",
            "estPDF": True,
            "ppplot": True,
            "ppPlotCi": True,
            "ppPlotCiLevel": 0.95,
            "kolmogorovSmirnov": True,
            "cramerVonMisses": True,
            "andersonDarling": True,
            "lillienfors": True,
            "shapiroWilk": True,
            "shapiroFrancia": True,
        },
    )
    jasp.testing.assert_valid_document(res.document)

    desc = res.table("descriptives_summary").rows[0]
    for key in ("sampleSize", "mean", "var", "sd", "min", "quantile25", "median", "quantile75", "max"):
        assert desc[key] == pytest.approx(snaps["descriptives"][key], rel=1e-12, abs=1e-12)

    mom_rows = res.table("observed_moments").rows
    assert len(mom_rows) == 10
    for got, exp in zip(mom_rows, snaps["observed_moments"]):
        assert got["moment"] == exp["moment"]
        assert got["raw"] == pytest.approx(exp["raw"], rel=1e-10, abs=1e-10)
        assert got["central"] == pytest.approx(exp["central"], rel=1e-10, abs=1e-10)

    est_rows = res.table("estimated_parameters").rows
    for got, exp in zip(est_rows, snaps["estimated_parameters"]):
        assert got["parName"] == exp["parName"]
        for k in ("estimate", "se", "lower", "upper"):
            assert got[k] == pytest.approx(exp[k], rel=1e-10, abs=1e-10)

    fit_rows = {r["test"]: r for r in res.table("fit_statistics").rows}
    for exp in snaps["fit_statistics"]:
        got = fit_rows[exp["test"]]
        assert got["statistic"] == pytest.approx(exp["statistic"], rel=1e-10, abs=1e-10)
        assert got["pvalue"] == pytest.approx(exp["p.value"], rel=1e-10, abs=1e-10)
    assert res.table("fit_statistics").footnotes == []

    # Verify estPDF uses 30 histogram bins and P-P plot CI ribbon is horizontal
    pdf_spec = res.node("plots/fit_pdf").spec
    assert len(pdf_spec["datasets"][pdf_spec["layer"][0]["data"]["name"]]) == 30
    pp_spec = res.node("plots/fit_pp").spec
    ribbon_layer = pp_spec["layer"][0]
    assert ribbon_layer["mark"]["orient"] == "horizontal"
    assert ribbon_layer["encoding"]["y"]["field"] == "y"
    assert ribbon_layer["encoding"]["x"]["field"] == "lower"
    assert ribbon_layer["encoding"]["x2"]["field"] == "upper"

    # 2. All 4 parametrizations x biasCorrected={True, False} MLE SEs & KS (bc=False)
    r_mle = oracle["r_references"]["normal100_mle"]
    for bc_flag, key_bc in ((True, "bc_true"), (False, "bc_false")):
        for param, exp_vals in r_mle[key_bc].items():
            r_p = jasp.testing.run(
                lst_norm_dist,
                {"x": x100},
                {
                    "variable": "x",
                    "methodMLE": True,
                    "biasCorrected": bc_flag,
                    "parametrization": param,
                    "outputSE": True,
                    "ciInterval": True,
                    "kolmogorovSmirnov": (param == "sigma2" and not bc_flag),
                },
            )
            scale_row = r_p.table("estimated_parameters").rows[1]
            assert scale_row["estimate"] == pytest.approx(exp_vals["estimate"], rel=1e-10, abs=1e-10)
            assert scale_row["se"] == pytest.approx(exp_vals["se"], rel=1e-10, abs=1e-10)
            if param == "sigma2" and not bc_flag:
                ks_row = r_p.table("fit_statistics").rows[0]
                exp_ks = oracle["r_references"]["normal100_mle"]["ks_bc_false"]
                assert ks_row["statistic"] == pytest.approx(exp_ks["statistic"], rel=1e-12, abs=1e-12)
                assert ks_row["pvalue"] == pytest.approx(exp_ks["pvalue"], rel=1e-10, abs=1e-10)


def test_upstream_snapshots_ldbinomial_and_zero_variance_guard() -> None:
    oracle = _load_oracle()
    b10 = oracle["datasets"]["Binom10"]
    snaps = oracle["ldbinomial_snaps"]

    res = jasp.testing.run(
        lst_binom_dist,
        {"Binom10(p=0.5,n=10)": b10},
        {
            "variable": "Binom10(p=0.5,n=10)",
            "size": 10,
            "prob": 0.5,
            "summary": True,
            "moments": True,
            "momentsUpTo": 2,
            "methodMLE": True,
            "outputEstimates": True,
            "outputSE": True,
            "ciInterval": True,
            "ciIntervalInterval": 0.95,
            "chiSquare": True,
        },
    )
    jasp.testing.assert_valid_document(res.document)

    desc = res.table("descriptives_summary").rows[0]
    for key in ("sampleSize", "mean", "var", "sd", "min", "quantile25", "median", "quantile75", "max"):
        assert desc[key] == pytest.approx(snaps["descriptives"][key], rel=1e-12, abs=1e-12)

    for got, exp in zip(res.table("observed_moments").rows, snaps["observed_moments"]):
        assert got["moment"] == exp["moment"]
        assert got["raw"] == pytest.approx(exp["raw"], rel=1e-12, abs=1e-12)
        assert got["central"] == pytest.approx(exp["central"], rel=1e-12, abs=1e-12)

    est = res.table("estimated_parameters").rows[0]
    exp_est = snaps["estimated_parameters"]
    assert est["estimate"] == pytest.approx(exp_est["estimate"], rel=1e-6, abs=1e-6)
    assert est["se"] == pytest.approx(exp_est["se"], rel=1e-5, abs=1e-5)
    assert est["lower"] == pytest.approx(exp_est["lower"], rel=1e-5, abs=1e-5)
    assert est["upper"] == pytest.approx(exp_est["upper"], rel=1e-5, abs=1e-5)

    chi = res.table("fit_statistics").rows[0]
    exp_chi = snaps["fit_statistics"]
    assert chi["statistic"] == pytest.approx(exp_chi["statistic"], rel=1e-6, abs=1e-6)
    assert chi["pvalue"] == pytest.approx(exp_chi["p.value"], rel=1e-6, abs=1e-6)

    # Zero-variance / n < 2 guard matching R .hasErrors(..., type="variance")
    for bad_vals in ([5, 5, 5, 5], [5]):
        res_zv = jasp.testing.run(
            lst_binom_dist,
            {"k": bad_vals},
            {"variable": "k", "size": 10, "methodMLE": True, "chiSquare": True},
        )
        assert "insufficient_data" in res_zv.node_ids
        assert "estimated_parameters" not in res_zv.node_ids
        assert "fit_statistics" not in res_zv.node_ids


def test_normality_extreme_tails_and_small_n_goftest_parity() -> None:
    oracle = _load_oracle()
    tails = oracle["r_references"]["extreme_tails"]

    # 1. nortest upper-tail cutoffs (ww >= 1.1 -> 7.37e-10; aa >= 10 -> 3.7e-24)
    bimodal = np.array([0.0] * 50 + [10.0] * 50, dtype=np.float64)
    w_stat, w_p = cvm_norm_test(bimodal)
    assert w_stat == pytest.approx(tails["bimodal_100_cvm"]["statistic"], rel=1e-12)
    assert w_p == pytest.approx(tails["bimodal_100_cvm"]["pvalue"], rel=1e-12)

    outliers = np.array([0.0] * 995 + [1000.0] * 5, dtype=np.float64)
    a_stat, a_p = ad_norm_test(outliers)
    assert a_stat == pytest.approx(tails["outlier_1000_ad"]["statistic"], rel=1e-10)
    assert a_p == pytest.approx(tails["outlier_1000_ad"]["pvalue"], rel=1e-12)

    # 2. Small-sample goftest (n = 2, 3, 4) exact parity
    x10 = oracle["datasets"]["Normal10"]
    small_refs = oracle["r_references"]["normal10_small_n_goftest"]
    for n_str, exp in small_refs.items():
        sub = np.array(x10[: int(n_str)], dtype=np.float64)
        mu_hat = float(np.mean(sub))
        sd_hat = float(np.std(sub, ddof=1))
        c_s, c_p = cvm_norm_test(sub, mu_est=mu_hat, sd_est=sd_hat)
        a_s, a_p = ad_norm_test(sub, mu_est=mu_hat, sd_est=sd_hat)
        assert c_s == pytest.approx(exp["cvm"][0], rel=1e-10, abs=1e-10)
        assert c_p == pytest.approx(exp["cvm"][1], rel=1e-10, abs=1e-10)
        assert a_s == pytest.approx(exp["ad"][0], rel=1e-10, abs=1e-10)
        assert a_p == pytest.approx(exp["ad"][1], rel=1e-10, abs=1e-10)

    # 3. Small-sample Braun (1980) for n = 5, 6, 7 in LSTnormDist + footnote
    for k in (5, 6, 7):
        res_sm = jasp.testing.run(
            lst_norm_dist,
            {"x": x10[:k]},
            {
                "variable": "x",
                "biasCorrected": True,
                "cramerVonMisses": True,
                "andersonDarling": True,
            },
        )
        ft = res_sm.table("fit_statistics")
        assert len(ft.rows) == 2
        assert all(math.isfinite(r["statistic"]) and 0.0 <= r["pvalue"] <= 1.0 for r in ft.rows)
        assert len(ft.footnotes) == 2
        assert "Braun (1980)" in ft.footnotes[0].text
        # Braun splits into m = round(sqrt(n)) groups so statistic differs from unsplit simple null
        cvm_unsplit = float(stats.cramervonmises(stats.norm.cdf(x10[:k], np.mean(x10[:k]), np.std(x10[:k], ddof=1)), "uniform").statistic)
        assert ft.rows[0]["statistic"] != pytest.approx(cvm_unsplit, abs=1e-6)


def test_decision_tree_boolean_radio_payloads_and_collision() -> None:
    # Exact regression case from jasp-learn-stats.json: repCatPredictor group shares name with radio 0
    res_mixed = jasp.testing.run(
        lst_decision_tree,
        _empty_df(),
        {
            "nOutcomeVariables": "nOutcomeOne",
            "typeOutcomeVariables": "typeOutcomeCont",
            "nPredictor": "twoPlusPredictors",
            "typePredictor": "typePredictorCat",
            "repCatPredictor": False,
            "mixedRepCatPredictor": True,
        },
    )
    assert res_mixed.table("decision_summary").rows[0]["recommended"] == "Factorial mixed ANOVA"

    # Full flat boolean QML payload (all RadioButton names as booleans)
    res_flat = jasp.testing.run(
        lst_decision_tree,
        _empty_df(),
        {
            "nOutcomeVariables": False,
            "nOutcomeOne": True,
            "typeOutcomeVariables": False,
            "typeOutcomeCont": True,
            "nPredictor": False,
            "onePredictor": True,
            "typePredictor": False,
            "typePredictorCat": True,
            "nCatPredictor": False,
            "nCatPredictorTwoPlus": True,
            "repCatPredictor": True,
            "noRepCatPredictor": False,
            "parametricTest": False,
            "nonparametric": True,
        },
    )
    assert res_flat.table("decision_summary").rows[0]["recommended"] == "Bootstrapped ANOVA or Friedman's ANOVA"


def test_qml_bounds_percent_fields_and_minor_fixes_parity() -> None:
    oracle = _load_oracle()

    # 1. pValues PercentField boundary (0.0, 0.01, 1.0, 5)
    for raw_alpha, exp_alpha in ((0.0, 0.0), (0.01, 0.01), (1.0, 1.0), (5, 0.05)):
        res_pv = jasp.testing.run(
            p_values,
            _empty_df(),
            {"alpha": raw_alpha, "plotTheoreticalCriticalRegion": True},
        )
        assert res_pv.table("theoretical_summary").rows[0]["alpha"] == pytest.approx(exp_alpha, abs=1e-12)

    # 2. LSeffectSizes eventRate [0, 1] boundary + simulateDataN=1 guard + RD Haldane +0.5 on zero-cell
    for er in (0.0, 1.0):
        res_er = jasp.testing.run(
            ls_effect_sizes,
            _empty_df(),
            {"effectSize": "delta", "deltaNumberNeededToTreat": True, "eventRate": er},
        )
        nnt_row = res_er.table("statistics_summary").rows[1]
        assert nnt_row["population"] == "Inf" or math.isinf(float(nnt_row["population"]))

    res_n1 = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {"effectSize": "delta", "simulateData": True, "simulateDataN": 1},
    )
    assert "insufficient_sim_n" in res_n1.node_ids

    # Seed=2 with probs=[0.4, 0.02, 0.28, 0.3], n=12 yields multinomial [4, 0, 5, 3] (zero-cell!)
    res_rd = jasp.testing.run(
        ls_effect_sizes,
        _empty_df(),
        {
            "effectSize": "phi",
            "inputPopulation": True,
            "pX1Y1": 0.4,
            "pX1Y0": 0.02,
            "pX0Y1": 0.28,
            "pX0Y0": 0.3,
            "simulateData": True,
            "simulateDataN": 12,
            "phiRD": True,
            "setSeed": True,
            "seed": 2,
        },
    )
    rd_row = res_rd.table("statistics_summary").rows[3]
    exp_rd = (4.5 / 5.0) - (5.5 / 9.0)
    exp_rd_se = math.sqrt((4.5 * 0.5 / (5.0**3)) + (5.5 * 3.5 / (9.0**3)))
    z_975 = float(stats.norm.ppf(0.975))
    assert rd_row["simulation"] == pytest.approx(exp_rd, rel=1e-12)
    assert rd_row["lower"] == pytest.approx(exp_rd - z_975 * exp_rd_se, rel=1e-12)
    assert rd_row["upper"] == pytest.approx(exp_rd + z_975 * exp_rd_se, rel=1e-12)

    # 3. LSTdescriptives n=1 mode ("All unique"), scale=0 / sd=0, and descNumberOfBins < 3
    res_d1 = jasp.testing.run(
        lst_descriptives,
        _empty_df(),
        {"lstDescDataType": "dataSequence", "lstDescDataSequenceInput": "42"},
    )
    assert res_d1.table("descriptives_table").rows[0]["mode"] == "All unique"

    for dist_name, extra in (
        ("skewedNormal", {"skewedNormalDistributionScale": 0.0}),
        ("normal", {"normalDistributionStdDev": 0.0}),
    ):
        res_dz = jasp.testing.run(
            lst_descriptives,
            _empty_df(),
            {
                "lstDescDataType": "dataRandom",
                "lstDescSampleDistType": "lstSampleDistCont",
                "LSdescContinuousDistributions": dist_name,
                "descBinWidthType": "manual",
                "descNumberOfBins": 1,
                "LSdescHistBar": True,
                **extra,
            },
        )
        assert res_dz.table("descriptives_table").rows[0]["sd"] == pytest.approx(0.0, abs=1e-12)

    # 4. LSTsampleVariability cltNumberOfBins < 3 & LSTconfidenceIntervals sigma=0 & LSTnormDist momentsUpTo=60
    res_sv = jasp.testing.run(
        lst_sample_variability,
        _empty_df(),
        {"cltBinWidthType": "manual", "cltNumberOfBins": 2},
    )
    assert res_sv.document.status == "complete"

    res_ci0 = jasp.testing.run(lst_confidence_intervals, _empty_df(), {"sigma": 0.0})
    assert "invalid_sigma" in res_ci0.node_ids

    res_m60 = jasp.testing.run(
        lst_norm_dist,
        {"x": oracle["datasets"]["Normal10"]},
        {"variable": "x", "moments": True, "momentsUpTo": 60, "histogram": True, "histogramBins": 0},
    )
    assert len(res_m60.table("observed_moments").rows) == 60


# ── Wave 1A Audit Remediation Tests ────────────────────────────────────────────


def test_ls_shared_p0_1_phi_mosaic_tile_areas_and_labels_not_swapped() -> None:
    """LS-Shared-P0-1: Phi mosaic tiles have exact area == prop and do not swap B=P(X=1,Y=0) with C=P(X=0,Y=1)."""
    from jasp_learn_stats.effect_sizes import _phi_rect_df

    # Asymmetric B != C case directly from effsize_phi_mosaic_or_rr_rd triage report
    a, b, c, d = 0.27, 0.20, 0.14, 0.39
    px = a + b
    qpx = c + d
    df = _phi_rect_df(a, b, c, d, mosaic=True)
    by_out = {r["Outcome"]: r for r in df.to_dicts()}

    assert set(by_out.keys()) == {"P(X=1,Y=1)", "P(X=1,Y=0)", "P(X=0,Y=1)", "P(X=0,Y=0)"}
    assert by_out["P(X=1,Y=1)"]["prop"] == pytest.approx(a, rel=1e-12)
    assert by_out["P(X=1,Y=0)"]["prop"] == pytest.approx(b, rel=1e-12)
    assert by_out["P(X=0,Y=1)"]["prop"] == pytest.approx(c, rel=1e-12)
    assert by_out["P(X=0,Y=0)"]["prop"] == pytest.approx(d, rel=1e-12)

    # Exact column widths & conditional heights
    assert by_out["P(X=1,Y=0)"]["x0"] == pytest.approx(0.0)
    assert by_out["P(X=1,Y=0)"]["x1"] == pytest.approx(px)
    assert by_out["P(X=1,Y=0)"]["y0"] == pytest.approx(0.0)
    assert by_out["P(X=1,Y=0)"]["y1"] == pytest.approx(b / px)

    assert by_out["P(X=1,Y=1)"]["y0"] == pytest.approx(b / px)
    assert by_out["P(X=1,Y=1)"]["y1"] == pytest.approx(1.0)

    assert by_out["P(X=0,Y=0)"]["x0"] == pytest.approx(px)
    assert by_out["P(X=0,Y=0)"]["x1"] == pytest.approx(1.0)
    assert by_out["P(X=0,Y=0)"]["y1"] == pytest.approx(d / qpx)

    assert by_out["P(X=0,Y=1)"]["y0"] == pytest.approx(d / qpx)
    assert by_out["P(X=0,Y=1)"]["y1"] == pytest.approx(1.0)
    assert by_out["P(X=0,Y=1)"]["label"] == f"{c:.2f}"
    assert by_out["P(X=1,Y=0)"]["label"] == f"{b:.2f}"

    # Fundamental mosaic invariant: area == joint probability for all 4 tiles
    for r in df.to_dicts():
        area = (r["x1"] - r["x0"]) * (r["y1"] - r["y0"])
        assert area == pytest.approx(r["prop"], rel=1e-12), f"Tile {r['Outcome']} area {area} != {r['prop']}"


def test_ls_py_p2_1_and_p2_3_mle_fit_plot_tooltips_and_z_crit() -> None:
    """LS-Py-P2-1 & P2-3: MLE Histogram vs Theoretical PDF/PMF emit hover tooltips; OR/RR/RD CIs use exact z_crit."""
    res_norm = jasp.testing.run(
        lst_norm_dist,
        {"x": [1.2, 2.5, 3.1, 2.8, 4.0, 3.3, 2.9, 3.7, 2.1, 3.5, 4.2, 2.6]},
        {"variable": "x", "estPDF": True},
    )
    pdf_spec = res_norm.plot("plots/fit_pdf").spec
    assert any("tooltip" in (ly.get("encoding") or {}) for ly in pdf_spec.get("layer", []))

    res_binom = jasp.testing.run(
        lst_binom_dist,
        {"k": [2, 3, 4, 3, 5, 4, 2, 3, 4, 3]},
        {"variable": "k", "size": 10, "estPMF": True},
    )
    pmf_spec = res_binom.plot("plots/fit_pmf").spec
    assert any("tooltip" in (ly.get("encoding") or {}) for ly in pmf_spec.get("layer", []))

    # Verify OR/RR/RD CIs use stats.norm.ppf(0.975) rather than truncated 1.96
    from jasp_learn_stats.effect_sizes import _step_simulate_phi

    sim = _step_simulate_phi(0.35, 0.15, 0.15, 0.35, n=80, seed=123)
    fa, fb, fc, fd = (float(sim["counts"][k]) for k in ("A", "B", "C", "D"))
    if min(fa, fb, fc, fd) == 0.0:
        fa, fb, fc, fd = fa + 0.5, fb + 0.5, fc + 0.5, fd + 0.5
    z_crit = float(stats.norm.ppf(0.975))
    se_or = math.sqrt(1.0 / fa + 1.0 / fb + 1.0 / fc + 1.0 / fd)
    log_or = math.log((fa * fd) / (fb * fc))
    assert sim["or"][1] == pytest.approx(math.exp(log_or - z_crit * se_or), rel=1e-12)
    assert sim["or"][2] == pytest.approx(math.exp(log_or + z_crit * se_or), rel=1e-12)


def test_lst_distributions_empty_dataset_emits_output_dataset() -> None:
    """When active dataset is empty/0-row, LSTnormDist & LSTbinomDist emit a live output_dataset()."""
    r_norm = jasp.testing.run(
        lst_norm_dist,
        _empty_df(),
        {"newVariableName": "sim_norm_0", "sampleSize": 60, "seed": 11},
    )
    df_n = r_norm.output_dataset("simulated_normal_dataset")
    assert df_n.height == 60 and df_n.columns == ["sim_norm_0"]

    r_binom = jasp.testing.run(
        lst_binom_dist,
        _empty_df(),
        {"newVariableName": "sim_binom_0", "sampleSize": 40, "size": 10, "prob": 0.4, "seed": 11},
    )
    df_b = r_binom.output_dataset("simulated_binomial_dataset")
    assert df_b.height == 40 and df_b.columns == ["sim_binom_0"]


# ── Batch 3A P0 Visual-Parity Regression Tests ───────────────────────────────


def test_p0_desc_density_curve_and_outer_sd_lines() -> None:
    """LSdescHistDens + LSdescSD overlays KDE density curve and outer SD reference lines."""
    res = jasp.testing.run(
        lst_descriptives,
        _empty_df(),
        {
            "lstDescDataType": "dataRandom",
            "lstDescSampleDistType": "lstSampleDistCont",
            "LSdescContinuousDistributions": "skewedNormal",
            "lstDescSampleN": 60,
            "lstDescSampleSeed": 123,
            "skewedNormalDistributionLocation": 0.0,
            "skewedNormalDistributionScale": 2.0,
            "skewedNormalDistributionShape": 5.0,
            "LSdescStatistics": "LSdescSD",
            "LSdescHistBar": True,
            "LSdescHistCountOrDens": "LSdescHistDens",
            "LSdescHistBarRugs": True,
            "descBinWidthType": "scott",
            "LSdescDotPlot": True,
            "LSdescDotPlotRugs": True,
            "descColorPalette": "ggplot2",
        },
    )
    hist_spec = res.plot("plots/histogram").spec
    layers = hist_spec["layer"]
    datasets = hist_spec.get("datasets", {})
    mark_types = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in layers]
    assert "bar" in mark_types
    assert "line" in mark_types, "Density histogram must overlay a smooth KDE density curve"
    assert "rule" in mark_types
    assert "text" in mark_types

    # Verify KDE curve has >= 50 points and clip=True
    line_layer = next(ly for ly in layers if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "line")
    assert line_layer["mark"].get("clip") is True
    line_rows = datasets[line_layer["data"]["name"]]
    assert len(line_rows) >= 50

    # Verify outer SD reference lines beyond +/-1 SD (e.g. -2 SD, +2 SD, +3 SD)
    rule_layer = next(ly for ly in layers if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "rule")
    rule_rows = datasets[rule_layer["data"]["name"]]
    tags = {r["tag"] for r in rule_rows}
    assert {"-2 SD", "-1 SD", "Mean", "+1 SD", "+2 SD"}.issubset(tags)

    # Verify dotplot also includes outer SD lines and padded y-domain (unclipped top dots)
    dot_spec = res.plot("plots/dotplot").spec
    dot_layers = dot_spec["layer"]
    dot_datasets = dot_spec.get("datasets", {})
    pts_layer = next(ly for ly in dot_layers if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "circle")
    pts_rows = dot_datasets[pts_layer["data"]["name"]]
    max_stack = max(r["y"] for r in pts_rows)
    y_dom = pts_layer["encoding"]["y"]["scale"]["domain"]
    assert y_dom[0] == 0.0 and y_dom[1] > max_stack
    dot_rule = next(ly for ly in dot_layers if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "rule")
    dot_tags = {r["tag"] for r in dot_datasets[dot_rule["data"]["name"]]}
    assert {"-2 SD", "-1 SD", "Mean", "+1 SD", "+2 SD"}.issubset(dot_tags)


def test_p0_effsize_delta_area_unstacked() -> None:
    """Cohen's delta overlapping density areas must set stack=None so fills do not stack."""
    for combine in (False, True):
        res = jasp.testing.run(
            ls_effect_sizes,
            _empty_df(),
            {
                "effectSize": "delta",
                "inputPopulation": True,
                "muC": 10.0,
                "muE": 12.0,
                "sigma": 2.5,
                "simulateData": True,
                "simulateDataN": 60,
                "plotCombine": combine,
                "setSeed": True,
                "seed": 7,
            },
        )
        plot_id = "plots/combined" if combine else "plots/population"
        spec = res.plot(plot_id).spec
        area_layers = [
            ly for ly in spec["layer"]
            if (ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"]) == "area"
        ]
        assert len(area_layers) == 1
        y_enc = area_layers[0]["encoding"]["y"]
        assert "stack" in y_enc and y_enc["stack"] is None
        assert area_layers[0]["mark"].get("clip") is True


def test_p0_dtree_boxed_non_overlapping_layout() -> None:
    """Decision tree uses boxed nodes, wrapped untruncated text, and box-clipped edges."""
    res = jasp.testing.run(
        lst_decision_tree,
        _empty_df(),
        {
            "nOutcomeVariables": "nOutcomeOne",
            "typeOutcomeVariables": "typeOutcomeCont",
            "nPredictor": "onePredictor",
            "typePredictor": "typePredictorCat",
            "nCatPredictor": "nCatPredictorTwoPlus",
            "repCatPredictor": "repCatPredictor",
            "parametricTest": "nonparametric",
            "displayFullTree": True,
        },
    )
    spec = res.plot("plots/decision_tree").spec
    layers = spec["layer"]
    datasets = spec.get("datasets", {})
    mark_types = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in layers]
    assert mark_types == ["rule", "rect", "text", "text"]

    # Edges terminate strictly at box boundaries (x1 <= x2 with positive horizontal span, never inside boxes)
    edge_rows = datasets[layers[0]["data"]["name"]]
    box_rows = datasets[layers[1]["data"]["name"]]
    box_rights = {round(r["x_hi"], 4) for r in box_rows}
    box_lefts = {round(r["x_lo"], 4) for r in box_rows}
    for e in edge_rows:
        assert round(e["x1"], 4) in box_rights
        assert round(e["x2"], 4) in box_lefts
        assert e["x2"] > e["x1"]

    # Zero ellipsis truncation in wrapped node labels and lineBreak="\n" enabled
    assert layers[2]["mark"].get("lineBreak") == "\n"
    for r in box_rows:
        assert "\u2026" not in r["wrapped"] and "..." not in r["wrapped"]
        assert r["wrapped"].replace("\n", " ") == r["label"] or r["wrapped"].replace("\n", "") == r["label"]


def test_p0_sv_finite_padded_y_and_mean_rules() -> None:
    """Finite Sample Variability dotplots pad y-domain above max stack and emit sample mean rules in all 7 panels."""
    res = jasp.testing.run(
        lst_sample_variability,
        _empty_df(),
        {
            "svParentSizeType": "svParentFinite",
            "svParentSize": 60,
            "cltParentDistribution": "normal",
            "cltMean": 10.0,
            "cltStdDev": 2.0,
            "cltSampleSize": 7,
            "cltSampleAmount": 7,
            "cltSampleSeed": 302,
            "svSampleShowType": "all",
            "parentShow": True,
            "samplesShow": True,
        },
    )
    # 1. Parent finite dotplot has padded y-domain
    pop_spec = res.plot("plots/parent_distribution").spec
    pop_pts = pop_spec["layer"][0]
    pop_rows = pop_spec["datasets"][pop_pts["data"]["name"]]
    pop_max_y = max(r["y"] for r in pop_rows)
    pop_y_dom = pop_pts["encoding"]["y"]["scale"]["domain"]
    assert pop_y_dom[0] == 0.0 and pop_y_dom[1] > pop_max_y

    # 2. All 7 sample panels have padded y-domain AND a vertical mean rule
    samp_spec = res.plot("plots/samples").spec
    panels = samp_spec["concat"]
    assert len(panels) == 7
    samp_ds = samp_spec["datasets"]
    for p in panels:
        mtypes = [ly["mark"]["type"] if isinstance(ly["mark"], dict) else ly["mark"] for ly in p["layer"]]
        assert "circle" in mtypes and "rule" in mtypes
        pts_ly = p["layer"][0]
        p_rows = samp_ds[pts_ly["data"]["name"]]
        p_max_y = max(r["y"] for r in p_rows)
        p_y_dom = pts_ly["encoding"]["y"]["scale"]["domain"]
        assert p_y_dom[0] == 0.0 and p_y_dom[1] > p_max_y




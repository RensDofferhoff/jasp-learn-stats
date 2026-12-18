"""NEO JASP Python Learn Stats module (`jaspLearnStatsNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .decision_tree import LSTDecisionTreeOptions, lst_decision_tree
from .descriptives import LSTDescriptivesOptions, lst_descriptives
from .distributions import (
    LSTBinomDistOptions,
    LSTNormDistOptions,
    lst_binom_dist,
    lst_norm_dist,
)
from .effect_sizes import LSEffectSizesOptions, ls_effect_sizes
from .inference import (
    LSTConfidenceIntervalsOptions,
    PValuesOptions,
    lst_confidence_intervals,
    p_values,
)
from .sampling import (
    LSTCentralLimitTheoremOptions,
    LSTSampleVariabilityOptions,
    LSTStandardErrorOptions,
    lst_central_limit_theorem,
    lst_sample_variability,
    lst_standard_error,
)

_UI_DIR = Path(str(files("jasp_learn_stats") / "jaspLearnStatsNeo"))

MODULE = jasp.JaspModule(
    name="jaspLearnStatsNeo",
    version="0.1.0",
    analyses={
        "LSTnormDist": lst_norm_dist,
        "LSTbinomDist": lst_binom_dist,
        "LSTcentralLimitTheorem": lst_central_limit_theorem,
        "LSTstandardError": lst_standard_error,
        "LSTdescriptives": lst_descriptives,
        "LSTsampleVariability": lst_sample_variability,
        "pValues": p_values,
        "LSTconfidenceIntervals": lst_confidence_intervals,
        "LSeffectSizes": ls_effect_sizes,
        "LSTdecisionTree": lst_decision_tree,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "LSTBinomDistOptions",
    "LSTCentralLimitTheoremOptions",
    "LSTConfidenceIntervalsOptions",
    "LSTDecisionTreeOptions",
    "LSTDescriptivesOptions",
    "LSEffectSizesOptions",
    "LSTNormDistOptions",
    "LSTSampleVariabilityOptions",
    "LSTStandardErrorOptions",
    "MODULE",
    "PValuesOptions",
    "ls_effect_sizes",
    "lst_binom_dist",
    "lst_central_limit_theorem",
    "lst_confidence_intervals",
    "lst_decision_tree",
    "lst_descriptives",
    "lst_norm_dist",
    "lst_sample_variability",
    "lst_standard_error",
    "p_values",
]

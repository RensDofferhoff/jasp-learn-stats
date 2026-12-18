"""Statistical Test Decision Tree (`LSTdecisionTree`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import altair as alt
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp

from ._common import promote_radio_names, unwrap_qml


class LSTDecisionTreeOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    n_outcome_variables: Literal["nOutcomeOne", "nOutcomeMany"] = Field(
        default="nOutcomeOne", alias="nOutcomeVariables"
    )
    opt_n_outcome_one: bool | None = Field(default=None, alias="nOutcomeOne")
    opt_n_outcome_many: bool | None = Field(default=None, alias="nOutcomeMany")

    type_outcome_variables: Literal["typeOutcomeCont", "typeOutcomeCat"] = Field(
        default="typeOutcomeCont", alias="typeOutcomeVariables"
    )
    opt_type_outcome_cont: bool | None = Field(default=None, alias="typeOutcomeCont")
    opt_type_outcome_cat: bool | None = Field(default=None, alias="typeOutcomeCat")

    n_predictor: Literal["onePredictor", "twoPlusPredictors"] = Field(
        default="onePredictor", alias="nPredictor"
    )
    opt_one_predictor: bool | None = Field(default=None, alias="onePredictor")
    opt_two_plus_predictors: bool | None = Field(default=None, alias="twoPlusPredictors")

    type_predictor: Literal[
        "typePredictorCont", "typePredictorCat", "typePredictorBoth"
    ] = Field(default="typePredictorCat", alias="typePredictor")
    opt_type_predictor_cont: bool | None = Field(default=None, alias="typePredictorCont")
    opt_type_predictor_cat: bool | None = Field(default=None, alias="typePredictorCat")
    opt_type_predictor_both: bool | None = Field(default=None, alias="typePredictorBoth")

    n_cat_predictor: Literal["nCatPredictorTwo", "nCatPredictorTwoPlus"] = Field(
        default="nCatPredictorTwo", alias="nCatPredictor"
    )
    opt_n_cat_two: bool | None = Field(default=None, alias="nCatPredictorTwo")
    opt_n_cat_two_plus: bool | None = Field(default=None, alias="nCatPredictorTwoPlus")

    rep_cat_predictor: Literal[
        "repCatPredictor", "noRepCatPredictor", "mixedRepCatPredictor"
    ] = Field(default="noRepCatPredictor", alias="repCatPredictor")
    opt_no_rep_cat: bool | None = Field(default=None, alias="noRepCatPredictor")
    opt_mixed_rep_cat: bool | None = Field(default=None, alias="mixedRepCatPredictor")

    parametric_test: Literal["parametric", "nonparametric"] = Field(
        default="parametric", alias="parametricTest"
    )
    opt_parametric: bool | None = Field(default=None, alias="parametric")
    opt_nonparametric: bool | None = Field(default=None, alias="nonparametric")

    display_full_tree: bool = Field(default=True, alias="displayFullTree")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = {k: unwrap_qml(v) for k, v in data.items()}
        promote_radio_names(out, "nOutcomeVariables", ("nOutcomeOne", "nOutcomeMany"), default="nOutcomeOne")
        promote_radio_names(out, "typeOutcomeVariables", ("typeOutcomeCont", "typeOutcomeCat"), default="typeOutcomeCont")
        promote_radio_names(out, "nPredictor", ("onePredictor", "twoPlusPredictors"), default="onePredictor")
        promote_radio_names(out, "typePredictor", ("typePredictorCont", "typePredictorCat", "typePredictorBoth"), default="typePredictorCat")
        promote_radio_names(out, "nCatPredictor", ("nCatPredictorTwo", "nCatPredictorTwoPlus"), default="nCatPredictorTwo")
        promote_radio_names(out, "repCatPredictor", ("repCatPredictor", "noRepCatPredictor", "mixedRepCatPredictor"), default="noRepCatPredictor")
        promote_radio_names(out, "parametricTest", ("parametric", "nonparametric"), default="parametric")
        return out


@dataclass(frozen=True)
class DecisionPath:
    key: tuple[str, ...]
    parametric: str
    nonparametric: str | None
    jasp_module: str


_DECISION_PATHS: tuple[DecisionPath, ...] = (
    DecisionPath(
        ("One", "Continuous", "One", "Continuous"),
        "Pearson correlation or regression",
        "Bootstrap correlation/regression, Spearman correlation, Kendall's tau",
        "Regression -> Correlation / Linear Regression",
    ),
    DecisionPath(
        ("One", "Continuous", "One", "Categorical", "Two", "Same"),
        "Dependent t-test",
        "Bootstrapped t-test or Wilcoxon matched-pairs test",
        "T-Tests -> Paired Samples T-Test",
    ),
    DecisionPath(
        ("One", "Continuous", "One", "Categorical", "Two", "Different"),
        "Independent t-test or Point-biserial correlation",
        "Bootstrapped t-test or Mann-Whitney Test",
        "T-Tests -> Independent Samples T-Test",
    ),
    DecisionPath(
        ("One", "Continuous", "One", "Categorical", "More than two", "Same"),
        "One-way repeated measures ANOVA",
        "Bootstrapped ANOVA or Friedman's ANOVA",
        "ANOVA -> Repeated Measures ANOVA",
    ),
    DecisionPath(
        ("One", "Continuous", "One", "Categorical", "More than two", "Different"),
        "One-way independent ANOVA",
        "Robust ANOVA or Kruskal-Wallis test",
        "ANOVA -> ANOVA",
    ),
    DecisionPath(
        ("One", "Continuous", "Two or more", "Continuous"),
        "Multiple regression",
        "Bootstrapped multiple regression",
        "Regression -> Linear Regression",
    ),
    DecisionPath(
        ("One", "Continuous", "Two or more", "Categorical", "Same"),
        "Factorial repeated measures ANOVA",
        "Robust factorial repeated measures ANOVA",
        "ANOVA -> Repeated Measures ANOVA",
    ),
    DecisionPath(
        ("One", "Continuous", "Two or more", "Categorical", "Different"),
        "Independent factorial ANOVA / multiple regression",
        "Robust independent factorial ANOVA / multiple regression",
        "ANOVA -> ANOVA / Regression -> Linear Regression",
    ),
    DecisionPath(
        ("One", "Continuous", "Two or more", "Categorical", "Both"),
        "Factorial mixed ANOVA",
        "Robust factorial mixed ANOVA",
        "ANOVA -> Repeated Measures ANOVA",
    ),
    DecisionPath(
        ("One", "Continuous", "Two or more", "Both"),
        "Multiple regression / ANCOVA",
        "Robust ANCOVA / bootstrapped regression",
        "ANOVA -> ANCOVA / Regression -> Linear Regression",
    ),
    DecisionPath(
        ("One", "Categorical", "One", "Continuous"),
        "Logistic regression or biserial/point-biserial correlation",
        None,
        "Regression -> Logistic Regression",
    ),
    DecisionPath(
        ("One", "Categorical", "One", "Categorical", "Different"),
        "Pearson chi-square or likelihood ratio",
        None,
        "Frequencies -> Contingency Tables",
    ),
    DecisionPath(
        ("One", "Categorical", "Two or more", "Continuous"),
        "Logistic regression",
        None,
        "Regression -> Logistic Regression",
    ),
    DecisionPath(
        ("One", "Categorical", "Two or more", "Categorical", "Different"),
        "Loglinear analysis",
        None,
        "Frequencies -> Log-Linear Regression",
    ),
    DecisionPath(
        ("One", "Categorical", "Two or more", "Both", "Different"),
        "Logistic regression",
        None,
        "Regression -> Logistic Regression",
    ),
    DecisionPath(
        ("Two or more", "Continuous", "One", "Categorical"),
        "MANOVA",
        None,
        "ANOVA -> MANOVA",
    ),
    DecisionPath(
        ("Two or more", "Continuous", "Two or more", "Categorical"),
        "Factorial MANOVA",
        None,
        "ANOVA -> MANOVA",
    ),
    DecisionPath(
        ("Two or more", "Continuous", "Two or more", "Both"),
        "MANCOVA",
        None,
        "ANOVA -> MANOVA",
    ),
)

_PATH_MAP: dict[tuple[str, ...], DecisionPath] = {p.key: p for p in _DECISION_PATHS}


def _selected_option_key(opts: LSTDecisionTreeOptions) -> tuple[str, ...] | None:
    """Mirror `.getSelectedOptions` in `LSTdecisionTree.R` exactly."""
    parts: list[str] = []

    # Q1: outcome count
    parts.append("One" if opts.n_outcome_variables == "nOutcomeOne" else "Two or more")

    # Q2: outcome type
    if opts.type_outcome_variables == "typeOutcomeCont":
        parts.append("Continuous")
    elif opts.n_outcome_variables == "nOutcomeOne":
        parts.append("Categorical")
    else:
        return None

    # Q3: predictor count
    parts.append("One" if opts.n_predictor == "onePredictor" else "Two or more")

    # Q4: predictor type
    if opts.type_predictor == "typePredictorCont":
        if opts.n_outcome_variables != "nOutcomeOne":
            return None
        parts.append("Continuous")
    elif opts.type_predictor == "typePredictorCat":
        parts.append("Categorical")
    elif opts.type_predictor == "typePredictorBoth":
        if opts.n_predictor != "twoPlusPredictors":
            return None
        parts.append("Both")

    # Q5: number of categories (only 1 categorical predictor + 1 continuous outcome)
    if (
        opts.type_predictor == "typePredictorCat"
        and opts.n_predictor == "onePredictor"
        and opts.n_outcome_variables == "nOutcomeOne"
        and opts.type_outcome_variables == "typeOutcomeCont"
    ):
        parts.append("Two" if opts.n_cat_predictor == "nCatPredictorTwo" else "More than two")

    # Q6: repeated/independent categories
    if (opts.type_predictor == "typePredictorCat" and opts.n_outcome_variables == "nOutcomeOne") or (
        opts.type_outcome_variables == "typeOutcomeCat" and opts.type_predictor == "typePredictorBoth"
    ):
        if opts.rep_cat_predictor == "repCatPredictor":
            if opts.type_outcome_variables != "typeOutcomeCont":
                return None
            parts.append("Same")
        elif opts.rep_cat_predictor == "mixedRepCatPredictor":
            if opts.n_predictor != "twoPlusPredictors" or opts.type_outcome_variables != "typeOutcomeCont":
                return None
            parts.append("Both")
        else:
            parts.append("Different")

    return tuple(parts)


def _build_decision_tree_chart(active_path: DecisionPath, is_nonparam: bool) -> alt.LayerChart:
    """Build a theme-free horizontal hierarchical tree diagram highlighting the active decision path."""
    # Assign leaf rows 0..N-1 cleanly and position internal nodes at mean y of their leaves.
    node_leaves: dict[tuple[str, ...], list[int]] = {}
    for row_idx, dp in enumerate(_DECISION_PATHS):
        for depth in range(1, len(dp.key) + 1):
            prefix = dp.key[:depth]
            node_leaves.setdefault(prefix, []).append(row_idx)

    active_prefixes = {active_path.key[:d] for d in range(1, len(active_path.key) + 1)}
    max_depth = 6  # Q1..Q6 depth -> 0..5, Parametric -> 6, Non-param -> 7

    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    edge_id = 0

    for prefix, leaf_indices in node_leaves.items():
        x_pos = len(prefix) - 1
        y_pos = sum(leaf_indices) / float(len(leaf_indices))
        is_act = prefix in active_prefixes
        node_rows.append(
            {
                "x": float(x_pos),
                "y": float(y_pos),
                "label": prefix[-1],
                "status": "Selected Path" if is_act else "Other Paths",
            }
        )
        if len(prefix) > 1:
            parent = prefix[:-1]
            p_leaves = node_leaves[parent]
            py = sum(p_leaves) / float(len(p_leaves))
            px = float(len(parent) - 1)
            est = "Selected Path" if is_act else "Other Paths"
            edge_rows.append({"eid": edge_id, "x": px, "y": py, "status": est})
            edge_rows.append({"eid": edge_id, "x": float(x_pos), "y": float(y_pos), "status": est})
            edge_id += 1

    # Add leaf parametric & optional non-parametric test nodes
    for row_idx, dp in enumerate(_DECISION_PATHS):
        y_pos = float(row_idx)
        parent_x = float(len(dp.key) - 1)
        is_row_act = dp.key == active_path.key
        param_x = float(max_depth)
        param_act = is_row_act
        p_status = "Selected Path" if param_act else "Other Paths"
        node_rows.append({"x": param_x, "y": y_pos, "label": dp.parametric, "status": p_status})
        edge_rows.append({"eid": edge_id, "x": parent_x, "y": y_pos, "status": p_status})
        edge_rows.append({"eid": edge_id, "x": param_x, "y": y_pos, "status": p_status})
        edge_id += 1

        if dp.nonparametric is not None:
            np_x = float(max_depth + 1.35)
            np_act = is_row_act and is_nonparam
            np_status = "Selected Path" if np_act else "Other Paths"
            node_rows.append({"x": np_x, "y": y_pos, "label": dp.nonparametric, "status": np_status})
            edge_rows.append({"eid": edge_id, "x": param_x, "y": y_pos, "status": np_status})
            edge_rows.append({"eid": edge_id, "x": np_x, "y": y_pos, "status": np_status})
            edge_id += 1

    # Stage headers across top
    headers = [
        (0.0, "Outcome N"),
        (1.0, "Outcome Type"),
        (2.0, "Predictors N"),
        (3.0, "Predictor Type"),
        (4.0, "Categories / Design"),
        (5.0, "Design"),
        (float(max_depth), "Parametric Test"),
        (float(max_depth + 1.35), "Non-parametric Alternative"),
    ]
    hdr_df = pl.DataFrame(
        [{"x": hx, "y": -0.9, "label": htxt} for hx, htxt in headers]
    )

    edges_df = pl.DataFrame(edge_rows)
    nodes_df = pl.DataFrame(node_rows)

    x_dom = [-0.5, float(max_depth + 2.4)]
    y_dom = [float(len(_DECISION_PATHS)) - 0.3, -1.5]

    edges_layer = (
        alt.Chart(edges_df)
        .mark_line(strokeWidth=1.5, opacity=0.65)
        .encode(
            x=alt.X("x:Q", title="", axis=None, scale=alt.Scale(domain=x_dom)),
            y=alt.Y("y:Q", title="", axis=None, scale=alt.Scale(domain=y_dom)),
            detail="eid:N",
            color=alt.Color("status:N", title="Path", legend=alt.Legend(title="Path")),
        )
    )
    pts_layer = (
        alt.Chart(nodes_df)
        .mark_circle(size=90, opacity=0.9)
        .encode(
            x=alt.X("x:Q", title="", axis=None, scale=alt.Scale(domain=x_dom)),
            y=alt.Y("y:Q", title="", axis=None, scale=alt.Scale(domain=y_dom)),
            color=alt.Color("status:N", title="Path", legend=alt.Legend(title="Path")),
            tooltip=[
                alt.Tooltip("label:N", title="Step / Test"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )
    lbl_layer = (
        alt.Chart(nodes_df)
        .mark_text(dx=6, align="left", baseline="middle", fontSize=9.5)
        .encode(
            x=alt.X("x:Q", title=""),
            y=alt.Y("y:Q", title=""),
            text="label:N",
        )
    )
    hdr_layer = (
        alt.Chart(hdr_df)
        .mark_text(fontSize=10.5, fontWeight="bold", align="left")
        .encode(x=alt.X("x:Q", title=""), y=alt.Y("y:Q", title=""), text="label:N")
    )

    return (
        alt.layer(edges_layer, pts_layer, lbl_layer, hdr_layer)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=920, height=580)
    )


@jasp.analysis("LSTdecisionTree")
def lst_decision_tree(
    data: jasp.Dataset, opts: LSTDecisionTreeOptions
) -> jasp.Report:
    report = jasp.Report()

    key = _selected_option_key(opts)
    match = _PATH_MAP.get(key) if key is not None else None
    if match is None:
        report.callout(
            "no_match",
            "Not all required questions answered (or invalid combination of options selected).",
            level="warning",
            title="Decision Tree",
        )
        return report

    is_nonparam = opts.parametric_test == "nonparametric"
    chosen = (
        match.nonparametric
        if (is_nonparam and match.nonparametric is not None)
        else match.parametric
    )

    report.text(
        "recommended_test",
        (
            f"### Recommended Statistical Test: **{chosen}**\n\n"
            f"- **Selected Path:** {' → '.join(match.key)}\n"
            f"- **Assumptions:** {'Parametric assumptions not met (non-parametric / robust alternative)' if is_nonparam else 'Parametric assumptions met'}\n"
            f"- **Where to find in JASP:** {match.jasp_module}"
        ),
        title="Test Choice",
    )

    report.table(
        "decision_summary",
        title="Decision Tree Recommendation Summary",
        columns=[
            jasp.TableColumn(key="path", label="Decision Path", type="string"),
            jasp.TableColumn(key="parametric", label="Parametric Test", type="string"),
            jasp.TableColumn(key="nonparametric", label="Non-parametric Alternative", type="string"),
            jasp.TableColumn(key="recommended", label="Recommended Choice", type="string"),
            jasp.TableColumn(key="jaspModule", label="JASP Analysis", type="string"),
        ],
        rows=[
            {
                "path": " -> ".join(match.key),
                "parametric": match.parametric,
                "nonparametric": match.nonparametric or "Same as parametric",
                "recommended": chosen,
                "jaspModule": match.jasp_module,
            }
        ],
    )

    if opts.display_full_tree:
        report.plot(
            "plots/decision_tree",
            title="Statistical Test Decision Tree",
            spec_or_chart=_build_decision_tree_chart(match, is_nonparam),
            width=920,
            height=580,
        )

    return report


__all__ = ["LSTDecisionTreeOptions", "lst_decision_tree"]

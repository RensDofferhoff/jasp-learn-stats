"""Statistical Test Decision Tree (`LSTdecisionTree`)."""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from typing import Any, Literal

import altair as alt
import polars as pl
from pydantic import Field, model_validator

import jasp

from ._common import promote_radio_names


class LSTDecisionTreeOptions(jasp.OptionsModel):
    n_outcome_variables: Literal["nOutcomeOne", "nOutcomeMany"] = "nOutcomeOne"
    opt_n_outcome_one: bool | None = Field(default=None, alias="nOutcomeOne")
    opt_n_outcome_many: bool | None = Field(default=None, alias="nOutcomeMany")

    type_outcome_variables: Literal["typeOutcomeCont", "typeOutcomeCat"] = "typeOutcomeCont"
    opt_type_outcome_cont: bool | None = Field(default=None, alias="typeOutcomeCont")
    opt_type_outcome_cat: bool | None = Field(default=None, alias="typeOutcomeCat")

    n_predictor: Literal["onePredictor", "twoPlusPredictors"] = "onePredictor"
    opt_one_predictor: bool | None = Field(default=None, alias="onePredictor")
    opt_two_plus_predictors: bool | None = Field(default=None, alias="twoPlusPredictors")

    type_predictor: Literal[
        "typePredictorCont", "typePredictorCat", "typePredictorBoth"
    ] = "typePredictorCat"
    opt_type_predictor_cont: bool | None = Field(default=None, alias="typePredictorCont")
    opt_type_predictor_cat: bool | None = Field(default=None, alias="typePredictorCat")
    opt_type_predictor_both: bool | None = Field(default=None, alias="typePredictorBoth")

    n_cat_predictor: Literal["nCatPredictorTwo", "nCatPredictorTwoPlus"] = "nCatPredictorTwo"
    opt_n_cat_two: bool | None = Field(default=None, alias="nCatPredictorTwo")
    opt_n_cat_two_plus: bool | None = Field(default=None, alias="nCatPredictorTwoPlus")

    rep_cat_predictor: Literal[
        "repCatPredictor", "noRepCatPredictor", "mixedRepCatPredictor"
    ] = "noRepCatPredictor"
    opt_no_rep_cat: bool | None = Field(default=None, alias="noRepCatPredictor")
    opt_mixed_rep_cat: bool | None = Field(default=None, alias="mixedRepCatPredictor")

    parametric_test: Literal["parametric", "nonparametric"] = "parametric"
    opt_parametric: bool | None = Field(default=None, alias="parametric")
    opt_nonparametric: bool | None = Field(default=None, alias="nonparametric")

    display_full_tree: jasp.QmlBool = True

    @model_validator(mode="before")
    @classmethod
    def _promote_radios(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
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


_COL_CX: dict[int, float] = {
    0: 0.65,
    1: 2.02,
    2: 3.39,
    3: 4.76,
    4: 6.13,
    5: 7.45,
    6: 9.72,
    7: 13.06,
}
_COL_HW: dict[int, float] = {
    0: 0.52,
    1: 0.52,
    2: 0.52,
    3: 0.52,
    4: 0.52,
    5: 0.46,
    6: 1.45,
    7: 1.55,
}
_COL_WRAP: dict[int, int] = {
    0: 12,
    1: 12,
    2: 12,
    3: 12,
    4: 11,
    5: 10,
    6: 32,
    7: 35,
}


def _wrap_tree_label(text: str, col_idx: int) -> str:
    width = _COL_WRAP.get(col_idx, 20)
    if len(text) <= width:
        return text
    # Allow wrapping cleanly after attached slashes (e.g. "biserial/point-biserial") without altering " / ".
    spaced = re.sub(r"(\S)/(\S)", r"\1/ \2", text)
    lines = textwrap.wrap(spaced, width=width, break_long_words=False, break_on_hyphens=True)
    return "\n".join(re.sub(r"(\S)/ (\S)", r"\1/\2", line).strip() for line in lines)


def _build_decision_tree_chart(active_path: DecisionPath, is_nonparam: bool) -> alt.LayerChart:
    """Build a crisp, theme-free horizontal boxed flowchart highlighting the active decision path."""
    # Assign leaf rows 0..N-1 cleanly and position internal nodes at mean y of their leaves.
    node_leaves: dict[tuple[str, ...], list[int]] = {}
    for row_idx, dp in enumerate(_DECISION_PATHS):
        for depth in range(1, len(dp.key) + 1):
            prefix = dp.key[:depth]
            node_leaves.setdefault(prefix, []).append(row_idx)

    active_prefixes = {active_path.key[:d] for d in range(1, len(active_path.key) + 1)}
    box_hh = 0.42
    chart_w = 1160
    chart_h = 760
    y_dom = [float(len(_DECISION_PATHS)) - 0.3, -2.0]
    y_span = y_dom[0] - y_dom[1]
    px_per_y = float(chart_h) / y_span
    line_h_px = 10.0
    hdr_line_h_px = 11.5

    node_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []

    def _add_node(col_idx: int, y_pos: float, full_label: str, status: str) -> None:
        cx = _COL_CX[col_idx]
        hw = _COL_HW[col_idx]
        wrapped = _wrap_tree_label(full_label, col_idx)
        n_lines = wrapped.count("\n") + 1
        # Vega multi-line `baseline="middle"` anchors the first line at `y`; shift up by half the extra lines.
        y_text = y_pos - ((n_lines - 1) * 0.5) * (line_h_px / px_per_y)
        node_rows.append(
            {
                "cx": cx,
                "x_lo": cx - hw,
                "x_hi": cx + hw,
                "y": y_pos,
                "y_text": y_text,
                "y_lo": y_pos - box_hh,
                "y_hi": y_pos + box_hh,
                "label": full_label,
                "wrapped": wrapped,
                "status": status,
            }
        )

    def _add_edge(p_col: int, p_y: float, c_col: int, c_y: float, status: str) -> None:
        edge_rows.append(
            {
                "x1": _COL_CX[p_col] + _COL_HW[p_col],
                "y1": p_y,
                "x2": _COL_CX[c_col] - _COL_HW[c_col],
                "y2": c_y,
                "status": status,
            }
        )

    for prefix, leaf_indices in node_leaves.items():
        col_idx = len(prefix) - 1
        y_pos = sum(leaf_indices) / float(len(leaf_indices))
        is_act = prefix in active_prefixes
        status = "Selected Path" if is_act else "Other Paths"
        _add_node(col_idx, y_pos, prefix[-1], status)
        if len(prefix) > 1:
            parent = prefix[:-1]
            p_leaves = node_leaves[parent]
            py = sum(p_leaves) / float(len(p_leaves))
            p_col = len(parent) - 1
            _add_edge(p_col, py, col_idx, y_pos, status)

    # Add leaf parametric (col 6) & optional non-parametric test nodes (col 7)
    for row_idx, dp in enumerate(_DECISION_PATHS):
        y_pos = float(row_idx)
        parent_col = len(dp.key) - 1
        is_row_act = dp.key == active_path.key
        p_status = "Selected Path" if is_row_act else "Other Paths"
        _add_node(6, y_pos, dp.parametric, p_status)
        _add_edge(parent_col, y_pos, 6, y_pos, p_status)

        if dp.nonparametric is not None:
            np_status = "Selected Path" if (is_row_act and is_nonparam) else "Other Paths"
            _add_node(7, y_pos, dp.nonparametric, np_status)
            _add_edge(6, y_pos, 7, y_pos, np_status)

    # Two-line wrapped column headers centered over each column
    headers = [
        (0, "Outcome\nVariables"),
        (1, "Outcome\nType"),
        (2, "Predictor\nVariables"),
        (3, "Predictor\nType"),
        (4, "Predictor\nCategories"),
        (5, "Design /\nEntities"),
        (6, "Parametric\nTest"),
        (7, "Non-parametric\nAlternative"),
    ]
    hdr_y = -1.25 - 0.5 * (hdr_line_h_px / px_per_y)
    hdr_df = pl.DataFrame(
        [{"cx": _COL_CX[ci], "y": hdr_y, "label": htxt} for ci, htxt in headers]
    )

    edges_df = pl.DataFrame(edge_rows)
    nodes_df = pl.DataFrame(node_rows)

    x_dom = [0.0, 14.80]
    status_domain = ["Selected Path", "Other Paths"]
    status_range = ["#2CA02C", "#1F77B4"]
    color_scale = alt.Scale(domain=status_domain, range=status_range)
    status_color = alt.Color(
        "status:N",
        title="Decision Path",
        sort=status_domain,
        scale=color_scale,
        legend=alt.Legend(title="Decision Path"),
    )

    edges_layer = (
        alt.Chart(edges_df)
        .mark_rule(strokeWidth=1.6, opacity=0.75, clip=True)
        .encode(
            x=alt.X("x1:Q", title="", axis=None, scale=alt.Scale(domain=x_dom)),
            x2="x2:Q",
            y=alt.Y("y1:Q", title="", axis=None, scale=alt.Scale(domain=y_dom)),
            y2="y2:Q",
            color=status_color,
        )
    )
    boxes_layer = (
        alt.Chart(nodes_df)
        .mark_rect(cornerRadius=4, fillOpacity=0.18, strokeOpacity=0.92, strokeWidth=1.5, clip=True)
        .encode(
            x=alt.X("x_lo:Q", title="", axis=None, scale=alt.Scale(domain=x_dom)),
            x2="x_hi:Q",
            y=alt.Y("y_lo:Q", title="", axis=None, scale=alt.Scale(domain=y_dom)),
            y2="y_hi:Q",
            fill=alt.Fill(
                "status:N",
                title="Decision Path",
                sort=status_domain,
                scale=color_scale,
                legend=alt.Legend(title="Decision Path"),
            ),
            stroke=alt.Stroke(
                "status:N",
                title="Decision Path",
                sort=status_domain,
                scale=color_scale,
                legend=alt.Legend(title="Decision Path"),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Step / Test"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )
    lbl_layer = (
        alt.Chart(nodes_df)
        .mark_text(align="center", baseline="middle", fontSize=8.5, lineHeight=line_h_px, lineBreak="\n", clip=True)
        .encode(
            x=alt.X("cx:Q", title="", axis=None, scale=alt.Scale(domain=x_dom)),
            y=alt.Y("y_text:Q", title="", axis=None, scale=alt.Scale(domain=y_dom)),
            text="wrapped:N",
        )
    )
    hdr_layer = (
        alt.Chart(hdr_df)
        .mark_text(align="center", baseline="middle", fontSize=10.0, lineHeight=hdr_line_h_px, fontWeight="bold", lineBreak="\n", clip=True)
        .encode(
            x=alt.X("cx:Q", title="", axis=None, scale=alt.Scale(domain=x_dom)),
            y=alt.Y("y:Q", title="", axis=None, scale=alt.Scale(domain=y_dom)),
            text="label:N",
        )
    )

    return (
        alt.layer(edges_layer, boxes_layer, lbl_layer, hdr_layer)
        .resolve_scale(color="shared", fill="shared", stroke="shared")
        .resolve_legend(color="shared", fill="shared", stroke="shared")
        .properties(width=chart_w, height=chart_h)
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
            width=1160,
            height=760,
        )

    return report


__all__ = ["LSTDecisionTreeOptions", "lst_decision_tree"]

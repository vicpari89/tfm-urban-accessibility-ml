import pandas as pd

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.depends_by_cause import (
    CAUSES,
    breakdown_by_case,
    count_by_cause,
    count_by_model,
    count_secondary,
    flags_by_case,
    hypothesis_states,
)
from urban_accessibility_ml.hypotheses.refutation import MODELS, STATES

LR, RF, XGB, LGBM = MODELS


def _flags(rows: list[tuple[str, str, set]]) -> pd.DataFrame:
    """One case per (hypothesis, partition, models below), all in the profile "global"."""
    return pd.DataFrame(
        [
            {"hipotesis": h, "particion": p, "perfil": "global", "conjunto": "x"}
            | {m: m in below for m in MODELS}
            for h, p, below in rows
        ]
    )


def test_each_depende_case_gets_one_of_the_three_causes():
    cases = breakdown_by_case(
        _flags(
            [
                ("H1", "mixed", {LR}),
                ("H1", "mixed", {RF, LGBM}),
                ("H1", "mixed", {LR, XGB}),
                ("H1", "mixed", set()),
                ("H1", "mixed", {LR, RF, XGB, LGBM}),
            ]
        )
    )
    assert cases["estado"].tolist() == [
        "depende del modelo",
        "depende del modelo",
        "depende del modelo",
        "no refutada",
        "refutada",
    ]
    assert cases["causa"].tolist() == [CAUSES[0], CAUSES[1], CAUSES[2], "", ""]
    assert cases["modelos_por_debajo"].tolist()[:3] == [LR, f"{RF};{LGBM}", f"{LR};{XGB}"]


def test_count_by_cause_has_a_row_for_every_hypothesis_and_cause():
    cases = breakdown_by_case(_flags([("H1", "mixed", {LR}), ("H4", "cross_city", {RF})]))
    counts = count_by_cause(cases).set_index(["hipotesis", "causa"])["casos"]
    assert len(counts) == 2 * len(CAUSES)
    assert counts[("H1", CAUSES[0])] == 1 and counts[("H4", CAUSES[1])] == 1
    assert counts.sum() == 2


def test_secondary_verdict_uses_only_the_three_trees():
    cases = breakdown_by_case(
        _flags(
            [("H1", "mixed", {LR}), ("H1", "mixed", {RF}), ("H1", "mixed", {LR, RF, XGB, LGBM})]
        )
    )
    # the logistic regression alone does not count: 0 trees below, so "no refutada"
    assert cases["estado_arboles"].tolist() == ["no refutada", "depende del modelo", "refutada"]
    secondary = count_secondary(cases).set_index("hipotesis").loc["H1"]
    assert secondary[["no refutada", "depende del modelo", "refutada"]].tolist() == [1, 1, 1]


def test_count_by_model_has_the_cases_below_and_the_total():
    flags = _flags([("H1", "mixed", {LR}), ("H1", "mixed", {LR, RF}), ("H1", "mixed", {LR, RF})])
    table = count_by_model(flags).set_index(["hipotesis", "modelo"])
    assert table.loc[("H1", LR)].tolist() == [3, 3]
    assert table.loc[("H1", RF)].tolist() == [2, 3]
    assert table.loc[("H1", XGB)].tolist() == [0, 3]


def test_hypothesis_state_has_depende_without_del_modelo_for_one_model():
    flags = _flags([("H2", "mixed", {LR}), ("H2", "mixed", {LR, XGB}), ("H2", "mixed", set())])
    table = hypothesis_states(flags).set_index("modelos")["estado"]
    assert table["4 modelos"] == table["3 árboles"] == "depende del modelo"
    assert table["random forest"] == "no refutada"
    assert table["regresión logística"] == "depende"


def test_saved_results_have_the_cases_of_the_hypotheses():
    tuned = pd.read_csv(REPORTS_DIR / "results" / "experiment-matrix-tuned.csv")
    cases = breakdown_by_case(flags_by_case(tuned))
    assert cases.groupby("hipotesis").size().to_dict() == {"H1": 12, "H2": 12, "H4": 8, "H5": 12}
    # same states as the summary table of the thesis: no refutada, depende and refutada
    states = cases.groupby("hipotesis")["estado"].value_counts().unstack(fill_value=0)
    states = states.reindex(columns=STATES, fill_value=0)
    assert states.loc["H1"].to_dict() == {"no refutada": 3, "depende del modelo": 8, "refutada": 1}
    assert states.loc["H2"].to_dict() == {"no refutada": 8, "depende del modelo": 4, "refutada": 0}
    assert states.loc["H4"].to_dict() == {"no refutada": 0, "depende del modelo": 6, "refutada": 2}

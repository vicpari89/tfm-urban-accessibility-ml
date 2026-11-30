import pandas as pd
import pytest

from urban_accessibility_ml.hypotheses.h4 import (
    h4_below,
    h4_distribution,
    h4_ratios,
    h4_states,
    save_h4,
)
from urban_accessibility_ml.hypotheses.refutation import MODELS


def _row(strategy, name, fold, model, f1, feature_set="completo", n_train=10, n_test=7):
    return {
        "strategy": strategy,
        "name": name,
        "fold": fold,
        "model": model,
        "f1_macro": f1,
        "feature_set": feature_set,
        "profile": "global",
        "n_train": n_train,
        "n_test": n_test,
    }


def _matrix(cross: float = 0.4, within_folds=(0.5, 0.7)) -> pd.DataFrame:
    rows = []
    for m in [*MODELS, "dummy"]:
        rows.append(_row("cross_city", "A->B", 0, m, cross))
        for fold, f1 in enumerate(within_folds):
            rows.append(_row("within_city", "B", fold, m, f1))
            rows.append(_row("within_city", "A", fold, m, 0.99))
    rows.append(_row("cross_city", "A->B", 0, MODELS[0], 0.0, feature_set="calle"))
    return pd.DataFrame(rows)


def test_ratio_is_cross_over_the_mean_of_within_of_the_destination_city():
    table = h4_ratios({"ajustada": _matrix()})
    assert len(table) == len(MODELS)  # no dummy and only "completo"
    assert table["f1_within"].eq(0.6).all()
    assert table["cociente"].tolist() == pytest.approx([0.4 / 0.6] * len(MODELS))
    assert table["ciudad_destino"].eq("B").all() and table["ciudad_origen"].eq("A").all()
    assert table[["tramos_entrenamiento", "tramos_destino"]].iloc[0].tolist() == [10, 7]


def test_one_block_per_matrix():
    table = h4_ratios({"ajustada": _matrix(0.4), "por defecto": _matrix(0.3)})
    assert table.groupby("matriz")["f1_cross"].unique().map(list).to_dict() == {
        "ajustada": [0.4],
        "por defecto": [0.3],
    }


def _ratios(cross: dict[str, float]) -> pd.DataFrame:
    """Cross_city macro F1 per model, with within_city = 0.5 in every fold."""
    data = _matrix(within_folds=(0.5, 0.5))
    for model, f1 in cross.items():
        data.loc[(data["strategy"] == "cross_city") & (data["model"] == model), "f1_macro"] = f1
    return h4_ratios({"ajustada": data})


def test_exactly_80_percent_is_not_below_but_just_under_is():
    flags = h4_below(_ratios({MODELS[0]: 0.4, MODELS[1]: 0.399, MODELS[2]: 0.41, MODELS[3]: 0.5}))
    assert flags.iloc[0].tolist() == [False, True, False, False]


@pytest.mark.parametrize(
    "cross, state, n",
    [
        ({m: 0.45 for m in MODELS}, "no refutada", 0),
        ({**{m: 0.45 for m in MODELS}, MODELS[0]: 0.1}, "depende del modelo", 1),
        ({m: 0.1 for m in MODELS}, "refutada", 4),
    ],
)
def test_states_of_a_case(cross, state, n):
    states = h4_states(_ratios(cross))
    assert states["estado"].tolist() == [state]
    assert states["modelos_por_debajo"].tolist() == [n]


def test_distribution_counts_the_three_states_with_zeros():
    states = pd.DataFrame(
        {
            "matriz": ["ajustada", "ajustada", "por defecto"],
            "estado": ["refutada", "refutada", "no refutada"],
        }
    )
    table = h4_distribution(states).set_index("matriz")
    assert table.columns.tolist() == ["no refutada", "depende del modelo", "refutada"]
    assert table.loc["ajustada"].tolist() == [0, 0, 2]
    assert table.loc["por defecto"].tolist() == [1, 0, 0]


def test_save_h4_writes_the_three_csv(tmp_path):
    data = _matrix()
    tables = save_h4(data, data, tmp_path)
    assert sorted(p.stem for p in tmp_path.glob("*.csv")) == sorted(tables)

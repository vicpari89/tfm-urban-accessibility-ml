import pandas as pd
import pytest

from urban_accessibility_ml.hypotheses.h4 import h4_ratios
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

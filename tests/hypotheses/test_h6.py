import pandas as pd
import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.hypotheses import h6
from urban_accessibility_ml.hypotheses.h6 import (
    chance_of_sharing,
    compare_profiles,
    expected_by_method,
    importance_ranking,
    save_h6,
    top_dimensions,
    verdict,
)


def ranking(order: list[str]) -> pd.Series:
    """Importances 0.7, 0.6, ... 0.1 for the dimensions in that order."""
    return pd.Series([0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1], index=order)


A = ranking(
    ["anchura", "pavimento", "cruces", "pendiente", "senalizacion", "iluminacion", "mobiliario"]
)
REVERSED = ranking(A.index[::-1])
SHARES_TWO = ranking(
    ["anchura", "pavimento", "mobiliario", "pendiente", "cruces", "senalizacion", "iluminacion"]
)


def test_ranking_averages_the_folds_and_keeps_the_order_in_ties():
    table = pd.DataFrame(
        {
            "fold": [0] * 7 + [1] * 7,
            "dimension": DIMENSIONS * 2,
            "media": [0.2, 0.1, 0, 0, 0, 0, 0] + [0.4, 0.5, 0, 0, 0, 0, 0],
        }
    )
    result = importance_ranking(table, "media")
    assert result["pendiente"] == pytest.approx(0.3)
    assert result["anchura"] == pytest.approx(0.3)
    assert list(result.index[:3]) == ["pendiente", "anchura", "pavimento"]


def test_top_is_the_first_three():
    assert top_dimensions(A) == ["anchura", "pavimento", "cruces"]


def test_compare_profiles_counts_and_correlates():
    result = compare_profiles({"funcional": A, "sensorial": REVERSED, "cognitiva": SHARES_TWO})
    assert result["en_comun"].tolist() == [0, 2, 1]
    assert result.loc[1, "dimensiones_en_comun"] == "anchura,pavimento"
    assert result.loc[0, "spearman"] == pytest.approx(-1)
    assert compare_profiles({"a": A, "b": A}).loc[0, "spearman"] == pytest.approx(1)


@pytest.mark.parametrize(
    "counts, expected",
    [
        ([2, 3, 2], "refutada"),
        ([3, 3, 3], "refutada"),
        ([1, 0, 1], "no refutada"),
        ([0, 0, 0], "no refutada"),
        ([2, 2, 1], "depende"),
        ([3, 1, 0], "depende"),
    ],
)
def test_verdict(counts, expected):
    assert verdict(pd.Series(counts)) == expected


def test_save_h6_writes_the_tables(tmp_path):
    rows = [
        [profile, fold, dimension, value]
        for profile, order in [("funcional", A), ("sensorial", A), ("cognitiva", SHARES_TWO)]
        for fold in (0, 1)
        for dimension, value in order.items()
    ]
    table = pd.DataFrame(rows, columns=["perfil", "fold", "dimension", "media"])
    tables = save_h6({"permutacion": table}, tmp_path)
    assert set(tables) == {
        "h6-ranking",
        "h6-comparacion-perfiles",
        "h6-veredicto",
        "h6-importancia-esperada",
        "h6-esperada",
        "h6-esperada-alguna",
    }
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{n}.csv" for n in tables)
    row = tables["h6-veredicto"].iloc[0]
    assert (row["metodo"], row["minimo"], row["maximo"], row["veredicto"]) == (
        "permutacion",
        2,
        3,
        "refutada",
    )
    ranking_rows = tables["h6-ranking"]
    assert len(ranking_rows) == 3 * 7
    assert ranking_rows["en_top"].sum() == 3 * h6.TOP_K


def test_expected_by_method_counts_the_expected_dimensions_in_the_top():
    ranking = pd.DataFrame(
        {
            "metodo": "gini",
            "perfil": "funcional",
            "dimension": ["pendiente", "pavimento", "cruces", "anchura"],
            "en_top": [True, True, True, False],
        }
    )
    expected = pd.DataFrame(
        [["funcional", "pendiente", "mucho"], ["funcional", "anchura", "mucho"]],
        columns=["perfil", "dimension", "peso_esperado"],
    )
    result = expected_by_method(ranking, expected)
    assert result.values.tolist() == [["funcional", 2, 1, "pendiente", "gini"]]


def test_save_h6_writes_the_comparison_with_the_less_strict_criterion(tmp_path):
    # With "alguna" the expected dimensions of table 2.5 are, in funcional, pendiente, cruces and
    # mobiliario (3), in sensorial, pavimento, senalizacion, iluminacion and mobiliario (4), and in
    # cognitiva, iluminacion (1). The top of 3 of each profile is built to have, by hand, cruces in
    # funcional (1 of 3), mobiliario in sensorial (1 of 4) and none in cognitiva.
    orders = {
        "funcional": ["cruces", "anchura", "pavimento", "pendiente", "senalizacion", "iluminacion", "mobiliario"],
        "sensorial": ["mobiliario", "anchura", "cruces", "pendiente", "pavimento", "senalizacion", "iluminacion"],
        "cognitiva": ["anchura", "cruces", "pavimento", "pendiente", "senalizacion", "iluminacion", "mobiliario"],
    }  # fmt: skip
    rows = [
        [profile, 0, dimension, value]
        for profile, order in orders.items()
        for dimension, value in ranking(order).items()
    ]
    table = pd.DataFrame(rows, columns=["perfil", "fold", "dimension", "media"])
    result = save_h6({"permutacion": table}, tmp_path)["h6-esperada-alguna"]
    assert result.values.tolist() == [
        ["funcional", 3, 1, "cruces", "permutacion"],
        ["sensorial", 4, 1, "mobiliario", "permutacion"],
        ["cognitiva", 1, 0, "", "permutacion"],
    ]
    saved = pd.read_csv(tmp_path / "h6-esperada-alguna.csv", keep_default_na=False)
    assert saved.values.tolist() == result.values.tolist()


def test_chance_of_sharing_two_or_more_dimensions_of_3_among_7():
    # 35 possible tops of 3 among 7. Sharing exactly 2 -> C(3,2)*C(4,1) = 12, and 3 -> C(3,3) = 1.
    assert chance_of_sharing() == pytest.approx(13 / 35)


@pytest.mark.parametrize(
    "min_common, expected",
    [(0, 1), (1, 31 / 35), (2, 13 / 35), (3, 1 / 35)],  # sharing 0 is 4 of 35
)
def test_chance_of_sharing_for_each_minimum(min_common, expected):
    assert chance_of_sharing(min_common) == pytest.approx(expected)

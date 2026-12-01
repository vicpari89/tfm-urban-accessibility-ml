import pandas as pd
import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.hypotheses.h6 import (
    compare_profiles,
    importance_ranking,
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

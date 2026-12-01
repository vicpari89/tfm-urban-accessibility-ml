import pandas as pd
import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.hypotheses.h6_expected import (
    REQUIREMENTS_COLUMNS,
    REQUIREMENTS_FILE,
    expected_in_top,
    expected_weights,
    load_requirements,
)


def requirements() -> pd.DataFrame:
    """One requirement per dimension."""
    rows = [[d, f"requisito de {d}", "si", "parcial", "no", "si", "parcial"] for d in DIMENSIONS]
    return pd.DataFrame(rows, columns=REQUIREMENTS_COLUMNS)


def write(tmp_path, table: pd.DataFrame):
    path = tmp_path / "requirements.csv"
    table.to_csv(path, index=False)
    return path


def test_the_table_of_the_thesis_is_loaded():
    table = load_requirements(REQUIREMENTS_FILE)
    assert len(table) == 26
    counts = table["dimension"].value_counts().to_dict()
    assert counts == {
        "senalizacion": 6, "pavimento": 4, "cruces": 4, "mobiliario": 4,
        "pendiente": 3, "iluminacion": 3, "anchura": 2,
    }  # fmt: skip


def test_valid_requirements_are_read(tmp_path):
    assert len(load_requirements(write(tmp_path, requirements()))) == 7


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t.rename(columns={"visual": "vista"}),
        lambda t: t.assign(dimension=t["dimension"].replace("pendiente", "ruido")),
        lambda t: t.iloc[1:],
        lambda t: pd.concat([t, t.iloc[[0]]]),
        lambda t: t.assign(movilidad_reducida=t["movilidad_reducida"].replace("parcial", "algo")),
    ],
)
def test_invalid_requirements_raise(tmp_path, change):
    with pytest.raises(ValueError):
        load_requirements(write(tmp_path, change(requirements())))


def two_dimensions() -> pd.DataFrame:
    """Columns: silla_ruedas, movilidad_reducida, visual, hipoacusia, cognitiva."""
    rows = [
        ["pendiente", "r1", "si", "si", "si", "no", "si"],
        ["pendiente", "r2", "si", "si", "parcial", "si", "no"],
        ["pendiente", "r3", "si", "parcial", "no", "no", "no"],
        ["anchura", "r1", "si", "si", "si", "si", "si"],
        ["anchura", "r2", "parcial", "parcial", "parcial", "parcial", "si"],
    ]
    return pd.DataFrame(rows, columns=REQUIREMENTS_COLUMNS)


def test_weights_need_more_than_half_of_the_requirements_in_si():
    # pendiente: funcional needs si in both columns -> r1, r2 (2 of 3, mucho). sensorial -> none.
    # cognitiva -> r1 (1 of 3). anchura: funcional and sensorial 1 of 2 (a tie is not more than
    # half), cognitiva 2 of 2.
    result = expected_weights(two_dimensions())
    assert result.values.tolist() == [
        ["funcional", "pendiente", "mucho"],
        ["funcional", "anchura", "resto"],
        ["sensorial", "pendiente", "resto"],
        ["sensorial", "anchura", "resto"],
        ["cognitiva", "pendiente", "resto"],
        ["cognitiva", "anchura", "mucho"],
    ]


def test_weights_of_the_thesis_table_by_hand():
    result = expected_weights(load_requirements(REQUIREMENTS_FILE))
    weight = result.set_index(["perfil", "dimension"])["peso_esperado"]
    assert len(result) == 3 * 7
    assert weight["funcional", "pendiente"] == "mucho"  # 2 of 3 requirements in si
    assert weight["funcional", "senalizacion"] == "resto"  # 0 of 6
    assert weight["cognitiva", "iluminacion"] == "mucho"  # 3 of 3


def test_expected_in_top_counts_the_high_weights():
    expected = pd.DataFrame(
        [["funcional", "pendiente", "mucho"], ["funcional", "anchura", "mucho"]]
        + [["funcional", "pavimento", "resto"], ["sensorial", "anchura", "resto"]],
        columns=["perfil", "dimension", "peso_esperado"],
    )
    top = {"funcional": ["pendiente", "pavimento", "cruces"], "sensorial": ["anchura"]}
    result = expected_in_top(top, expected)
    assert result.values.tolist() == [["funcional", 2, 1, "pendiente"], ["sensorial", 0, 0, ""]]


def test_weights_with_at_least_one_column_in_si():
    # funcional (silla de ruedas o movilidad reducida) -> pendiente 3 of 3 (mucho), anchura 1 of 2.
    # sensorial (visual o hipoacusia) -> pendiente r1 and r2 (2 of 3, mucho), anchura 1 of 2.
    # cognitiva has one column, so it does not change.
    result = expected_weights(two_dimensions(), "alguna")
    assert result.values.tolist() == [
        ["funcional", "pendiente", "mucho"],
        ["funcional", "anchura", "resto"],
        ["sensorial", "pendiente", "mucho"],
        ["sensorial", "anchura", "resto"],
        ["cognitiva", "pendiente", "resto"],
        ["cognitiva", "anchura", "mucho"],
    ]


def test_unknown_criterion_raises():
    with pytest.raises(ValueError):
        expected_weights(two_dimensions(), "mitad")

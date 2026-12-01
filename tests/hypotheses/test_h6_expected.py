import pandas as pd
import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.hypotheses.h6_expected import (
    COLUMNS,
    EXPECTED_FILE,
    REQUIREMENTS_COLUMNS,
    REQUIREMENTS_FILE,
    expected_in_top,
    load_expected,
    load_requirements,
)

PROFILES = ["funcional", "sensorial", "cognitiva"]


def full_table() -> pd.DataFrame:
    """21 rows. funcional: pendiente and anchura "mucho", the rest "poco"."""
    rows = [[p, d, "poco"] for p in PROFILES for d in DIMENSIONS]
    table = pd.DataFrame(rows, columns=COLUMNS)
    high = (table["perfil"] == "funcional") & table["dimension"].isin(["pendiente", "anchura"])
    table.loc[high, "peso_esperado"] = "mucho"
    return table


def write(tmp_path, table: pd.DataFrame):
    path = tmp_path / "expected.csv"
    table.to_csv(path, index=False)
    return path


def test_the_file_of_the_repo_has_only_the_header():
    table = load_expected(EXPECTED_FILE)
    assert table.empty
    assert list(table.columns) == COLUMNS


def test_valid_table_is_read(tmp_path):
    assert len(load_expected(write(tmp_path, full_table()))) == 21


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t.rename(columns={"peso_esperado": "peso"}),
        lambda t: t.assign(perfil=t["perfil"].replace("funcional", "global")),
        lambda t: t.assign(dimension=t["dimension"].replace("pendiente", "ruido")),
        lambda t: t.assign(peso_esperado=t["peso_esperado"].where(t.index != 0)),
        lambda t: pd.concat([t, t.iloc[[0]]]),
        lambda t: t.iloc[1:],
    ],
)
def test_invalid_tables_raise(tmp_path, change):
    with pytest.raises(ValueError):
        load_expected(write(tmp_path, change(full_table())))


def test_expected_in_top_counts_the_high_weights():
    top = {"funcional": ["pendiente", "pavimento", "cruces"], "sensorial": ["anchura"]}
    result = expected_in_top(top, full_table())
    assert result.values.tolist() == [["funcional", 2, 1], ["sensorial", 0, 0]]


def test_the_table_of_the_thesis_is_loaded():
    table = load_requirements(REQUIREMENTS_FILE)
    assert len(table) == 26
    counts = table["dimension"].value_counts().to_dict()
    assert counts == {
        "senalizacion": 6, "pavimento": 4, "cruces": 4, "mobiliario": 4,
        "pendiente": 3, "iluminacion": 3, "anchura": 2,
    }  # fmt: skip


def requirements() -> pd.DataFrame:
    """One requirement per dimension."""
    rows = [[d, f"requisito de {d}", "si", "parcial", "no", "si", "parcial"] for d in DIMENSIONS]
    return pd.DataFrame(rows, columns=REQUIREMENTS_COLUMNS)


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

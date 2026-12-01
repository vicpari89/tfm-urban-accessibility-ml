"""Expected importance of each dimension per profile (table 2.5 of the thesis), from configs/."""

from pathlib import Path

import pandas as pd

from urban_accessibility_ml.config import CONFIGS_DIR, DIMENSIONS, PROFILES

EXPECTED_FILE = CONFIGS_DIR / "h6_importancia_esperada.csv"
HIGH = "mucho"  # weight that counts as "expected to matter a lot"
COLUMNS = ["perfil", "dimension", "peso_esperado"]
_PROFILES = [p for p in PROFILES if p != "global"]

REQUIREMENTS_FILE = CONFIGS_DIR / "h6_importancia_requisitos.csv"  # table 2.5 as in the thesis
SOURCE_PROFILES = ["silla_ruedas", "movilidad_reducida", "visual", "hipoacusia", "cognitiva"]
REQUIREMENTS_COLUMNS = ["dimension", "requisito", *SOURCE_PROFILES]
SOURCE_WEIGHTS = ["si", "parcial", "no"]  # mucho, algo, poco or nada


def load_requirements(path: Path = REQUIREMENTS_FILE) -> pd.DataFrame:
    """
    Read and validate table 2.5 of the thesis: one row per requirement, one column per profile.

    :raises ValueError: if the columns are not the expected ones, if a dimension is unknown or has
        no requirements, if a requirement is repeated or if a weight is not in SOURCE_WEIGHTS.
    """
    table = pd.read_csv(path, dtype=str)
    _check(list(table.columns) == REQUIREMENTS_COLUMNS, f"Columns must be {REQUIREMENTS_COLUMNS}")
    _check(table["dimension"].isin(DIMENSIONS).all(), f"dimension must be one of {DIMENSIONS}")
    _check(set(table["dimension"]) == set(DIMENSIONS), "every dimension needs requirements")
    _check(not table.duplicated(["dimension", "requisito"]).any(), "repeated requirement")
    _check(table[SOURCE_PROFILES].isin(SOURCE_WEIGHTS).all().all(), f"weights: {SOURCE_WEIGHTS}")
    return table


def load_expected(path: Path = EXPECTED_FILE) -> pd.DataFrame:
    """
    Read and validate the table. A file with only the header gives an empty table.

    :raises ValueError: if the columns, the profiles or the dimensions are not the expected ones,
        if a weight is empty, if a pair is repeated or if the 3 x 7 pairs are not all there.
    """
    table = pd.read_csv(path, dtype=str)
    if list(table.columns) != COLUMNS:
        raise ValueError(f"Columns must be {COLUMNS}, not {list(table.columns)}")
    if table.empty:
        return table
    _check(table["perfil"].isin(_PROFILES).all(), f"perfil must be one of {_PROFILES}")
    _check(table["dimension"].isin(DIMENSIONS).all(), f"dimension must be one of {DIMENSIONS}")
    _check(table["peso_esperado"].notna().all(), "peso_esperado cannot be empty")
    _check(not table.duplicated(["perfil", "dimension"]).any(), "repeated perfil and dimension")
    _check(len(table) == len(_PROFILES) * len(DIMENSIONS), "must have the 3 x 7 pairs")
    return table


def expected_in_top(top: dict[str, list[str]], expected: pd.DataFrame) -> pd.DataFrame:
    """Per profile: dimensions with HIGH expected weight and how many of them are in its top."""
    rows = []
    for profile, dimensions in top.items():
        high = expected[(expected["perfil"] == profile) & (expected["peso_esperado"] == HIGH)]
        high = list(high["dimension"])
        rows.append([profile, len(high), sum(d in dimensions for d in high)])
    return pd.DataFrame(rows, columns=["perfil", "esperadas_mucho", "en_top"])


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)

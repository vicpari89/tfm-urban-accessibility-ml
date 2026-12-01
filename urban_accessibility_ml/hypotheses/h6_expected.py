"""Expected importance of each dimension per profile, from table 2.5 of the thesis (configs/)."""

from pathlib import Path

import pandas as pd

from urban_accessibility_ml.config import CONFIGS_DIR, DIMENSIONS

HIGH = "mucho"  # more than half of the requirements of the dimension are "si"
OTHER = "resto"
CRITERIA = {"todas": "all", "alguna": "any"}  # criterion -> method of the grouped columns
GROUPS = {  # profile of the dataset -> columns of table 2.5 it groups
    "funcional": ["silla_ruedas", "movilidad_reducida"],
    "sensorial": ["visual", "hipoacusia"],
    "cognitiva": ["cognitiva"],
}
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


def expected_weights(requirements: pd.DataFrame, criterion: str = "todas") -> pd.DataFrame:
    """
    Expected weight of each dimension in each profile of the dataset, from table 2.5.

    A requirement is "si" for a profile if it is "si" in all the columns the profile groups
    (criterion "todas", the main one) or in at least one of them (criterion "alguna", only a
    check). A dimension weighs HIGH if more than half of its requirements are "si", and OTHER if not.

    :return: table (perfil, dimension, peso_esperado), the dimensions in config.DIMENSIONS order.
    :raises ValueError: if the criterion is not "todas" or "alguna".
    """
    _check(criterion in CRITERIA, f"criterion must be one of {list(CRITERIA)}")
    rows = []
    for profile, columns in GROUPS.items():
        high = getattr(requirements[columns] == "si", CRITERIA[criterion])(axis=1)
        share = high.groupby(requirements["dimension"]).mean().reindex(DIMENSIONS).dropna()
        rows += [[profile, d, HIGH if v > 0.5 else OTHER] for d, v in share.items()]
    return pd.DataFrame(rows, columns=["perfil", "dimension", "peso_esperado"])


def expected_in_top(top: dict[str, list[str]], expected: pd.DataFrame) -> pd.DataFrame:
    """Per profile: dimensions with HIGH expected weight, and how many (and which) are in its top."""
    rows = []
    for profile, dimensions in top.items():
        high = expected[(expected["perfil"] == profile) & (expected["peso_esperado"] == HIGH)]
        in_top = [d for d in high["dimension"] if d in dimensions]
        rows.append([profile, len(high), len(in_top), ",".join(in_top)])
    columns = ["perfil", "esperadas_mucho", "en_top", "dimensiones_en_top"]
    return pd.DataFrame(rows, columns=columns)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)

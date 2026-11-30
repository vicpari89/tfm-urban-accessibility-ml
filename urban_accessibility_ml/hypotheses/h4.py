"""Contrast of H4: does the model transfer between cities? (notebook 0.16)."""

import pandas as pd

from urban_accessibility_ml.config import CLEARLY_INFERIOR_RATIO
from urban_accessibility_ml.hypotheses.refutation import MODELS, verdicts

CASE = ["matriz", "direccion", "perfil"]


def _only_complete_set_and_real_models(data: pd.DataFrame) -> pd.DataFrame:
    return data[(data["feature_set"] == "completo") & data["model"].isin(MODELS)]


def _mean_f1_within_each_city(data: pd.DataFrame) -> pd.DataFrame:
    """Mean macro F1 of the folds of each city, per profile and model."""
    within = data[data["strategy"] == "within_city"]
    mean = within.groupby(["name", "profile", "model"])["f1_macro"].mean()
    return mean.rename("f1_within").reset_index().rename(columns={"name": "ciudad_destino"})


def _f1_cross_with_origin_and_destination(data: pd.DataFrame) -> pd.DataFrame:
    """The cross_city rows, with the cities taken from the name "Origin->Destination"."""
    cross = data[data["strategy"] == "cross_city"]
    cities = cross["name"].str.split("->", expand=True)
    return cross.assign(ciudad_origen=cities[0], ciudad_destino=cities[1])


def h4_ratios(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Macro F1 of cross_city over the mean of within_city in the destination city ("completo" set).
    results is the matrix of experiments by name, e.g. {"ajustada": tuned}.
    """
    parts = []
    for matrix, data in results.items():
        data = _only_complete_set_and_real_models(data)
        # 1. Each transfer, with the within_city of the city where it was tested
        pairs = _f1_cross_with_origin_and_destination(data).merge(
            _mean_f1_within_each_city(data),
            on=["ciudad_destino", "profile", "model"],
            validate="one_to_one",
        )
        parts.append(pairs.assign(matriz=matrix))

    # 2. Spanish names of the columns
    table = pd.concat(parts).rename(
        columns={
            "name": "direccion",
            "profile": "perfil",
            "model": "modelo",
            "f1_macro": "f1_cross",
            "n_train": "tramos_entrenamiento",
            "n_test": "tramos_destino",
        }
    )

    # 3. Ratio
    table["cociente"] = table["f1_cross"] / table["f1_within"]
    columns = ["direccion", "perfil", "modelo", "matriz", "f1_cross", "f1_within", "cociente"]
    extra = ["ciudad_origen", "ciudad_destino", "tramos_entrenamiento", "tramos_destino"]
    return table[columns + extra].reset_index(drop=True)


def h4_below(ratios: pd.DataFrame) -> pd.DataFrame:
    """True where the ratio is under CLEARLY_INFERIOR_RATIO (exactly 80 % is not below), one column per model."""
    below = ratios.assign(por_debajo=ratios["cociente"] < CLEARLY_INFERIOR_RATIO)
    return below.pivot(index=CASE, columns="modelo", values="por_debajo")[MODELS]


def h4_states(ratios: pd.DataFrame) -> pd.DataFrame:
    """State of each case (direction x profile) and number of models below the ratio."""
    flags = h4_below(ratios)
    states = {"modelos_por_debajo": flags.sum(axis=1), "estado": verdicts(flags)}
    return pd.DataFrame(states).reset_index()

"""Contrast of H7: can the slope of the MDT02 replace the one of the inventory? (notebooks 0.21 and 0.22)."""

from pathlib import Path

import pandas as pd

from urban_accessibility_ml.config import CLEARLY_INFERIOR_RATIO, PROCESSED_DATA_DIR, REPORTS_DIR

RESULTS = REPORTS_DIR / "results"
VARIANTS = {  # feature set: (file, variant in the file, label)
    "completo": [
        ("0.21-h7-f1.csv", "inventario", "original"),
        ("0.21-h7-f1.csv", "mdt02", "MDT02"),
        ("0.21-h7-sin-pendiente-f1.csv", "sin_pendiente", "sin pendiente"),
    ],
    "cartografico_aereo": [
        ("0.21-h7-cartografico-f1.csv", "cartografico_aereo", "sin pendiente"),
        ("0.21-h7-cartografico-f1.csv", "mas_pendiente_inventario", "original"),
        ("0.21-h7-cartografico-f1.csv", "mas_pendiente_mdt02", "MDT02"),
        ("0.22-h7-pendiente-total-f1.csv", "mas_pendiente_total", "MDT02 total"),
    ],
}
REFERENCE = {"completo": "inventario", "cartografico_aereo": "mas_pendiente_inventario"}
MDT02 = {"completo": "mdt02", "cartografico_aereo": "mas_pendiente_mdt02"}
NO_SLOPE = {"completo": "sin_pendiente", "cartografico_aereo": "cartografico_aereo"}
CASE = ["profile", "model"]


def h7_f1(feature_set: str, folder: Path = RESULTS) -> pd.DataFrame:
    """Macro F1 of every fold of every variant of the set (columns variante, profile, model, fold, f1_macro)."""
    frames = [
        pd.read_csv(folder / file).query("variante == @variant")
        for file, variant, _ in VARIANTS[feature_set]
    ]
    return pd.concat(frames)[["variante", *CASE, "fold", "f1_macro"]]


def case_means(feature_set: str, folder: Path = RESULTS) -> pd.DataFrame:
    """Mean macro F1 of the folds, one row per case (profile and model) and one column per variant."""
    return h7_f1(feature_set, folder).groupby(["variante", *CASE]).f1_macro.mean().unstack(0)


def h7_ratios(feature_set: str, folder: Path = RESULTS) -> pd.DataFrame:
    """Macro F1 with the slope of the MDT02 over that with the one of the inventory, per case."""
    means = case_means(feature_set, folder)
    ratio = means[MDT02[feature_set]] / means[REFERENCE[feature_set]]
    return ratio.rename("cociente").reset_index().assign(conjunto=feature_set)


def h7_ratios_by_profile(feature_set: str, folder: Path = RESULTS) -> pd.DataFrame:
    """Same proportion as h7_ratios, but with the mean macro F1 of the 4 models of each profile."""
    means = case_means(feature_set, folder).groupby("profile").mean()
    ratio = means[MDT02[feature_set]] / means[REFERENCE[feature_set]]
    return ratio.rename("cociente").reset_index().assign(conjunto=feature_set)


def h7_summary(feature_set: str, folder: Path = RESULTS) -> pd.DataFrame:
    """Per variant, the mean macro F1 and, over the set without slope, how many cases improve or worsen."""
    means = case_means(feature_set, folder)
    change = means.sub(means[NO_SLOPE[feature_set]], axis=0)
    labels = {variant: label for _, variant, label in VARIANTS[feature_set]}
    return pd.DataFrame(
        {
            "variante": [labels[v] for v in means.columns],
            "f1_macro_media": means.mean().values,
            "casos_mejoran": (change > 0).sum().values,
            "casos_empeoran": (change < 0).sum().values,
            "cambio_medio": change.mean().values,
        }
    ).assign(conjunto=feature_set)


def slope_matrix(unified: pd.DataFrame, slope: pd.DataFrame) -> pd.DataFrame:
    """Streets of Albacete by original slope score (rows) and by slope score of the MDT02 (columns)."""
    albacete = unified[unified["ciudad"] == "Albacete"]
    data = albacete.merge(slope[["REFER", "cumple"]], left_on="id_tramo", right_on="REFER")
    mdt02 = data["cumple"].map({True: 1.0, False: 0.1}).rename("mdt02")
    return pd.crosstab(data["puntuacion_pendiente_global"].rename("original"), mdt02)


def save_h7(folder: Path = RESULTS) -> dict[str, pd.DataFrame]:
    """Write the ratios per case and per profile and the summary per variant in reports/results/ (h7-*.csv)."""
    ratios = pd.concat([h7_ratios(fs, folder) for fs in VARIANTS])
    ratios["inferior_al_limite"] = ratios["cociente"] < CLEARLY_INFERIOR_RATIO
    tables = {
        "h7-cocientes": ratios,
        "h7-resumen": pd.concat([h7_summary(fs, folder) for fs in VARIANTS]),
        "h7-cocientes-por-perfil": pd.concat([h7_ratios_by_profile(fs, folder) for fs in VARIANTS]),
    }
    matrix_path, slope_path = PROCESSED_DATA_DIR / "streets_unified.csv", folder / "0.19-pendiente-albacete.csv"
    if matrix_path.exists() and slope_path.exists():  # data/ is not versioned
        slope = pd.read_csv(slope_path)
        tables["h7-matriz-pendiente"] = slope_matrix(pd.read_csv(matrix_path), slope).reset_index()
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    return tables

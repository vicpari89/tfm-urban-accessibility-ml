"""Loss of macro F1 of each subset with respect to "completo", with the threshold of 50 %."""

from pathlib import Path

import numpy as np
import pandas as pd

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.refutation import MODELS
from urban_accessibility_ml.modeling.evaluate import summarize_folds

MODEL_NAMES = {
    "logistic_regression": "regresión logística",
    "random_forest": "random forest",
    "xgboost_balanced": "XGBoost",
    "lightgbm": "LightGBM",
}
# calle and combinado have the same dimensions with the threshold of 50 %, so they are one set
SET_NAMES = {"cartografico_aereo": "cartográfico y aéreo", "calle": "calle y combinado"}
TREES = [MODEL_NAMES[m] for m in MODELS if m != "logistic_regression"]


def _rows(matrix: str, data: pd.DataFrame) -> list[dict]:
    """Mean macro F1 of each set and of "completo", and median ratio by case, per model and set."""
    mean = data.groupby(["feature_set", "model"])["f1_macro"].mean().unstack("model")
    if not np.allclose(mean.loc["calle"], mean.loc["combinado"]):
        raise ValueError("calle and combinado are only one set if they have the same results")
    summary = summarize_folds(data, ["strategy", "feature_set", "profile", "model"])
    cases = summary.pivot_table(
        index=["strategy", "profile", "model"], columns="feature_set", values="f1_macro_mean"
    )
    rows = []
    for subset, set_name in SET_NAMES.items():
        ratios = (cases[subset] / cases["completo"]).groupby("model")
        for model in MODELS:
            rows.append(
                {
                    "modelo": MODEL_NAMES[model],
                    "conjunto": set_name,
                    "matriz": matrix,
                    "f1_conjunto": mean.loc[subset, model],
                    "f1_completo": mean.loc["completo", model],
                    "mediana_cociente_casos_pct": 100 * ratios.median()[model],
                    "n_casos": ratios.size()[model],
                }
            )
    return rows


def _add_loss_range(table: pd.DataFrame) -> None:
    """Minimum and maximum loss per set and matrix, of the 4 models and of the trees only."""
    groups = [table["conjunto"], table["matriz"]]
    trees = table["perdida_pct"].where(table["modelo"].isin(TREES))
    for stat in ("min", "max"):
        table[f"perdida_{stat}_4_modelos_pct"] = (
            table["perdida_pct"].groupby(groups).transform(stat)
        )
        table[f"perdida_{stat}_arboles_descriptivo_pct"] = trees.groupby(groups).transform(stat)


def f1_loss(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Ratio and loss (1 - ratio) of the macro F1 of each set over "completo", in %, per model, set
    and matrix. results is the raw matrix of experiments by name, e.g. {"ajustada": tuned}.
    """
    table = pd.DataFrame([row for matrix, data in results.items() for row in _rows(matrix, data)])
    table["cociente_pct"] = 100 * table["f1_conjunto"] / table["f1_completo"]
    table["perdida_pct"] = 100 - table["cociente_pct"]
    _add_loss_range(table)
    pct = [c for c in table.columns if c.endswith("_pct")]
    table[pct] = table[pct].round(1)
    table[["f1_conjunto", "f1_completo"]] = table[["f1_conjunto", "f1_completo"]].round(3)
    return table


def save_f1_loss(
    tuned: pd.DataFrame, default: pd.DataFrame, folder: Path = REPORTS_DIR / "results"
) -> pd.DataFrame:
    """Compute f1_loss of the tuned and the default matrix and write it in perdida-f1-por-conjunto.csv."""
    table = f1_loss({"ajustada": tuned, "por defecto": default})
    table.to_csv(Path(folder) / "perdida-f1-por-conjunto.csv", index=False)
    return table

"""Importances of H6 (permutation, Gini and SHAP) of the three profiles, and their comparison.

Writes reports/results/h6-permutacion-<perfil>.csv, h6-gini-<perfil>.csv, h6-shap-<perfil>.csv and the h6-*.csv of save_h6.

python -m urban_accessibility_ml.explain.explain_run
"""

from loguru import logger
import pandas as pd
import typer

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.data.pipeline import UNIFIED_FILE
from urban_accessibility_ml.explain.gini import gini_by_fold
from urban_accessibility_ml.explain.permutation import permutation_by_fold
from urban_accessibility_ml.explain.shap_values import shap_by_fold
from urban_accessibility_ml.hypotheses.h6 import H6_PROFILES, save_h6
from urban_accessibility_ml.hypotheses.h6_stability import save_stability
from urban_accessibility_ml.modeling.experiments_run import BEST_PARAMS_FILE
from urban_accessibility_ml.modeling.tuning.tuning_results import load_best_params

app = typer.Typer(help=__doc__)
METHODS = {"permutacion": permutation_by_fold, "gini": gini_by_fold, "shap": shap_by_fold}


@app.command()
def main() -> None:
    """Compute both importances in the 5 folds of the mixed partition and compare the profiles."""
    df, params = pd.read_csv(UNIFIED_FILE), load_best_params(BEST_PARAMS_FILE)
    folder = REPORTS_DIR / "results"
    importances = {}
    for method, compute in METHODS.items():
        tables = []
        for profile in H6_PROFILES:
            table = compute(df, profile, params)
            table.to_csv(folder / f"h6-{method}-{profile}.csv", index=False)
            tables.append(table)
        importances[method] = pd.concat(tables, ignore_index=True)
    save_h6(importances, folder)
    save_stability(importances, folder)
    logger.info(f"Saved the tables of H6 in {folder}")


if __name__ == "__main__":
    app()

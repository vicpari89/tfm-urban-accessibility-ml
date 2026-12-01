"""Permutation importance of one profile for H6, written to reports/results/h6-permutacion-<perfil>.csv.

python -m urban_accessibility_ml.explain.explain_run --profile funcional
"""

from loguru import logger
import pandas as pd
import typer

from urban_accessibility_ml.config import PROFILES, REPORTS_DIR
from urban_accessibility_ml.data.pipeline import UNIFIED_FILE
from urban_accessibility_ml.explain.permutation import permutation_by_fold
from urban_accessibility_ml.modeling.experiments_run import BEST_PARAMS_FILE
from urban_accessibility_ml.modeling.tuning.tuning_results import load_best_params

app = typer.Typer(help=__doc__)


@app.command()
def main(profile: str = typer.Option(..., help=f"One of {PROFILES}.")) -> None:
    """Compute the permutation importance of a profile in the 5 folds of the mixed partition."""
    if profile not in PROFILES:
        raise typer.BadParameter(f"{profile} is not one of {PROFILES}")
    table = permutation_by_fold(
        pd.read_csv(UNIFIED_FILE), profile, load_best_params(BEST_PARAMS_FILE)
    )
    path = REPORTS_DIR / "results" / f"h6-permutacion-{profile}.csv"
    table.to_csv(path, index=False)
    logger.info(f"Saved {path}")


if __name__ == "__main__":
    app()

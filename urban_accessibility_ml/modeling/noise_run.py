"""Run the noise of one case (feature set, model, strategy and profile) and write its summary.

python -m urban_accessibility_ml.modeling.noise_run
"""

from loguru import logger
import pandas as pd
import typer

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.data.pipeline import UNIFIED_FILE
from urban_accessibility_ml.modeling.experiments_run import BEST_PARAMS_FILE
from urban_accessibility_ml.modeling.noise import run_noise, summarize_noise
from urban_accessibility_ml.modeling.tuning.tuning_results import load_best_params

app = typer.Typer(help=__doc__)
ONE_CASE_FILE = REPORTS_DIR / "results" / "ruido-un-caso.csv"


@app.command()
def main(
    feature_set: str = "cartografico_aereo",
    model: str = "random_forest",
    strategy: str = "mixed",
    profile: str = "funcional",
) -> None:
    """Add noise to the test of one case with the tuned model, and write ruido-un-caso.csv."""
    table = run_noise(
        pd.read_csv(UNIFIED_FILE), load_best_params(BEST_PARAMS_FILE),
        [feature_set], [model], [strategy], [profile],
    )  # fmt: skip
    summarize_noise(table).to_csv(ONE_CASE_FILE, index=False)
    logger.info(f"Saved {ONE_CASE_FILE}")


if __name__ == "__main__":
    app()

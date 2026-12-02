"""Add noise to the test of the feature sets from images or maps with the tuned models.

Writes reports/results/ruido.csv. Without options it runs the whole grid (several minutes).

make noise
"""

from pathlib import Path
from typing import Annotated

from loguru import logger
import pandas as pd
import typer

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.data.pipeline import UNIFIED_FILE
from urban_accessibility_ml.modeling.experiments_run import BEST_PARAMS_FILE
from urban_accessibility_ml.modeling.noise import run_noise, summarize_noise
from urban_accessibility_ml.modeling.tuning.tuning_results import load_best_params

app = typer.Typer(help=__doc__)
NOISE_FILE = REPORTS_DIR / "results" / "ruido.csv"


def run_noise_grid(
    df: pd.DataFrame,
    best_params_path: Path = BEST_PARAMS_FILE,
    path: Path = NOISE_FILE,
    overwrite: bool = False,
    **grid: list[str],
) -> None:
    """
    Run the noise (run_noise) and write its summary (summarize_noise) as a CSV.

    :param grid: feature_sets, model_names, strategies or profiles to run, instead of all of them.
    :raises FileExistsError: if the CSV exists and overwrite is False.
    :raises FileNotFoundError: if best_params_path does not exist.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f"Already exists (use --overwrite): {path}")
    table = run_noise(df, load_best_params(best_params_path), **grid)
    summarize_noise(table).to_csv(path, index=False)
    logger.info(f"Saved {path}")


@app.command()
def main(
    feature_set: Annotated[
        list[str] | None, typer.Option(help="Feature sets to run (repeat it).")
    ] = None,
    model: Annotated[list[str] | None, typer.Option(help="Models to run (repeat it).")] = None,
    strategy: Annotated[
        list[str] | None, typer.Option(help="Strategies to run (repeat it).")
    ] = None,
    profile: Annotated[list[str] | None, typer.Option(help="Profiles to run (repeat it).")] = None,
    overwrite: Annotated[bool, typer.Option(help="Write over ruido.csv if it exists.")] = False,
) -> None:
    """Run the noise with the tuned hyperparameters and write ruido.csv."""
    names = {
        "feature_sets": feature_set, "model_names": model, "strategies": strategy, "profiles": profile
    }  # fmt: skip
    try:
        run_noise_grid(
            pd.read_csv(UNIFIED_FILE), overwrite=overwrite, **{k: v for k, v in names.items() if v}
        )
    except (FileExistsError, FileNotFoundError) as e:
        logger.error(e)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()

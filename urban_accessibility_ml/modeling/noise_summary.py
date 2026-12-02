"""Summary of the sensitivity to noise (#11): loss by level and cases that change state.

python -m urban_accessibility_ml.modeling.noise_summary
"""

from pathlib import Path

from loguru import logger
import pandas as pd

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.modeling.noise_run import NOISE_FILE

RESULTS = REPORTS_DIR / "results"
GROUP = ["estrategia", "conjunto", "modelo", "nivel"]  # the profiles of each group are averaged


def loss_by_level(noise: pd.DataFrame) -> pd.DataFrame:
    """
    Relative loss in % per strategy, feature set, model and level, over the profiles (the cases).

    :param noise: ruido.csv, one row per case, model and level.
    :return: mean, minimum and maximum loss, and how many cases gain F1 (negative loss) out of all.
    """
    groups = noise.assign(ganancia=noise["perdida_pct"] < 0).groupby(GROUP)
    summary = groups.agg(
        perdida_media_pct=("perdida_pct", "mean"),
        perdida_min_pct=("perdida_pct", "min"),
        perdida_max_pct=("perdida_pct", "max"),
        casos_con_ganancia=("ganancia", "sum"),
        casos=("ganancia", "size"),
    )
    return summary.reset_index()


def save_noise_summary(noise: pd.DataFrame, folder: Path = RESULTS) -> dict[str, pd.DataFrame]:
    """Compute the tables of the summary and write them in reports/results/ (ruido-*.csv)."""
    tables = {"ruido-perdida": loss_by_level(noise)}
    for name, table in tables.items():
        table.to_csv(Path(folder) / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    save_noise_summary(pd.read_csv(NOISE_FILE))
    logger.info(f"Saved the summary of the noise in {RESULTS}")

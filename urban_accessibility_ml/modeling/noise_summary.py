"""Summary of the sensitivity to noise (#11): loss by level and cases that change state.

python -m urban_accessibility_ml.modeling.noise_summary
make noise-nivel-minimo-resumen  (the summary of the level 0.001, in reports/results/nivel-minimo/)
"""

from pathlib import Path
from typing import Annotated

from loguru import logger
import pandas as pd
import typer

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.refutation import MODELS, STATES, models_below, verdicts
from urban_accessibility_ml.modeling.evaluate import summarize_folds
from urban_accessibility_ml.modeling.experiments_run import TUNED_FILE
from urban_accessibility_ml.modeling.noise_run import NOISE_FILE

app = typer.Typer(help=__doc__)
RESULTS = REPORTS_DIR / "results"
GROUP = ["estrategia", "conjunto", "modelo", "nivel"]  # the profiles of each group are averaged
NO_NOISE = 0.0  # level of the rows without noise
KEYS = ["strategy", "feature_set", "profile", "model"]


def loss_by_level(noise: pd.DataFrame) -> pd.DataFrame:
    """Loss in % per strategy, feature set, model and level: mean, min and max over the profiles."""
    groups = noise.assign(ganancia=noise["perdida_pct"] < 0).groupby(GROUP)
    summary = groups.agg(
        perdida_media_pct=("perdida_pct", "mean"),
        perdida_min_pct=("perdida_pct", "min"),
        perdida_max_pct=("perdida_pct", "max"),
        casos_con_ganancia=("ganancia", "sum"),
        casos=("ganancia", "size"),
    )
    return summary.reset_index()


def noise_states(noise: pd.DataFrame, tuned: pd.DataFrame) -> pd.DataFrame:
    """State of each case with the criterion of 80 % of "completo" of H1, H2 and H5, per level."""
    completo = summarize_folds(tuned[tuned["feature_set"] == "completo"], KEYS)
    parts = [
        _states_of_set(noise, completo, feature_set, level)
        for feature_set in noise["conjunto"].unique()
        for level in [NO_NOISE, *sorted(noise["nivel"].unique())]
    ]
    states = pd.concat(parts, ignore_index=True)
    return _with_the_state_without_noise(states)


def _states_of_set(
    noise: pd.DataFrame, completo: pd.DataFrame, feature_set: str, level: float
) -> pd.DataFrame:
    rows = noise[noise["conjunto"] == feature_set]
    if level == NO_NOISE:  # f1_sin_ruido is the same in every level, so any of them does
        rows, f1_column = rows[rows["nivel"] == rows["nivel"].min()], "f1_sin_ruido"
    else:
        rows, f1_column = rows[rows["nivel"] == level], "f1_con_ruido_media"
    subset = pd.DataFrame(
        {
            "strategy": rows["estrategia"],
            "feature_set": rows["conjunto"],
            "profile": rows["perfil"],
            "model": rows["modelo"],
            "f1_macro_mean": rows[f1_column],
        }
    )
    flags = models_below(pd.concat([completo, subset], ignore_index=True), feature_set)
    table = flags.assign(modelos_por_debajo=flags.sum(axis=1), estado=verdicts(flags))
    table = table.reset_index().rename(columns={"strategy": "estrategia", "profile": "perfil"})
    return table.assign(conjunto=feature_set, nivel=level)


def _with_the_state_without_noise(states: pd.DataFrame) -> pd.DataFrame:
    case = ["conjunto", "estrategia", "perfil"]
    without = states[states["nivel"] == NO_NOISE][[*case, "estado"]]
    states = states.merge(without.rename(columns={"estado": "estado_sin_ruido"}), on=case)
    states["cambia"] = states["estado"] != states["estado_sin_ruido"]
    columns = ["conjunto", "nivel", "estrategia", "perfil", "modelos_por_debajo", "estado"]
    return states[[*columns, "estado_sin_ruido", "cambia", *MODELS]]  # MODELS: True if below 80 %


def state_distribution(states: pd.DataFrame) -> pd.DataFrame:
    """Per feature set and level: cases in each state."""
    counts = states.groupby(["conjunto", "nivel", "estado"]).size().unstack("estado")
    counts = counts.reindex(columns=STATES).fillna(0).astype(int)
    return counts.rename_axis(columns=None).reset_index()


def state_changes(states: pd.DataFrame) -> pd.DataFrame:
    """Per feature set and level with noise: cases that go from a state without noise to another."""
    order = pd.CategoricalDtype(STATES, ordered=True)
    changed = states[states["cambia"]].astype({"estado_sin_ruido": order, "estado": order})
    keys = ["conjunto", "nivel", "estado_sin_ruido", "estado"]
    table = changed.groupby(keys, observed=True).size().rename("casos").reset_index()
    return table.astype({"estado_sin_ruido": str, "estado": str})


def save_noise_summary(
    noise: pd.DataFrame, tuned: pd.DataFrame, folder: Path = RESULTS
) -> dict[str, pd.DataFrame]:
    """Compute the tables of the summary and write them in the folder (ruido-*.csv), creating it."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    states = noise_states(noise, tuned)
    tables = {
        "ruido-perdida": loss_by_level(noise),
        "ruido-estado-por-caso": states,
        "ruido-reparto-casos": state_distribution(states),
        "ruido-cambios": state_changes(states),
    }
    for name, table in tables.items():
        table.to_csv(Path(folder) / f"{name}.csv", index=False)
    return tables


@app.command()
def main(
    noise_file: Annotated[Path, typer.Option(help="CSV of the noise to summarize.")] = NOISE_FILE,
    folder: Annotated[
        Path, typer.Option(help="Folder where the ruido-*.csv are written.")
    ] = RESULTS,
) -> None:
    """Summarize the noise CSV (ruido.csv by default) and write the ruido-*.csv in the folder."""
    save_noise_summary(pd.read_csv(noise_file), pd.read_csv(TUNED_FILE), folder)
    logger.info(f"Saved the summary of the noise in {folder}")


if __name__ == "__main__":
    app()

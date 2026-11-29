"""Figures of notebook 0.15 (robustness of H1, H2 and H5 against the threshold)."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from urban_accessibility_ml.config import THRESHOLDS
from urban_accessibility_ml.hypotheses.refutation import (
    CASES,
    HYPOTHESES,
    MODELS,
    STATES,
    STRATEGIES,
    models_below_grid,
    verdict_counts,
)
from urban_accessibility_ml.plotting.plots import (
    CMAP_SEC,
    save_figure,
    sequential_colors,
    use_style,
)

FOLDER = "0.15-contraste-hipotesis"


def threshold_label(sets: pd.DataFrame, hypothesis: str, t: int, sep: str = " ") -> str:
    """Label of a threshold, with a note if the set is empty or repeats the one of a previous threshold."""
    rows = sets[sets["feature_set"] == HYPOTHESES[hypothesis]]
    notice = ""
    if t not in rows["threshold"].values:
        notice = "vacío"
    else:
        first_seen = {}
        for u, dims in zip(rows["threshold"], rows["dimensions"]):
            first_seen.setdefault(dims, u)
            if u == t and first_seen[dims] != t:
                notice = f"={first_seen[dims]} %"
    return f"{t} %" + (f"{sep}({notice})" if notice else "")


def plot_verdict_bars(by_all: dict[int, pd.DataFrame], sets: pd.DataFrame) -> None:
    """Stacked bars with the cases in each state per threshold, one panel per hypothesis."""
    use_style()
    fig, axes = plt.subplots(1, len(HYPOTHESES), figsize=(10, 3.3), sharey=True)
    for ax, hypothesis in zip(axes, HYPOTHESES):
        verdict_counts(by_all, hypothesis).plot(
            kind="bar", stacked=True, color=sequential_colors(len(STATES)), rot=0, ax=ax, legend=False
        )
        ax.set_title(f"{hypothesis} ({HYPOTHESES[hypothesis]})")
        for container, color in zip(ax.containers, ["black", "white", "white"]):
            numbers = [str(int(n)) if n else "" for n in container.datavalues]
            ax.bar_label(container, labels=numbers, label_type="center", color=color)
        ax.set_xlabel("umbral (%)")
        ax.set_xticklabels([threshold_label(sets, hypothesis, t, "\n") for t in THRESHOLDS])
    axes[0].set_ylabel("número de casos")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure("robustez_umbral_barras", FOLDER, fig=fig)
    plt.show()


def plot_threshold_map(by_all: dict[int, pd.DataFrame], sets: pd.DataFrame, hypothesis: str) -> None:
    """Map of the models below 80 % per case (columns) and threshold (rows) of a hypothesis."""
    use_style()
    grid = models_below_grid(by_all, hypothesis)
    text = grid.astype("Int64").astype(str).replace("<NA>", "")

    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.set_facecolor("#D9D9D9")  # gris, para los conjuntos vacíos
    sns.heatmap(
        grid, mask=grid.isna(), annot=text, fmt="", cmap=CMAP_SEC, vmin=0, vmax=len(MODELS),
        cbar=False, linewidths=1, linecolor="#CCCCCC", ax=ax,
    )
    ax.set_yticklabels([threshold_label(sets, hypothesis, t) for t in THRESHOLDS], rotation=0)
    ax.set_xticklabels([profile for _, profile in CASES], rotation=90)
    ax.set_xlabel("")
    ax.set_ylabel("umbral")
    for i, strategy in enumerate(STRATEGIES):
        ax.text(i * 4 + 2, -0.3, strategy, ha="center", va="bottom", fontweight="bold")
    for x in (4, 8):
        ax.axvline(x, color="black", linewidth=1)
    ax.set_title(f"Número de modelos (de {len(MODELS)}) cuya F1 macro es inferior\nal 80 % de la del conjunto completo", pad=24)
    save_figure(f"robustez_umbral_{hypothesis}", FOLDER, fig=fig)
    plt.show()

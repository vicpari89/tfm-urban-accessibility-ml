"""Figures of chapter 6 of the thesis, in Spanish, to reports/figures/memoria/."""

import functools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urban_accessibility_ml.config import THRESHOLDS
from urban_accessibility_ml.hypotheses.refutation import (
    HYPOTHESES,
    STATES,
    verdict_counts,
)
from urban_accessibility_ml.plotting.plots import save_figure, sequential_colors
from urban_accessibility_ml.preprocessing.features import sensitivity_sets

FOLDER = "memoria"
DPI = 300
BODY_WIDTH = (
    6.3  # inches: width of the text of the page, for the figures of the body of the thesis
)
BODY_RC = {  # 8 pt for labels and numbers, 9 pt for the titles of the panels
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.titlesize": 9,
}
HYPOTHESIS_TITLES = {
    "H1": "H1 (cartográfico y aéreo)",
    "H2": "H2 (calle)",
    "H5": "H5 (combinado)",
}


def body_figure(func):
    """Draw the figure with the font sizes of BODY_RC (the figures of the body of the thesis)."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(BODY_RC):
            return func(*args, **kwargs)

    return wrapper


def threshold_text(threshold: int) -> str:
    """ "umbral del 40 %"."""
    return f"umbral del {threshold} %"


def save(fig, name: str) -> None:
    """Save the figure in reports/figures/memoria/ as a PNG of 300 dpi."""
    save_figure(name, FOLDER, fig=fig, dpi=DPI)
    plt.close(fig)


def threshold_labels(feature_set: str, thresholds: list[int] = THRESHOLDS) -> dict[int, str]:
    """Label of each threshold, with a note if the set is empty or repeats a previous one ("umbral del 60 % (= 50 %)")."""
    table, _ = sensitivity_sets()
    rows = table[table["feature_set"] == feature_set]
    first_seen: dict[tuple, int] = {}
    notes = {}
    for t in thresholds:
        match = rows[rows["threshold"] == t]
        if match.empty:
            notes[t] = "vacío"
            continue
        dims = match["dimensions"].iloc[0]
        first = first_seen.setdefault(dims, t)
        notes[t] = f"= {first} %" if first != t else ""
    return {t: threshold_text(t) + (f" ({n})" if n else "") for t, n in notes.items()}


# -- Stacked bars by threshold -----------------------------------------------------------------


@body_figure
def figure_bars(summaries: dict[int, pd.DataFrame]) -> None:
    """Stacked bars with the 12 cases in the 3 states, by hypothesis and threshold."""
    fig, axes = plt.subplots(1, len(HYPOTHESES), figsize=(BODY_WIDTH, 3.3), sharey=True)
    colors = sequential_colors(len(STATES))
    for ax, hypothesis in zip(axes, HYPOTHESES):
        counts = verdict_counts(summaries, hypothesis)
        bottom = np.zeros(len(counts))
        for state, color, text_color in zip(STATES, colors, ["black", "white", "white"]):
            values = counts[state].to_numpy()
            ax.bar(range(len(counts)), values, bottom=bottom, color=color, label=state, width=0.7)
            for x, (v, b) in enumerate(zip(values, bottom)):
                if v:
                    ax.text(
                        x,
                        b + v / 2,
                        str(int(v)),
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=8,
                    )
            bottom += values
        labels = threshold_labels(HYPOTHESES[hypothesis])
        ticks = []
        for t in counts.index:
            note = (
                labels[t][labels[t].find("(") + 1 : -1].replace("= ", "=")
                if "(" in labels[t]
                else ""
            )
            ticks.append(f"{t} %" + (f"\n{note}" if note else ""))
        ax.set_xticks(range(len(counts)), ticks)
        ax.set_title(HYPOTHESIS_TITLES[hypothesis])
        ax.set_xlabel("umbral de viabilidad")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("número de casos (de 12)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "reparto_casos_por_umbral")

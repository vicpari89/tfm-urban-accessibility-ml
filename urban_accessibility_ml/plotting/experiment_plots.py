"""Figures of notebooks 0.10 (matrix of experiments) and 0.14 (sensitivity to the threshold)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urban_accessibility_ml.config import (
    CLEARLY_INFERIOR_RATIO,
    FEATURE_SETS,
    PROFILES,
    THRESHOLDS,
)
from urban_accessibility_ml.hypotheses.refutation import STRATEGIES
from urban_accessibility_ml.plotting.plots import SERIES, save_figure, use_style

SUBSETS = [feature_set for feature_set in FEATURE_SETS if feature_set != "completo"]
SHORT_NAMES = {"cartografico_aereo": "cart.\naéreo", "calle": "calle", "combinado": "comb."}
PROFILE_COLORS = dict(zip(PROFILES, SERIES))


def plot_f1_by_set(summary: pd.DataFrame, model: str) -> None:
    """Dibuja y guarda la F1 macro por conjunto, estrategia y perfil de un modelo."""
    use_style()
    x = np.arange(len(FEATURE_SETS))
    width = 0.2

    fig, axes = plt.subplots(1, len(STRATEGIES), figsize=(13, 4.6), sharey=True)
    for ax, strategy in zip(axes, STRATEGIES):
        data = summary[(summary["model"] == model) & (summary["strategy"] == strategy)]
        for i, profile in enumerate(PROFILES):
            rows = data[data["profile"] == profile].set_index("feature_set").loc[FEATURE_SETS]
            positions = x + (i - (len(PROFILES) - 1) / 2) * width
            ax.bar(
                positions,
                rows["f1_macro_mean"],
                width,
                yerr=rows["f1_macro_std"].fillna(0),
                color=PROFILE_COLORS[profile],
                label=profile,
                error_kw={"linewidth": 1},
            )
            # 80 % de la F1 macro de completo del mismo modelo, estrategia y perfil
            ax.hlines(
                np.full(
                    len(FEATURE_SETS),
                    CLEARLY_INFERIOR_RATIO * rows.loc["completo", "f1_macro_mean"],
                ),
                positions - width / 2,
                positions + width / 2,
                colors="black",
                linestyles="--",
                linewidth=1,
                label="80 % de completo" if i == 0 else None,
            )
        ax.set_title(strategy)
        ax.set_xticks(x, FEATURE_SETS)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(f"F1 macro ({model})")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(f"f1_macro_por_conjunto_{model}", "0.10-matriz-experimentos", fig=fig)
    plt.show()


def plot_ratio_heatmap(summary: pd.DataFrame, model: str) -> None:
    """Dibuja y guarda el mapa de calor de la F1 macro respecto a completo de un modelo."""
    use_style()
    heat = summary[summary["model"] == model].pivot_table(
        index=["strategy", "profile"], columns=["threshold", "feature_set"], values="ratio"
    )
    heat = heat.reindex(
        index=pd.MultiIndex.from_product([STRATEGIES, PROFILES]),
        columns=pd.MultiIndex.from_product([THRESHOLDS, SUBSETS]),
    )
    heat = heat.dropna(axis=1, how="all")  # conjuntos vacíos

    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(heat.values, cmap="RdYlGn", vmin=0.5, vmax=1.1, aspect="auto")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = heat.values[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold" if value < CLEARLY_INFERIOR_RATIO else "normal",
            )
    ax.set_xticks(range(heat.shape[1]), [SHORT_NAMES[fs] for _, fs in heat.columns])
    ax.set_yticks(range(heat.shape[0]), [f"{s} · {p}" for s, p in heat.index])
    for j in range(1, heat.shape[1]):
        if heat.columns[j][0] != heat.columns[j - 1][0]:
            ax.axvline(j - 0.5, color="white", linewidth=3)
    for i in range(len(PROFILES), heat.shape[0], len(PROFILES)):
        ax.axhline(i - 0.5, color="white", linewidth=3)
    for threshold in THRESHOLDS:
        positions = [j for j, (t, _) in enumerate(heat.columns) if t == threshold]
        ax.text(np.mean(positions), -0.9, f"umbral {threshold}", ha="center", fontweight="bold")
    ax.set_title(model, pad=30)
    ax.tick_params(length=0)
    ax.grid(False)
    fig.colorbar(
        image, ax=ax, label="F1 macro respecto a completo (en negrita, por debajo del 80 %)"
    )
    fig.tight_layout()
    save_figure(f"f1_respecto_a_completo_mapa_calor_{model}", "0.14-sensibilidad-umbral", fig=fig)
    plt.show()

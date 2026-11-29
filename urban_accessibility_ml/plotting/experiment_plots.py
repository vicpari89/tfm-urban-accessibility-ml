"""Figure of notebook 0.10 (matrix of experiments)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urban_accessibility_ml.config import CLEARLY_INFERIOR_RATIO, FEATURE_SETS, PROFILES
from urban_accessibility_ml.hypotheses.refutation import STRATEGIES
from urban_accessibility_ml.plotting.plots import SERIES, save_figure, use_style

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

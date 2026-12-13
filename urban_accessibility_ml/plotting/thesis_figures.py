"""
Figures of chapter 6 of the thesis, in Spanish, to reports/figures/memoria/.

python -m urban_accessibility_ml.plotting.thesis_figures
"""

import functools
from itertools import product

from matplotlib.colors import BoundaryNorm, to_rgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urban_accessibility_ml.config import (
    CLEARLY_INFERIOR_RATIO,
    DIMENSIONS,
    FEATURE_SETS,
    PROFILES,
    REPORTS_DIR,
    THRESHOLDS,
)
from urban_accessibility_ml.hypotheses.f1_loss import save_f1_loss
from urban_accessibility_ml.hypotheses.h3 import save_h3
from urban_accessibility_ml.hypotheses.h4 import save_h4
from urban_accessibility_ml.hypotheses.h6 import H6_PROFILES, TOP_K
from urban_accessibility_ml.hypotheses.h7 import (
    MDT02 as MDT02_H7,
    REFERENCE as REFERENCE_H7,
    VARIANTS as VARIANTS_H7,
    h7_f1,
    save_h7,
)
from urban_accessibility_ml.hypotheses.refutation import (
    CASES,
    HYPOTHESES,
    MODELS,
    STATES,
    STRATEGIES,
    models_below,
    models_below_grid,
    summaries_by_threshold,
    verdict_counts,
)
from urban_accessibility_ml.modeling.evaluate import summarize_folds
from urban_accessibility_ml.modeling.noise import NOISY_FEATURE_SETS
from urban_accessibility_ml.plotting.palettes import SERIES
from urban_accessibility_ml.plotting.plots import (
    CMAP_SEC,
    save_figure,
    sequential_colors,
    use_style,
)
from urban_accessibility_ml.preprocessing.features import sensitivity_sets

RESULTS = REPORTS_DIR / "results"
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
DIMENSION_LABELS = {
    "pendiente": "pendiente",
    "anchura": "anchura",
    "pavimento": "pavimento",
    "cruces": "cruces",
    "senalizacion": "señalización",
    "iluminacion": "iluminación",
    "mobiliario": "mobiliario",
}
HYPOTHESIS_TITLES = {
    "H1": "H1 (cartográfico y aéreo)",
    "H2": "H2 (calle)",
    "H5": "H5 (combinado)",
}
STRATEGY_LABELS = {
    "within_city": "dentro de la ciudad",
    "mixed": "mezclada",
    "cross_city": "entre ciudades",
}
PROFILE_LABELS = {
    "global": "global",
    "funcional": "funcional",
    "sensorial": "sensorial",
    "cognitiva": "cognitivo",
}
SET_LABELS = {
    "cartografico_aereo": "cartográfico y aéreo",
    "calle": "calle",
    "combinado": "combinado",
    "completo": "completo",
}
MODEL_LABELS = {
    "logistic_regression": "regresión logística",
    "random_forest": "random forest",
    "xgboost_balanced": "XGBoost",
    "lightgbm": "LightGBM",
}
MODEL_FILES = {
    "logistic_regression": "regresion_logistica",
    "random_forest": "random_forest",
    "xgboost_balanced": "xgboost",
    "lightgbm": "lightgbm",
}
# One style per model in every figure: Okabe-Ito colours (colour-blind safe) and a second channel
# that does not depend on the colour (marker and line style in the lines, hatch in the bars).
MODEL_COLORS = {
    "logistic_regression": "#0072B2",
    "random_forest": "#009E73",
    "xgboost_balanced": "#D55E00",
    "lightgbm": "#CC79A7",
}
MODEL_MARKERS = {
    "logistic_regression": "o",
    "random_forest": "s",
    "xgboost_balanced": "^",
    "lightgbm": "D",
}
MODEL_LINESTYLES = {
    "logistic_regression": "-",
    "random_forest": "--",
    "xgboost_balanced": "-.",
    "lightgbm": ":",
}
MODEL_HATCHES = {
    "logistic_regression": "",
    "random_forest": "//",
    "xgboost_balanced": "xx",
    "lightgbm": "..",
}
LIMIT = f"{CLEARLY_INFERIOR_RATIO * 100:.0f} %"  # "80 %"
PROFILE_COLORS = dict(zip(PROFILES, SERIES))
SUBSETS = [f for f in FEATURE_SETS if f != "completo"]
SHORT_SET_LABELS = {
    "cartografico_aereo": "cart.\ny aéreo",
    "calle": "calle",
    "combinado": "comb.",
    "completo": "completo",
}
STRATEGY_COLORS = dict(zip(STRATEGIES, SERIES))
MARKERS = dict(zip(PROFILES, ["o", "s", "^", "D"]))


def text_on(face) -> str:
    """Black or white, whichever has more contrast (WCAG) with the colour of the background."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(face))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else "black"


def body_figure(func):
    """Draw the figure with the font sizes of BODY_RC (the figures of the body of the thesis)."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(BODY_RC):
            return func(*args, **kwargs)

    return wrapper


def comma(value: float, digits: int = 2) -> str:
    """A number with a decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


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
        for state, color in zip(STATES, colors):
            text_color = text_on(color)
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


# -- Detail by threshold and case (H1, H2 and H5) ------------------------------------------------


def figure_threshold_map(summaries: dict[int, pd.DataFrame], hypothesis: str) -> None:
    """Map of the models below 80 % in each case (columns) and threshold (rows) of a hypothesis."""
    norm = BoundaryNorm(np.arange(-0.5, len(MODELS) + 1), CMAP_SEC.N)
    feature_set = HYPOTHESES[hypothesis]
    grid = models_below_grid(summaries, hypothesis)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_facecolor("#D9D9D9")  # grey: the set is empty
    image = ax.imshow(np.ma.masked_invalid(grid.values), cmap=CMAP_SEC, norm=norm, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid.values[i, j]
            if not np.isnan(value):
                ax.text(
                    j,
                    i,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontweight="bold",
                    color=text_on(image.cmap(image.norm(value))),
                )
    labels = threshold_labels(feature_set)
    ax.set_yticks(range(len(THRESHOLDS)), [labels[t] for t in THRESHOLDS])
    ax.set_xticks(range(len(CASES)), [PROFILE_LABELS[p] for _, p in CASES], rotation=90)
    for k, strategy in enumerate(STRATEGIES):
        ax.text(
            k * len(PROFILES) + (len(PROFILES) - 1) / 2,
            -0.75,
            STRATEGY_LABELS[strategy],
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    for x in (3.5, 7.5):
        ax.axvline(x, color="black", linewidth=1)
    ax.set_xticks(np.arange(-0.5, len(CASES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(THRESHOLDS)), minor=True)
    ax.grid(which="minor", color="#CCCCCC", linewidth=0.8)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(HYPOTHESIS_TITLES[hypothesis], pad=22)
    colorbar = fig.colorbar(image, ax=ax, ticks=range(len(MODELS) + 1), pad=0.02)
    colorbar.set_label(f"Modelos (de {len(MODELS)}) por debajo\ndel {LIMIT} del conjunto completo")
    if grid.isna().any().any():
        ax.set_xlabel(
            "En gris, conjunto sin dimensiones", loc="right", fontsize=8, color="#4A4D5C"
        )
    save(fig, f"robustez_umbral_{hypothesis.lower()}")


def figure_threshold_maps(summaries: dict[int, pd.DataFrame]) -> None:
    """One map per hypothesis."""
    for hypothesis in HYPOTHESES:
        figure_threshold_map(summaries, hypothesis)


# -- Heat maps of macro F1 with respect to "completo" -------------------------------------------


def figure_heatmap(summaries: dict[int, pd.DataFrame], model: str) -> None:
    """Map of the macro F1 of each set over that of "completo" (colour saturated at 1.0, real value shown)."""
    stacked = pd.concat([s.assign(threshold=t) for t, s in summaries.items()])
    reference = (
        stacked[stacked["feature_set"] == "completo"]
        .drop_duplicates(["strategy", "profile", "model"])[
            ["strategy", "profile", "model", "f1_macro_mean"]
        ]
        .rename(columns={"f1_macro_mean": "completo"})
    )
    data = stacked[stacked["feature_set"] != "completo"].merge(
        reference, on=["strategy", "profile", "model"]
    )
    data["ratio"] = data["f1_macro_mean"] / data["completo"]
    heat = data[data["model"] == model].pivot_table(
        index=["strategy", "profile"], columns=["threshold", "feature_set"], values="ratio"
    )
    heat = heat.reindex(
        index=pd.MultiIndex.from_tuples(CASES),
        columns=pd.MultiIndex.from_product([THRESHOLDS, SUBSETS]),
    )
    heat = heat.dropna(axis=1, how="all")
    shown = heat.clip(upper=1.0)
    fig, ax = plt.subplots(figsize=(10.5, 6))
    image = ax.imshow(shown.values, cmap=CMAP_SEC, vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = shown.values[i, j]  # saturated, only to choose the colour of the text
            ax.text(
                j,
                i,
                comma(heat.values[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color=text_on(image.cmap(image.norm(value))),
                fontweight="bold" if heat.values[i, j] < CLEARLY_INFERIOR_RATIO else "normal",
            )
    ax.set_xticks(range(heat.shape[1]), [SHORT_SET_LABELS[fs] for _, fs in heat.columns])
    ax.set_yticks(
        range(heat.shape[0]),
        [f"{STRATEGY_LABELS[s]} · {PROFILE_LABELS[p]}" for s, p in heat.index],
    )
    for j in range(1, heat.shape[1]):
        if heat.columns[j][0] != heat.columns[j - 1][0]:
            ax.axvline(j - 0.5, color="white", linewidth=3)
    for i in range(len(PROFILES), heat.shape[0], len(PROFILES)):
        ax.axhline(i - 0.5, color="white", linewidth=3)
    for t in THRESHOLDS:
        positions = [j for j, (u, _) in enumerate(heat.columns) if u == t]
        ax.text(np.mean(positions), -0.9, threshold_text(t), ha="center", fontweight="bold")
    ax.set_title(MODEL_LABELS[model], pad=30)
    ax.tick_params(length=0)
    ax.grid(False)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label(
        "F1 macro respecto a la del conjunto completo\n"
        "(color saturado en 1,0 para los valores mayores; en negrita, por debajo de 0,8)"
    )
    fig.tight_layout()
    save(fig, f"f1_respecto_a_completo_{MODEL_FILES[model]}")


def figure_heatmaps(summaries: dict[int, pd.DataFrame]) -> None:
    """One map per model."""
    for model in MODELS:
        figure_heatmap(summaries, model)


# -- Macro F1 by feature set ---------------------------------------------------------------------


@body_figure
def figure_f1_by_set(tuned: pd.DataFrame) -> None:
    """One figure per model: macro F1 by set, strategy and profile, with the deviation and the 80 % of "completo"."""
    summary = summarize_folds(tuned, ["strategy", "feature_set", "profile", "model"])
    sets = FEATURE_SETS
    x = np.arange(len(sets))
    width = 0.2
    for model in MODELS:
        fig, axes = plt.subplots(1, len(STRATEGIES), figsize=(BODY_WIDTH, 3.6), sharey=True)
        for ax, strategy in zip(axes, STRATEGIES):
            data = summary[(summary["model"] == model) & (summary["strategy"] == strategy)]
            for i, profile in enumerate(PROFILES):
                rows = data[data["profile"] == profile].set_index("feature_set").loc[sets]
                positions = x + (i - (len(PROFILES) - 1) / 2) * width
                mean, std = (
                    rows["f1_macro_mean"].to_numpy(),
                    rows["f1_macro_std"].fillna(0).to_numpy(),
                )
                error = np.vstack(
                    [np.minimum(std, mean), np.minimum(std, 1 - mean)]
                )  # inside [0, 1]
                ax.bar(
                    positions,
                    mean,
                    width,
                    yerr=error,
                    color=PROFILE_COLORS[profile],
                    label=PROFILE_LABELS[profile],
                    error_kw={"linewidth": 1},
                )
                limit = CLEARLY_INFERIOR_RATIO * rows.loc["completo", "f1_macro_mean"]
                ax.hlines(
                    np.full(len(sets), limit),
                    positions - width / 2,
                    positions + width / 2,
                    colors="black",
                    linewidth=1.2,
                    label=f"{LIMIT} del completo" if i == 0 else None,
                )
            ax.set_title(STRATEGY_LABELS[strategy].capitalize())
            ax.set_xticks(x, [SHORT_SET_LABELS[s] for s in sets])
            ax.set_ylim(0, 1)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel(f"F1 macro ({MODEL_LABELS[model]})")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            names,
            loc="lower center",
            ncol=len(names),
            frameon=False,
            bbox_to_anchor=(0.5, 0.05),
        )
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        fig.text(
            0.5,
            0.005,
            "Hiperparámetros ajustados y umbral del 50 %",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#4A4D5C",
        )
        save(fig, f"f1_macro_por_conjunto_{MODEL_FILES[model]}")


def f1_percentage(results: pd.DataFrame) -> pd.DataFrame:
    """Mean macro F1 of each subset over that of "completo", in %, per set (rows) and model (columns)."""
    mean = results.groupby(["feature_set", "model"])["f1_macro"].mean().unstack("model")[MODELS]
    return mean.loc[SUBSETS] / mean.loc["completo"] * 100


@body_figure
def figure_f1_percentage(tuned: pd.DataFrame, default: pd.DataFrame) -> None:
    """Macro F1 of each subset as a percentage of "completo", with the tuned and the default matrix."""
    series = {"Ajustada": f1_percentage(tuned), "Por defecto": f1_percentage(default)}
    colors = sequential_colors(4)[1:4:2]  # light and dark
    x = np.arange(len(SUBSETS))
    width = 0.36
    fig, axes = plt.subplots(2, 2, figsize=(BODY_WIDTH, 4.4), sharex=True, sharey=True)
    for ax, model in zip(axes.ravel(), MODELS):
        for k, (label, data) in enumerate(series.items()):
            positions = x + (k - 0.5) * width
            values = data[model].to_numpy()
            ax.bar(positions, values, width, color=colors[1 - k], label=label)
            for position, value in zip(positions, values):
                below = (
                    value < 100 * CLEARLY_INFERIOR_RATIO
                )  # inside the bar, away from the 80 % line
                ax.text(
                    position,
                    value - 1.5 if below else value + 1.5,
                    comma(value, 1),
                    ha="center",
                    va="top" if below else "bottom",
                    color="white" if below else "black",
                    fontsize=8,
                )
        ax.axhline(
            100 * CLEARLY_INFERIOR_RATIO,
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"{LIMIT} del completo",
        )
        ax.set_title(MODEL_LABELS[model])
        ax.set_xticks(x, [SET_LABELS[s].replace(" y ", "\ny ") for s in SUBSETS])
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20), [f"{t} %" for t in range(0, 101, 20)])
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("F1 macro respecto\nal completo")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="lower center",
        ncol=len(names),
        frameon=False,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.text(0.5, 0.005, "Umbral del 50 %", ha="center", va="bottom", fontsize=8, color="#4A4D5C")
    save(fig, "f1_porcentaje_del_completo")


# -- Figure A (6.1) -----------------------------------------------------------------------------


def _models_below_grid(summary: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Number of models below 80 % per strategy (rows) and profile (columns)."""
    count = models_below(summary, feature_set).sum(axis=1)
    return count.unstack("profile").reindex(index=STRATEGIES, columns=PROFILES)


def draw_case_map(ax, grid: pd.DataFrame, title: str, norm: BoundaryNorm):
    """A map of 3 strategies x 4 profiles with the number of models below 80 % in each cell."""
    image = ax.imshow(grid.values, cmap=CMAP_SEC, norm=norm, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = int(grid.values[i, j])
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=8,
                color=text_on(image.cmap(image.norm(value))),
                fontweight="bold",
            )
    ax.set_xticks(range(grid.shape[1]), [PROFILE_LABELS[p] for p in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [STRATEGY_LABELS[s] for s in grid.index])
    ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.shape[0]), minor=True)
    ax.grid(which="minor", color="#CCCCCC", linewidth=1)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    ax.set_title(title)
    for side in ax.spines.values():
        side.set_visible(False)
    return image


@body_figure
def figure_a(summary: pd.DataFrame, matrix: str = "tuned") -> None:
    """Figure A: models (of 4) below 80 % of "completo" per strategy and profile, H1 and H2 = H5 at 50 %."""
    h1 = _models_below_grid(summary, HYPOTHESES["H1"])
    h2 = _models_below_grid(summary, HYPOTHESES["H2"])
    h5 = _models_below_grid(summary, HYPOTHESES["H5"])
    assert h2.equals(h5), "calle and combinado must be the same with the threshold of 50 %"
    norm = BoundaryNorm(np.arange(-0.5, len(MODELS) + 1), CMAP_SEC.N)
    fig, axes = plt.subplots(1, 2, figsize=(BODY_WIDTH + 0.8, 2.6), sharey=True)
    image = draw_case_map(axes[0], h1, HYPOTHESIS_TITLES["H1"], norm)
    draw_case_map(axes[1], h2, "H2 y H5 (calle y combinado)", norm)
    colorbar = fig.colorbar(image, ax=axes, ticks=range(len(MODELS) + 1), shrink=0.85, pad=0.02)
    colorbar.set_label(f"Modelos (de {len(MODELS)}) por debajo\ndel {LIMIT} del conjunto completo")
    save(fig, "mapa_casos_h1_h2_h5_umbral_50" + ("" if matrix == "tuned" else "_defecto"))


# -- Figure B (6.4) -----------------------------------------------------------------------------


@body_figure
def figure_b(states: pd.DataFrame) -> None:
    """Figure B: models (of 4) in which "combinado" improves on the best of the other two sets."""
    thresholds = sorted(states["threshold"].unique())
    norm = BoundaryNorm(np.arange(-0.5, len(MODELS) + 1), CMAP_SEC.N)
    fig, axes = plt.subplots(1, len(thresholds), figsize=(BODY_WIDTH + 0.8, 2.6), sharey=True)
    for ax, t in zip(axes, thresholds):
        grid = (
            states[states["threshold"] == t]
            .pivot(index="strategy", columns="profile", values="modelos_con_mejora")
            .reindex(index=STRATEGIES, columns=PROFILES)
        )
        image = draw_case_map(ax, grid, threshold_text(t).capitalize(), norm)
    colorbar = fig.colorbar(image, ax=axes, ticks=range(len(MODELS) + 1), shrink=0.85, pad=0.02)
    colorbar.set_label(f"Modelos (de {len(MODELS)}) en los que\ncombinado mejora")
    save(fig, "h3_mejora_combinado_por_caso")


# -- Figure of H4 (6.5) -------------------------------------------------------------------------


# matrix -> (value of "matriz" in the ratios, hyperparameters in the note, suffix of the file)
H4_MATRICES = {
    "tuned": ("ajustada", "ajustados", ""),
    "default": ("por defecto", "por defecto", "_defecto"),
}


def _direction_title(direction: str) -> str:
    return direction.replace("->", " → ")


def _write_ratio_above_bar(ax, position: float, value: float) -> None:
    # vertical, so that the four values of a profile fit side by side, and on white so the 80 % line does not cross them
    ax.text(
        position,
        value + 0.02,
        comma(value),
        rotation=90,
        ha="center",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
    )


def _draw_ratios_of_direction(ax, data: pd.DataFrame) -> None:
    """Profiles on the x axis, one bar per model with its ratio, and the 80 % line."""
    width = 0.2
    x = np.arange(len(PROFILES))
    for i, model in enumerate(MODELS):
        values = data[data["modelo"] == model].set_index("perfil").loc[PROFILES, "cociente"]
        positions = x + (i - (len(MODELS) - 1) / 2) * width
        ax.bar(
            positions,
            values,
            width,
            color=MODEL_COLORS[model],
            edgecolor="white",
            hatch=MODEL_HATCHES[model],
            label=MODEL_LABELS[model],
        )
        for position, value in zip(positions, values):
            _write_ratio_above_bar(ax, position, value)
    ax.axhline(
        CLEARLY_INFERIOR_RATIO,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"{LIMIT} de la F1 macro dentro de la ciudad",
    )
    ax.set_xticks(x, [PROFILE_LABELS[p] for p in PROFILES])
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.arange(0, 1.21, 0.2), [comma(t, 1) for t in np.arange(0, 1.21, 0.2)])
    ax.grid(axis="x", visible=False)


@body_figure
def figure_h4(ratios: pd.DataFrame, matrix: str = "tuned") -> None:
    """One panel per direction: macro F1 between cities over macro F1 within the destination city."""
    name, hyperparameters, suffix = H4_MATRICES[matrix]
    data = ratios[ratios["matriz"] == name]
    directions = data["direccion"].unique()
    fig, axes = plt.subplots(1, len(directions), figsize=(BODY_WIDTH, 3.6), sharey=True)
    for ax, direction in zip(axes, directions):
        _draw_ratios_of_direction(ax, data[data["direccion"] == direction])
        ax.set_title(_direction_title(direction))
    axes[0].set_ylabel("F1 macro entre ciudades /\nF1 macro dentro de la\nciudad de destino")
    handles, names = axes[0].get_legend_handles_labels()
    handles, names = handles[1:] + handles[:1], names[1:] + names[:1]  # the line goes last
    fig.legend(
        handles, names, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.04)
    )
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.text(
        0.5,
        0.005,
        f"Hiperparámetros {hyperparameters} y conjunto completo",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#4A4D5C",
    )
    save(fig, "h4_cociente_entre_ciudades" + suffix)


# -- Figures of H7 (6.6) ------------------------------------------------------------------------



@body_figure
def figure_h7_bars() -> None:
    """Macro F1 of each variant of the slope, one bar per model (mean of the 4 profiles), in each set."""
    fig, axes = plt.subplots(1, 2, figsize=(BODY_WIDTH, 3.6), sharey=True)
    width = 0.2
    for ax, feature_set in zip(axes, VARIANTS_H7):
        variants = VARIANTS_H7[feature_set]
        means = h7_f1(feature_set).groupby(["variante", "model"]).f1_macro.mean()
        x = np.arange(len(variants))
        for i, model in enumerate(MODELS):
            values = [means[(variant, model)] for _, variant, _ in variants]
            positions = x + (i - (len(MODELS) - 1) / 2) * width
            ax.bar(
                positions,
                values,
                width,
                color=MODEL_COLORS[model],
                edgecolor="white",
                hatch=MODEL_HATCHES[model],
                label=MODEL_LABELS[model],
            )
            for position, value in zip(positions, values):
                _write_ratio_above_bar(ax, position, value)
        ax.set_xticks(x, [label for _, _, label in variants])
        ax.set_title(SET_LABELS[feature_set])
        ax.set_ylim(0, 1.3)
        ax.set_yticks(np.arange(0, 1.21, 0.2), [comma(t, 1) for t in np.arange(0, 1.21, 0.2)])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("F1 macro")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "h7_f1_por_variante")


@body_figure
def figure_h7_ratio() -> None:
    """Ratio of macro F1 with the MDT02 slope over that with the inventory one, of the 16 cases (4 models by 4 profiles), in each set."""
    fig, axes = plt.subplots(1, 2, figsize=(BODY_WIDTH, 3.2), sharey=True)
    for ax, feature_set in zip(axes, VARIANTS_H7):
        inventory, mdt02 = (REFERENCE_H7[feature_set], MDT02_H7[feature_set])
        mean = h7_f1(feature_set).groupby(["variante", "model", "profile"]).f1_macro.mean()
        ratio = (mean[mdt02] / mean[inventory]).unstack("profile").reindex(index=MODELS, columns=PROFILES)
        image = ax.imshow(ratio.values, cmap=CMAP_SEC, vmin=CLEARLY_INFERIOR_RATIO, vmax=1.0, aspect="auto")
        for i in range(ratio.shape[0]):
            for j in range(ratio.shape[1]):
                value = ratio.values[i, j]
                ax.text(j, i, comma(value, 3), ha="center", va="center",
                        color=text_on(image.cmap(image.norm(min(value, 1.0)))))
        ax.set_xticks(range(len(PROFILES)), [PROFILE_LABELS[p] for p in PROFILES])
        ax.set_yticks(range(len(MODELS)), [MODEL_LABELS[m] for m in MODELS])
        ax.set_title(SET_LABELS[feature_set])
        ax.tick_params(length=0)
        ax.grid(False)
    colorbar = fig.colorbar(image, ax=axes, pad=0.02)
    colorbar.set_label(f"Cociente de F1 macro del MDT02\nrespecto a la original (color saturado en 1,0;\nel límite es {LIMIT[:-2]} %)")
    save(fig, "h7_cociente_mdt02_inventario")


# -- Figure of H6 (6.3) -------------------------------------------------------------------------

H6_METHOD_TITLES = {"permutacion": "Permutación", "gini": "Gini", "shap": "SHAP"}
TOP_SHADES = np.linspace(1.0, 0.7, TOP_K)  # strong colours for the top, pale for the rest
REST_SHADES = np.linspace(0.4, 0.15, len(DIMENSIONS) - TOP_K)


def h6_positions(ranking: pd.DataFrame, method: str) -> pd.DataFrame:
    """Position (1 to 7) of each dimension (rows) in each profile (columns) with one method."""
    rows = ranking[ranking["metodo"] == method]
    table = rows.pivot(index="dimension", columns="perfil", values="posicion")
    return table.loc[DIMENSIONS, H6_PROFILES]


def _draw_positions(ax, positions: pd.DataFrame) -> None:
    shades = np.concatenate([TOP_SHADES, REST_SHADES])[positions.to_numpy() - 1]
    image = ax.imshow(shades, cmap=CMAP_SEC, vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(positions.shape):
        position = positions.iloc[i, j]
        in_top = position <= TOP_K
        ax.text(
            j,
            i,
            str(position),
            ha="center",
            va="center",
            color=text_on(image.cmap(image.norm(shades[i, j]))),
            fontweight="bold" if in_top else "normal",
        )
    ax.set_xticks(range(len(H6_PROFILES)), H6_PROFILES, rotation=35, ha="right")
    ax.tick_params(length=0)
    ax.grid(False)


def h6_ranking_figure(ranking: pd.DataFrame):
    """One panel per method, with the position of each dimension in each profile."""
    fig, axes = plt.subplots(1, len(H6_METHOD_TITLES), figsize=(BODY_WIDTH, 3.3), sharey=True)
    for ax, (method, title) in zip(axes, H6_METHOD_TITLES.items()):
        _draw_positions(ax, h6_positions(ranking, method))
        ax.set_title(title)
    axes[0].set_yticks(range(len(DIMENSIONS)), [DIMENSION_LABELS[d] for d in DIMENSIONS])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(
        0.5,
        0.005,
        f"Posición de cada dimensión (1 es la más importante). En azul oscuro, las {TOP_K} primeras de cada perfil",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#4A4D5C",
    )
    return fig


@body_figure
def figure_h6_ranking(ranking: pd.DataFrame) -> None:
    """Position of each dimension by profile and method (permutation, Gini and SHAP)."""
    save(h6_ranking_figure(ranking), "h6_ranking_por_perfil")


# -- Figure of the noise -------------------------------------------------------------------------


def noise_loss_lines(loss: pd.DataFrame, feature_set: str, strategy: str) -> pd.DataFrame:
    """Mean loss in % by level (rows) and model (columns) of one feature set and strategy."""
    rows = loss[(loss["conjunto"] == feature_set) & (loss["estrategia"] == strategy)]
    return rows.pivot(index="nivel", columns="modelo", values="perdida_media_pct")[MODELS]


def noise_loss_figure(loss: pd.DataFrame):
    """One panel per feature set (rows) and strategy (columns), with a line per model."""
    sets = NOISY_FEATURE_SETS
    fig, axes = plt.subplots(
        len(sets), len(STRATEGIES), figsize=(BODY_WIDTH, 4.4), sharex=True, sharey=True
    )
    for (i, feature_set), (j, strategy) in product(enumerate(sets), enumerate(STRATEGIES)):
        lines = noise_loss_lines(loss, feature_set, strategy)
        for model in MODELS:
            axes[i, j].plot(
                lines.index,
                lines[model],
                marker=MODEL_MARKERS[model],
                markersize=4,
                linestyle=MODEL_LINESTYLES[model],
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )
        axes[i, j].axhline(0, color="black", linewidth=0.8)
        axes[i, j].set_title(STRATEGY_LABELS[strategy] if i == 0 else "")
    for i, feature_set in enumerate(sets):
        axes[i, 0].set_ylabel(f"{SET_LABELS[feature_set]}\npérdida de F1 macro (%)")
    levels = sorted(loss["nivel"].unique())
    axes[-1, 0].set_xticks(levels, [str(level).replace(".", ",") for level in levels])
    axes[-1, 1].set_xlabel("Nivel de ruido (desviaciones típicas)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.04)
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.text(
        0.5,
        0.005,
        "Media de los cuatro perfiles",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#4A4D5C",
    )
    return fig


@body_figure
def figure_noise_loss(loss: pd.DataFrame) -> None:
    """Loss of macro F1 by noise level, by model, feature set and strategy."""
    save(noise_loss_figure(loss), "ruido_perdida_f1")


def noise_loss_ylim(loss: pd.DataFrame) -> tuple[float, float]:
    """Limits of the y axis common to the feature sets: their lowest and highest loss, plus a margin."""
    values = pd.concat(
        [noise_loss_lines(loss, fs, st) for fs in NOISY_FEATURE_SETS for st in STRATEGIES]
    )
    margin = 0.08 * (values.to_numpy().max() - values.to_numpy().min())
    return float(values.to_numpy().min() - margin), float(values.to_numpy().max() + margin)


def noise_loss_set_figure(loss: pd.DataFrame, feature_set: str, ylim: tuple[float, float]):
    """One row of panels (strategies) of one feature set, with a line per model and its own legend."""
    fig, axes = plt.subplots(1, len(STRATEGIES), figsize=(BODY_WIDTH, 2.6), sharex=True, sharey=True)
    for ax, strategy in zip(axes, STRATEGIES):
        lines = noise_loss_lines(loss, feature_set, strategy)
        for model in MODELS:
            ax.plot(
                lines.index,
                lines[model],
                marker=MODEL_MARKERS[model],
                markersize=4,
                linestyle=MODEL_LINESTYLES[model],
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(STRATEGY_LABELS[strategy])
    axes[0].set_ylim(ylim)
    axes[0].set_ylabel(f"{SET_LABELS[feature_set]}\npérdida de F1 macro (%)")
    levels = sorted(loss["nivel"].unique())
    axes[0].set_xticks(levels, [str(level).replace(".", ",") for level in levels])
    axes[1].set_xlabel("Nivel de ruido (desviaciones típicas)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


@body_figure
def figure_noise_loss_by_set(loss: pd.DataFrame) -> None:
    """The figure of the noise split in one file per feature set, with the same y axis."""
    ylim = noise_loss_ylim(loss)
    for feature_set in NOISY_FEATURE_SETS:
        save(noise_loss_set_figure(loss, feature_set, ylim), f"ruido_perdida_f1_{feature_set}")


# -- Dimensions of each set ------------------------------------------------------------------


def dimensions_table(folder=RESULTS) -> pd.DataFrame:
    """Dimensions of each set by threshold, written in reports/results/dimensiones-por-umbral.csv."""
    table, _ = sensitivity_sets()
    text = table.assign(
        dimensions=table["dimensions"].map(
            lambda dims: ", ".join(DIMENSION_LABELS[d] for d in dims)
        )
    )
    wide = text.pivot(index="threshold", columns="feature_set", values="dimensions")
    wide = wide.reindex(columns=[f for f in FEATURE_SETS if f != "completo"]).fillna("(vacío)")
    wide.columns = [SET_LABELS[c] for c in wide.columns]
    wide.index.name = "umbral"
    wide.to_csv(folder / "dimensiones-por-umbral.csv")
    return wide


def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(tuned matrix, sensitivity.csv), the two files written by make experiments / sensitivity."""
    return (
        pd.read_csv(RESULTS / "experiment-matrix-tuned.csv"),
        pd.read_csv(RESULTS / "sensitivity.csv"),
    )


def main() -> None:
    """Draw every figure of chapter 6."""
    use_style()
    tuned, sensitivity = load_results()
    summaries = summaries_by_threshold(tuned, sensitivity)
    figure_a(summaries[50])
    default_results = pd.read_csv(RESULTS / "experiment-matrix-default.csv")
    default = summarize_folds(default_results, ["strategy", "feature_set", "profile", "model"])
    figure_a(default, "default")
    figure_b(save_h3(sensitivity)["h3-estado-por-caso"])
    dimensions_table()
    figure_bars(summaries)
    figure_threshold_maps(summaries)
    figure_heatmaps(summaries)
    figure_f1_by_set(tuned)
    figure_f1_percentage(tuned, default_results)
    save_f1_loss(tuned, default_results)
    h4_ratios = save_h4(tuned, default_results)["h4-cocientes"]
    figure_h4(h4_ratios)
    figure_h4(h4_ratios, "default")
    figure_h6_ranking(pd.read_csv(RESULTS / "h6-ranking.csv"))
    figure_noise_loss(pd.read_csv(RESULTS / "ruido-perdida.csv"))
    figure_noise_loss_by_set(pd.read_csv(RESULTS / "ruido-perdida.csv"))
    save_h7()
    figure_h7_bars()
    figure_h7_ratio()


if __name__ == "__main__":
    main()

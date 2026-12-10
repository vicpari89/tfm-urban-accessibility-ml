"""Figures of the slope of the streets (notebook 0.19). Each function takes a StreetSlope."""

import matplotlib.pyplot as plt

from urban_accessibility_ml.plotting.palettes import ACC


def plot_slopes(slope, elevation, title):
    """Slope of the street for each stretch length, with its limit marked."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 10), sharex=True, sharey=True)
    for ax, (window, limit) in zip(axes.flat, slope.limits.items()):
        slope_window = slope.slope_by_window(elevation, window)
        share = slope.failing_share(elevation, {window: limit})
        result = "cumple" if share == 0 else f"no cumple ({share:.1f} % de la calle)"
        ax.plot(slope_window, marker="")
        ax.axhline(limit, color=ACC["No accesible"], linestyle="--")
        ax.set_title(f"cada {window} m: {result}")
    fig.suptitle(title)
    fig.supxlabel("distancia desde el inicio de la calle (m)")
    fig.supylabel("pendiente (%)")
    fig.tight_layout()


def plot_slopes_3m(slope, streets_to_plot):
    """Slope every 3 m of several streets, with their result, length and height difference."""
    cotas = [slope.elevation(street.geometry) for street in streets_to_plot.itertuples()]
    max_slope = max(slope.slope_by_window(cota, 3).max() for cota in cotas)

    _, axes = plt.subplots(1, len(cotas), figsize=(5 * len(cotas), 3.5), sharex=True, sharey=True, squeeze=False)
    for ax, street, cota in zip(axes[0], streets_to_plot.itertuples(), cotas):
        meets_rule = slope.check(cota)["cumple"].all()
        result = "cumple" if meets_rule else f"no cumple ({slope.failing_share(cota):.1f} % de la calle)"
        ax.plot(slope.slope_by_window(cota, 3), marker="")
        ax.axhline(slope.limits[3], color=ACC["No accesible"], linestyle="--")
        ax.set_ylim(0, max_slope)
        ax.set_title(
            f"{street.NOMBRE}\n{result}\n"
            f"{street.geometry.length:.0f} m de largo, {cota.max() - cota.min():.1f} m de desnivel"
        )
        ax.set_xlabel("distancia desde el inicio de la calle (m)")
    axes[0][0].set_ylabel("pendiente cada 3 m (%)")


def plot_profiles(slope, streets_to_plot):
    """Elevation of several streets along their route, with the failing parts marked."""
    cotas = [slope.elevation(street.geometry) for street in streets_to_plot.itertuples()]
    span = max(cota.max() - cota.min() for cota in cotas)  # same size of the elevation axis in all

    _, axes = plt.subplots(1, len(cotas), figsize=(5 * len(cotas), 3.5), sharex=True, squeeze=False)
    for ax, street, cota in zip(axes[0], streets_to_plot.itertuples(), cotas):
        ax.plot(cota, marker="")
        ax.plot(cota.where(slope.failing_mask(cota)), color=ACC["No accesible"], marker="", linewidth=2)
        ax.set_ylim(cota.min(), cota.min() + span)
        ax.set_title(
            f"{street.NOMBRE}\n"
            f"{street.geometry.length:.0f} m de largo, {cota.max() - cota.min():.1f} m de desnivel"
        )
        ax.set_xlabel("distancia desde el inicio de la calle (m)")
    axes[0][0].set_ylabel("cota (m)")

"""Real slope of the streets from the MDT02, checked against the limits of the Orden TMA/851/2021."""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely

STEP = 1  # metres between points, so a window of N points is N metres
LIMITS = {  # length of the stretch (m): maximum slope (%)
    3: 10,
    4: 8,
    5: 8,
    6: 8,
    7: 8,
    8: 8,
    9: 8,
    10: 6,
}


class StreetSlope:
    """Elevation and slope of streets from MDT02 sheets, and whether they meet the slope rule."""

    def __init__(self, sheet_paths, limits=LIMITS):
        self.limits = limits
        self.sheets = [rasterio.open(Path(path)) for path in sheet_paths]

    def close(self):
        """Close the MDT02 sheets."""
        for sheet in self.sheets:
            sheet.close()

    def elevation(self, geometry):
        """Elevation of the street at one point every metre."""
        distance = np.arange(0, geometry.length, STEP)
        coordinates = shapely.get_coordinates(shapely.line_interpolate_point(geometry, distance))
        elevation = pd.Series(np.nan, index=range(len(coordinates)))
        for sheet in self.sheets:
            values = np.ma.concatenate(list(sheet.sample(coordinates, masked=True)))
            elevation = elevation.fillna(pd.Series(values.filled(np.nan)))
        return elevation

    @staticmethod
    def slope_by_window(elevation, window):
        """Slope (%) between each point and the one `window` metres away (one point per metre)."""
        return elevation.diff(window).abs().dropna() / window * 100

    def check(self, elevation):
        """Maximum slope of the street by stretch length, against its limit."""
        rows = [
            {"trozo_m": window, "maxima_%": self.slope_by_window(elevation, window).max(), "limite_%": limit}
            for window, limit in self.limits.items()
        ]
        table = pd.DataFrame(rows)
        table["cumple"] = table["maxima_%"] <= table["limite_%"]
        return table.round(1)

    def failing_mask(self, elevation, limits=None):
        """Metres of the street (True) inside any stretch that passes its limit."""
        limits = self.limits if limits is None else limits
        bad = np.zeros(len(elevation), dtype=bool)
        for window, limit in limits.items():
            slope_window = self.slope_by_window(elevation, window)
            for end in slope_window.index[slope_window > limit]:
                bad[end - window : end + 1] = True
        return bad

    def failing_share(self, elevation, limits=None):
        """Percentage of the street (in metres) inside any stretch that passes its limit."""
        return self.failing_mask(elevation, limits).mean() * 100

    @staticmethod
    def failing_stretches(geometry, mask):
        """Parts of the street, as lines, that fail."""
        edges = np.diff(np.r_[0, mask.astype(int), 0])
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        stretches = []
        for start, end in zip(starts, ends):
            distance = np.minimum(np.arange(start, end + 1), geometry.length)
            points = shapely.line_interpolate_point(geometry, distance)
            stretches.append(shapely.LineString(shapely.get_coordinates(points)))
        return stretches

    @staticmethod
    def total_slope(elevation, length):
        """Slope (%) of the whole street, as its highest minus lowest elevation over its length (m)."""
        return (elevation.max() - elevation.min()) / length * 100

    @staticmethod
    def reason(table):
        """Why a street fails, as the number of stretch lengths that fail and the worst one."""
        failing = table[~table["cumple"]]
        if failing.empty:
            return ""
        worst = failing.loc[(failing["maxima_%"] - failing["limite_%"]).idxmax()]
        return (
            f"{len(failing)} de {len(table)} longitudes; la peor, {worst['maxima_%']} % "
            f"en trozos de {int(worst['trozo_m'])} m (límite {int(worst['limite_%'])} %)"
        )

    def run(self, streets):
        """Apply the rule to every street. Returns the results table and the failing stretches."""
        rows = []
        stretches = []
        for street in streets.itertuples():
            elevation = self.elevation(street.geometry)
            table = self.check(elevation)
            mask = self.failing_mask(elevation)
            stretches.extend(self.failing_stretches(street.geometry, mask))
            rows.append(
                {
                    "REFER": street.REFER,
                    "NOMBRE": street.NOMBRE,
                    "longitud_m": round(street.geometry.length),
                    "cumple": table["cumple"].all(),
                    "pct_incumple": round(mask.mean() * 100, 1),
                    "motivo": self.reason(table),
                }
            )
        return pd.DataFrame(rows), stretches

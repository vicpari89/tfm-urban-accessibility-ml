"""Sidewalk width from the cadastre, measured as the distance from the sidewalk lines to the block outline."""

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point

STEP = 1  # metres between points on a sidewalk line
SEARCH_DISTANCE = 30  # metres around a street in which a sidewalk point is assigned to it


def sidewalk_points(sidewalks, step=STEP):
    """One point every `step` metres along each sidewalk line."""
    lines = sidewalks.explode(index_parts=False)
    lines = lines[lines.geom_type == "LineString"]
    points = [line.interpolate(d) for line in lines.geometry for d in np.arange(0, line.length, step)]
    return gpd.GeoDataFrame(geometry=points, crs=sidewalks.crs)


def _nearest(points, other, **kwargs):
    """Join each point with the nearest geometry of `other`, keeping one row per point."""
    joined = gpd.sjoin_nearest(points, other, **kwargs).drop(columns="index_right")
    return joined[~joined.index.duplicated()]


def point_widths(points, streets, blocks, street_id="referencia", search_distance=SEARCH_DISTANCE):
    """Assign each point to its nearest street and measure its distance to the nearest block outline (`width`)."""
    points = _nearest(points, streets[[street_id, "geometry"]], max_distance=search_distance)
    outline = gpd.GeoDataFrame(geometry=blocks.boundary, crs=blocks.crs)
    return _nearest(points, outline, distance_col="width")


def compliance(points, reserve, minimum, margin, street_id="referencia"):
    """Per street, `share` (0 to 1) of points whose width minus `reserve` reaches `minimum`, and `meets` if it allows the `margin`."""
    reaches = (points["width"] - reserve >= minimum).groupby(points[street_id])
    share = reaches.mean()
    return pd.DataFrame({"share": share, "meets": share >= 1 - margin})


def _direction(part, distance):
    """Unit vector of the street at `distance` metres along `part`, or None if the street does not move."""
    before, after = part.interpolate(max(distance - 1, 0)), part.interpolate(min(distance + 1, part.length))
    dx, dy = after.x - before.x, after.y - before.y
    norm = math.hypot(dx, dy)
    return (dx / norm, dy / norm) if norm else None


def _distance_to_outline(point, direction, outline, reach):
    """Distance from `point` to the first line of `outline` along `direction`, or NaN if there is none within `reach`."""
    end = Point(point.x + direction[0] * reach, point.y + direction[1] * reach)
    cut = LineString([point, end]).intersection(outline)
    return np.nan if cut.is_empty else point.distance(cut)


def _union_near(lines, street, reach):
    """Union of the `lines` that are within `reach` metres of the street."""
    return lines.iloc[lines.sindex.query(street.buffer(reach))].union_all()


def _axis_distances(street, outlines, step, reach):
    """At a point every `step` metres of the street, the distance along the perpendicular to each outline, on both sides."""
    rows = []
    for part in shapely.get_parts(street):
        for distance in np.arange(0, part.length, step):
            direction = _direction(part, distance)
            if direction is None:
                continue
            point, (dx, dy) = part.interpolate(distance), direction
            row = {"geometry": point}
            for side, normal in (("left", (-dy, dx)), ("right", (dy, -dx))):
                for name, outline in outlines.items():
                    row[f"{side}_{name}"] = _distance_to_outline(point, normal, outline, reach)
            rows.append(row)
    return rows


def width_between_blocks(street, blocks, step=STEP, reach=SEARCH_DISTANCE):
    """Distance from the street axis to the block on each side, a point every `step` metres. `width` is their sum."""
    outlines = {"block": _union_near(blocks.boundary, street, reach)}
    table = gpd.GeoDataFrame(_axis_distances(street, outlines, step, reach), geometry="geometry", crs=blocks.crs)
    table = table.rename(columns={"left_block": "left", "right_block": "right"})
    table["width"] = table["left"] + table["right"]
    return table


def _widths_at_point(left, right):
    """Widths at one axis point, as (width, kind). Each side is a (sidewalk, block) pair of distances."""
    sidewalks = [block - sidewalk for sidewalk, block in (left, right) if sidewalk < block]
    if len(sidewalks) == 2:
        return [(width, "sidewalk") for width in sidewalks]
    between = left[1] + right[1]
    return [] if np.isnan(between) else [(between, "between blocks")]


def street_widths(street, sidewalks, block_outlines, step=STEP, reach=SEARCH_DISTANCE):
    """Widths along a street. With a sidewalk line on both sides the width of each sidewalk, otherwise block to block."""
    outlines = {"sidewalk": _union_near(sidewalks, street, reach), "block": _union_near(block_outlines, street, reach)}
    rows = []
    for row in _axis_distances(street, outlines, step, reach):
        left, right = (row["left_sidewalk"], row["left_block"]), (row["right_sidewalk"], row["right_block"])
        rows += [{"geometry": row["geometry"], "width": width, "kind": kind} for width, kind in _widths_at_point(left, right)]
    return gpd.GeoDataFrame(rows, columns=["geometry", "width", "kind"], geometry="geometry", crs=sidewalks.crs)


def network_widths(streets, sidewalks, blocks, street_id="referencia", step=STEP, reach=SEARCH_DISTANCE):
    """`street_widths` of every street, with its `street_id`. Streets without geometry give no widths."""
    outlines = blocks.boundary
    tables = []
    for ref, geometry in zip(streets[street_id], streets.geometry):
        widths = street_widths(geometry, sidewalks.geometry, outlines, step, reach) if geometry is not None else []
        if len(widths):
            tables.append(widths.assign(**{street_id: ref}))
    return pd.concat(tables, ignore_index=True)

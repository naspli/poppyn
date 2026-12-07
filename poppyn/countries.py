"""Select WorldPop country files with Natural Earth map units."""

import json

import numpy as np

from .lakes import polygon_crossings
from .projection import authalic_q


CODE_FIELDS = ("ISO_A3_EH", "ISO_A3", "GU_A3", "ADM0_A3")


def longitude_ranges(west, east):
    """Split a longitude interval into one or two ranges inside WGS 84."""
    span = min(360, east - west)
    if span == 360:
        return [(-180, 180)]
    west = (west + 180) % 360 - 180
    east = west + span
    ranges = [(west, min(east, 180))]
    if east > 180:
        ranges.append((-180, east - 360))
    return ranges


def polygon_intersects(rings, bounds):
    """Test for a vertex, an edge crossing, or a rectangle enclosed by the polygon."""
    west, south, east, north = bounds
    x, y = rings[0].T
    if x.max() <= west or x.min() >= east or y.max() <= south or y.min() >= north:
        return False
    if ((west <= x) & (x <= east) & (south <= y) & (y <= north)).any():
        return True
    starts = np.concatenate([ring[:-1] for ring in rings])
    ends = np.concatenate([ring[1:] for ring in rings])
    if len(rings) > 1:
        x, y = starts.T
        if ((west <= x) & (x <= east) & (south <= y) & (y <= north)).any():
            return True
    for _, crossings in polygon_crossings(np.array([south, north]), starts, ends):
        if ((west <= crossings) & (crossings <= east)).any():
            return True
    for _, crossings in polygon_crossings(np.array([west, east]), starts[:, ::-1], ends[:, ::-1]):
        if ((south <= crossings) & (crossings <= north)).any():
            return True
    # With no edges crossing the rectangle, its centre tells us if it lies in the country or in a hole.
    for _, crossings in polygon_crossings(np.array([(south + north) / 2]), starts, ends):
        return np.count_nonzero(crossings < (west + east) / 2) % 2 == 1
    return False


def countries_in_region(path, bounds, available_codes, *, azimuthal=None):
    west, south, east, north = bounds
    envelopes = [(left, south, right, north) for left, right in longitude_ranges(west, east)]
    with path.open(encoding="utf-8") as stream:
        features = json.load(stream)["features"]
    selected = set()
    for feature in features:
        props = feature["properties"]
        codes = ("XKX" if props.get(field) == "KOS" else props.get(field) for field in CODE_FIELDS)
        code = next((code for code in codes if code in available_codes), None)
        if code is None or code in selected:
            continue
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for polygon in polygons:
            rings = [np.asarray(ring, dtype=np.float64)[:, :2] for ring in polygon]
            if not any(polygon_intersects(rings, envelope) for envelope in envelopes):
                continue
            if azimuthal is not None:
                projected = [np.column_stack(azimuthal.project(ring[:, 0], authalic_q(ring[:, 1]))) for ring in rings]
                if not polygon_intersects(projected, azimuthal.bounds):
                    continue
            selected.add(code)
            break
    return selected

"""Read WorldPop counts into aligned, population-preserving display grids."""

from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path

import numpy as np
from tifffile import TiffFile

from . import lakes
from .lakes import WaterMask
from .projection import (
    EQUAL_AREA, EQUAL_EARTH, GEOGRAPHIC, EqualEarth, authalic_q, equal_area_bounds, equal_area_northing,
    equal_earth_bands,
)
from .statics import WORLD_SLICES


WORLDPOP_100M_SPACING = 1 / 1200
WORLDPOP_100M_BOUNDS = (-180, -90, 180, 90)
LAMBERT_SAMPLE_SPACING_FRACTION = 1 / 16


@dataclass(frozen=True)
class WorldPopMosaic:
    """Country rasters on a shared WGS 84 grid, with tiles read on demand."""

    paths: tuple[Path, ...]
    imagewidth = 432_000
    imagelength = 216_000
    shape = (imagelength, imagewidth)


@contextmanager
def open_population_grid(source):
    if isinstance(source, WorldPopMosaic):
        yield source
    else:
        with TiffFile(source) as tiff:
            yield tiff.pages[0]


@dataclass(frozen=True)
class Level:
    width: int
    height: int
    people_per_mark: int

    def metadata(self):
        return {
            "width": self.width,
            "height": self.height,
            "peoplePerMark": self.people_per_mark,
        }


def source_window(source_shape, bounds, slice_name, slice_window, *, slice_bounds=None):
    height, width = source_shape
    if slice_window is None:
        if slice_name == "world" and slice_bounds is None:
            return 0, height, 0, width
        west, south, east, north = slice_bounds or WORLD_SLICES[slice_name]
        raster_west, raster_south, raster_east, raster_north = bounds
        cols_per_degree = width / (raster_east - raster_west)
        rows_per_degree = height / (raster_north - raster_south)
        # Round subpixel noise from the stored coordinates before snapping outwards.
        left = max(0, math.floor(round((west - raster_west) * cols_per_degree, 3)))
        right = min(width, math.ceil(round((east - raster_west) * cols_per_degree, 3)))
        top = max(0, math.floor(round((raster_north - north) * rows_per_degree, 3)))
        bottom = min(height, math.ceil(round((raster_north - south) * rows_per_degree, 3)))
        if not (top < bottom and left < right):
            raise ValueError(f"named slice {slice_name!r} does not overlap the source raster")
        return top, bottom, left, right
    top, bottom, left, right = slice_window
    if not (0 <= top < bottom <= height and 0 <= left < right <= width):
        raise ValueError("slice indices must define a non-empty window within the source raster")
    return top, bottom, left, right


def levels_for_source(source, max_width, pop_target, *, tile_width=None, slice_name, slice_window,
                      slice_bounds=None, projection=GEOGRAPHIC, azimuthal=None):
    if max_width < 1 or (tile_width is not None and tile_width < 1):
        raise ValueError("--width and --tile-width must be positive")
    if pop_target < 1:
        raise ValueError("--pop-target must be positive")
    with open_population_grid(source) as page:
        bounds = raster_bounds(page)
        if azimuthal is not None:
            _, columns = lambert_source_window(page, bounds, azimuthal)
            source_width = sum(right - left for left, right, _ in columns)
            west, south, east, north = azimuthal.bounds
            ratio = (north - south) / (east - west)
        else:
            window = source_window(page.shape, bounds, slice_name, slice_window, slice_bounds=slice_bounds)
            top, bottom, left, right = window
            source_width = right - left
            ratio = Fraction(bottom - top, source_width)
            if projection != GEOGRAPHIC:
                bounds = window_bounds(page, bounds, window)
                projected = (EqualEarth(bounds, world=slice_name == "world").bounds if projection == EQUAL_EARTH
                             else equal_area_bounds(bounds))
                west, south, east, north = projected
                ratio = (north - south) / (east - west)
    if max_width > source_width:
        raise ValueError(f"--width cannot exceed the selected source width of {source_width:,} pixels")

    widths = []
    width = tile_width or max_width
    while width < max_width:
        widths.append(width)
        width *= 2
    widths.append(max_width)
    sizes = [(width, max(1, round(width * ratio))) for width in widths]
    largest_width, largest_height = sizes[-1]
    population_scale = pop_target * largest_width * largest_height
    return [Level(width, height, round(Fraction(population_scale, width * height))) for width, height in sizes]


@dataclass
class Population:
    bounds: tuple[float, float, float, float]
    population: float
    lake_removed: float
    grids: list[tuple[np.ndarray, np.ndarray]]
    window: tuple[int, int, int, int]
    river_removed: float = 0


class AxisBins:
    """Precompute the positive overlaps between two grids along one axis."""

    def __init__(self, source_size, target_size, source_edges=None, *, target_bounds=None):
        if source_edges is None:
            # Use integer units so aligned boundaries are identical.
            source_edges = np.arange(source_size + 1) * target_size
            target_edges = np.arange(target_size + 1) * source_size
        else:
            bounds = target_bounds or (source_edges[0], source_edges[-1])
            target_edges = np.linspace(*bounds, target_size + 1)

        # Each interval between successive edges lies in one source and one output cell.
        edges = np.union1d(source_edges, target_edges)
        if target_bounds is not None:
            edges = edges[(edges >= source_edges[0]) & (edges <= source_edges[-1])]
        self.source = np.searchsorted(source_edges, edges[:-1], side="right") - 1
        self.target = np.searchsorted(target_edges, edges[:-1], side="right") - 1
        self.weights = np.diff(edges) / np.diff(source_edges)[self.source]
        self.offsets = np.searchsorted(self.source, np.arange(source_size + 1))

    def sum(self, counts, land, start):
        chunk = slice(self.offsets[start], self.offsets[start + counts.shape[0]])
        source = self.source[chunk] - start
        target = self.target[chunk]
        starts = np.r_[0, np.flatnonzero(target[1:] != target[:-1]) + 1]
        totals = np.add.reduceat(counts[source] * self.weights[chunk, None], starts, axis=0)
        covered = np.logical_or.reduceat(land[source], starts, axis=0)
        return totals, covered, slice(target[0], target[-1] + 1)


class Bins:
    def __init__(self, source_shape, target_shape, *, row_edges=None):
        height, width = source_shape
        target_height, target_width = target_shape
        if not (target_height > 0 and 0 < target_width <= width and (row_edges is not None or target_height <= height)):
            raise ValueError("display grid must fit inside the source grid")
        self.rows = AxisBins(height, target_height, row_edges)
        self.columns = AxisBins(width, target_width)
        self.counts = np.zeros(target_shape, dtype=np.float64)
        self.land = np.zeros(target_shape, dtype=bool)

    def add(self, values, valid, top, left):
        counts = np.zeros(values.shape, dtype=np.float64)
        np.copyto(counts, values, where=valid)

        # Separable weights give each output cell its share of the overlap area.
        counts, land, rows = self.rows.sum(counts, valid, top)
        counts, land, columns = self.columns.sum(counts.T, land.T, left)
        self.counts[rows, columns] += counts.T
        self.land[rows, columns] |= land.T


class EqualEarthChunk:
    """Represent a TIFF chunk as horizontal bands with row-specific longitudinal scale."""

    def __init__(self, values, valid, first_band, scale, weight, west, step):
        height, self.width = values.shape
        self.first_band = first_band
        self.band_rows = np.repeat(np.arange(height), 2)[:, None]
        self.scale = scale[:, None]
        self.weight = weight[:, None]
        self.west, self.step = west, step
        self.land_prefix = np.pad(np.cumsum(valid, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        self.set_population(values, valid)

    def set_population(self, values, valid):
        self.counts = np.where(valid, values, 0)
        self.prefix = np.pad(np.cumsum(self.counts, axis=1, dtype=np.float64), ((0, 0), (1, 0)))

    def positions(self, eastings):
        degrees = np.clip(eastings / self.scale, -180, 180)
        return np.clip((degrees - self.west) / self.step, 0, self.width)

    def cumulative(self, positions):
        columns = np.minimum(positions.astype(np.intp), self.width - 1)
        counts = self.prefix[self.band_rows, columns] + (positions - columns) * self.counts[self.band_rows, columns]
        return counts * self.weight

    def total(self, west, east):
        positions = self.positions([west, east])
        return float(np.diff(self.cumulative(positions), axis=1).sum())

    def horizontal(self, edges):
        left, right = np.clip([self.west, self.west + self.width * self.step], -180, 180)
        left = np.min(left * self.scale)
        right = np.max(right * self.scale)
        first = max(0, np.searchsorted(edges, left, side="right") - 1)
        last = min(len(edges) - 1, np.searchsorted(edges, right))
        if first >= last:
            return None
        positions = self.positions(edges[first:last + 1])
        counts = np.diff(self.cumulative(positions), axis=1)
        begin, end = positions[:, :-1], positions[:, 1:]
        valid_before = self.land_prefix[self.band_rows, begin.astype(np.intp)]
        valid_after = self.land_prefix[self.band_rows, np.ceil(end).astype(np.intp)]
        land = (end > begin) & (valid_after > valid_before)
        return counts, land, slice(first, last)


class EqualEarthBins:
    def __init__(self, row_edges, level, bounds):
        west, south, east, north = bounds
        # The output spans the source latitudes. Include any round-off at their ends.
        vertical = (min(-north, row_edges[0]), max(-south, row_edges[-1]))
        self.rows = AxisBins(len(row_edges) - 1, level.height, row_edges, target_bounds=vertical)
        self.columns = np.linspace(west, east, level.width + 1)
        self.counts = np.zeros((level.height, level.width), dtype=np.float64)
        self.land = np.zeros(self.counts.shape, dtype=bool)

    def add(self, chunk):
        horizontal = chunk.horizontal(self.columns)
        if horizontal is None:
            return
        counts, land, columns = horizontal
        counts, land, rows = self.rows.sum(counts, land, chunk.first_band)
        self.counts[rows, columns] += counts
        self.land[rows, columns] |= land


def longitude_windows(left_edge, step, width, earth):
    """Read any part of the source (including across the antimeridian) that can enter the crop."""
    radius = earth.max_longitude_delta
    for shift in (-360, 0, 360):
        offset = left_edge - earth.meridian + shift
        left = max(0, math.floor((-radius - offset) / step))
        right = min(width, math.ceil((radius - offset) / step))
        if left < right:
            yield left, right, shift


def raster_bounds(page):
    if isinstance(page, WorldPopMosaic):
        return WORLDPOP_100M_BOUNDS
    tags = page.geotiff_tags or {}
    if tags.get("GeographicTypeGeoKey") != 4326 or tags.get("GTRasterTypeGeoKey") != 1:
        raise ValueError("expected a WGS 84 GeoTIFF with pixel-area coordinates")
    scale = tags.get("ModelPixelScale", [])
    tiepoint = tags.get("ModelTiepoint", [])
    if len(scale) != 3 or len(tiepoint) != 6 or page.tags.get("ModelTransformationTag"):
        raise ValueError("expected a north-up raster with one origin and a pixel scale")
    scale_x, scale_y, _ = scale
    row_x, row_y, _, longitude, latitude, _ = tiepoint
    if min(scale_x, scale_y) <= 0 or not all(math.isfinite(value) for value in (*scale, *tiepoint)):
        raise ValueError("invalid GeoTIFF scale or origin")
    west = longitude - row_x * scale_x
    north = latitude + row_y * scale_y
    east = west + page.imagewidth * scale_x
    south = north - page.imagelength * scale_y
    if south < -90 or north > 90 or east - west > 360.000001:
        raise ValueError("source raster bounds are outside a geographic grid")
    return west, south, east, north


def window_bounds(page, bounds, window):
    top, bottom, left, right = window
    west, south, east, north = bounds
    scale_x = (east - west) / page.imagewidth
    scale_y = (north - south) / page.imagelength
    return (west + left * scale_x, north - bottom * scale_y,
            west + right * scale_x, north - top * scale_y)


def remove_water(valid, mask, top, left):
    water = mask.interior(top, left, valid.shape)
    if water is not None:
        water &= valid
        if water.any():
            valid &= ~water
            return water
    return None


def tiff_chunks(page, segments, first_row, last_row, column_windows):
    # Decode at raster precision because tifffile can reject WorldPop's float32 minimum.
    no_data = page.dtype.type(page.tags["GDAL_NODATA"].value.replace(",", "."))
    for segment, (_, _, top, left, _), _ in segments:
        if segment is None:
            continue
        start_y, end_y = max(top, first_row), min(top + segment.shape[1], last_row, page.imagelength)
        if start_y >= end_y:
            continue
        for first_column, last_column, shift in column_windows:
            start_x, end_x = max(left, first_column), min(left + segment.shape[2], last_column, page.imagewidth)
            if start_x >= end_x:
                continue
            values = segment[0, start_y - top:end_y - top, start_x - left:end_x - left, 0]
            valid = np.isfinite(values) & (values != no_data)
            if np.any(valid & (values < 0)):
                raise ValueError(f"negative population outside NoData at tile ({top}, {left})")
            if valid.any():
                yield values, valid, start_y, start_x, shift


def window_segments(page, first_row, last_row, columns):
    if not page.is_tiled:
        yield from page.segments(maxworkers=4)
        return
    tile_height, tile_width = page.tilelength, page.tilewidth
    tiles_across = math.ceil(page.imagewidth / tile_width)
    tile_columns = sorted({column for start, stop, _ in columns
                           for column in range(start // tile_width, (stop - 1) // tile_width + 1)})
    stream = page.parent.filehandle
    for row in range(first_row // tile_height, (last_row - 1) // tile_height + 1):
        for column in tile_columns:
            index = row * tiles_across + column
            offset = page.dataoffsets[index]
            length = page.databytecounts[index]
            if offset and length:
                stream.seek(offset)
                yield page.decode(stream.read(length), index)


def mosaic_chunks(mosaic, first_row, last_row, column_windows):
    for path in mosaic.paths:
        with TiffFile(path) as tiff:
            page = tiff.pages[0]
            validate_population_page(page)
            west, _, _, north = raster_bounds(page)
            spacing = page.geotiff_tags["ModelPixelScale"][:2]
            if not all(math.isclose(step, WORLDPOP_100M_SPACING, rel_tol=1e-6) for step in spacing):
                raise ValueError(f"expected a 3-arc-second WorldPop grid at {path}")
            row_offset = (90 - north) / WORLDPOP_100M_SPACING
            column_offset = (west + 180) / WORLDPOP_100M_SPACING
            top, left = round(row_offset), round(column_offset)
            # WorldPop stores approximate GeoTIFF origins, a small fraction of one cell off grid.
            if max(abs(top - row_offset), abs(left - column_offset)) > 0.01:
                raise ValueError(f"WorldPop raster is off the shared 3-arc-second grid at {path}")

            row_start = max(0, first_row - top)
            row_stop = min(page.imagelength, last_row - top)
            columns = [(max(0, start - left), min(page.imagewidth, stop - left), shift)
                       for start, stop, shift in column_windows if start < left + page.imagewidth and stop > left]
            if row_start >= row_stop or not columns:
                continue
            segments = window_segments(page, row_start, row_stop, columns)
            for values, valid, row, column, shift in tiff_chunks(page, segments, row_start, row_stop, columns):
                yield values, valid, row + top, column + left, shift


def population_chunks(page, first_row, last_row, column_windows, lake_mask, river_mask):
    if isinstance(page, WorldPopMosaic):
        chunks = mosaic_chunks(page, first_row, last_row, column_windows)
    else:
        chunks = tiff_chunks(page, page.segments(maxworkers=4), first_row, last_row, column_windows)
    for values, valid, row, column, shift in chunks:
        in_lake = remove_water(valid, lake_mask, row, column)
        in_river = None if river_mask is None else remove_water(valid, river_mask, row, column)
        yield values, valid, in_lake, in_river, row, column, shift


def lambert_source_window(page, bounds, azimuthal):
    west, _, east, _ = bounds
    _, south, _, north = azimuthal.geographic_bounds
    columns = list(longitude_windows(west, (east - west) / page.imagewidth, page.imagewidth, azimuthal))
    if not columns:
        raise ValueError("the crop does not overlap the source raster")
    top, bottom, _, _ = source_window(page.shape, bounds, "projected crop", None,
                                      slice_bounds=(west, south, east, north))
    return (top, bottom, min(left for left, _, _ in columns), max(right for _, right, _ in columns)), columns


def add_projected_counts(total, coverage, relative_x, relative_y, weights):
    height, width = total.shape
    output_y = np.minimum((relative_y * height).astype(np.intp), height - 1)
    output_x = np.minimum((relative_x * width).astype(np.intp), width - 1)
    # Accumulate only in the small part of the map touched by this source tile.
    first_row, last_row = int(output_y.min()), int(output_y.max()) + 1
    first_col, last_col = int(output_x.min()), int(output_x.max()) + 1
    tile = total[first_row:last_row, first_col:last_col]
    index = (output_y - first_row) * tile.shape[1] + output_x - first_col
    tile += np.bincount(index, weights=weights, minlength=tile.size).reshape(tile.shape)
    coverage[output_y, output_x] = True


def lambert_sample_count(azimuthal, latitude_edges_q, longitude_step, levels):
    """Choose one sample grid for all source tiles and output levels in this crop."""
    left, bottom, right, top = azimuthal.bounds
    finest_cell_size = min((right - left) / max(level.width for level in levels),
                           (top - bottom) / max(level.height for level in levels))
    sample_spacing = finest_cell_size * LAMBERT_SAMPLE_SPACING_FRACTION
    source_cell_size = azimuthal.source_cell_spacing(latitude_edges_q, longitude_step)
    # Keep the grid even so a boundary through a source cell's centre splits it symmetrically.
    return max(4, 2 * math.ceil(source_cell_size / (2 * sample_spacing)))


def read_lambert_population(page, bounds, levels, azimuthal, lake_mask, river_mask):
    window, columns = lambert_source_window(page, bounds, azimuthal)
    west, south, east, north = bounds
    dx = (east - west) / page.imagewidth
    dy = (north - south) / page.imagelength
    first_row, last_row = window[:2]
    latitude_edges_q = authalic_q(north - np.arange(first_row, last_row + 1) * dy)
    longitude_step = math.radians(dx)
    left, bottom, right, top = azimuthal.bounds
    extent_x, extent_y = right - left, top - bottom
    counts = [np.zeros((level.height, level.width), dtype=np.float64) for level in levels]
    land = [np.zeros(grid.shape, dtype=bool) for grid in counts]
    retained_total = lake_removed = river_removed = 0.0
    samples = lambert_sample_count(azimuthal, latitude_edges_q, longitude_step, levels)
    print(f"Sampling source cells near pixel or crop edges on a {samples} × {samples} grid.", flush=True)
    centres = (np.arange(samples) + 0.5) / samples

    for values, valid, in_lake, in_river, row, col, shift in population_chunks(
            page, *window[:2], columns, lake_mask, river_mask):
        accounted = valid
        for removed in (in_lake, in_river):
            if removed is not None:
                accounted = accounted | removed
        ys, xs = np.nonzero(accounted)
        is_land = valid[ys, xs]
        weight = values[ys, xs].astype(np.float64)
        latitude_indices = row + ys - first_row
        upper_q = latitude_edges_q[latitude_indices]
        lower_q = latitude_edges_q[latitude_indices + 1]
        longitude = west + shift + (col + xs + 0.5) * dx
        x, y = azimuthal.project(longitude, (upper_q + lower_q) / 2)
        radius = azimuthal.cell_radius(x, y, upper_q, lower_q, longitude_step)
        relative_x, relative_y = (x - left) / extent_x, (top - y) / extent_y
        whole = is_land & (x >= left) & (x < right) & (y > bottom) & (y <= top)
        for level in levels:
            column = relative_x * level.width
            row_index = relative_y * level.height
            whole &= np.abs(column - np.rint(column)) > radius * level.width / extent_x
            whole &= np.abs(row_index - np.rint(row_index)) > radius * level.height / extent_y
        if whole.any():
            whole_weights = weight[whole]
            retained_total += whole_weights.sum()
            for total, coverage in zip(counts, land):
                add_projected_counts(total, coverage, relative_x[whole], relative_y[whole], whole_weights)

        outside = (x + radius < left) | (x - radius > right) | (y + radius < bottom) | (y - radius > top)
        sample = ~(whole | outside)
        if not sample.any():
            continue
        ys, xs = ys[sample], xs[sample]
        is_land = is_land[sample]
        lake_cells = None if in_lake is None else in_lake[ys, xs, None]
        river_cells = None if in_river is None else in_river[ys, xs, None]
        weight = weight[sample] / samples**2
        longitude = west + shift + (col + xs[:, None] + centres) * dx
        upper_q, lower_q = upper_q[sample], lower_q[sample]
        # Regular samples in longitude and authalic q represent equal ground areas within each source cell.
        for offset in centres:
            x, y = azimuthal.project(longitude, (upper_q + offset * (lower_q - upper_q))[:, None])
            inside = (x >= left) & (x < right) & (y > bottom) & (y <= top)
            retained = inside & is_land[:, None]
            retained_total += weight @ retained.sum(axis=1)
            if lake_cells is not None:
                lake_removed += weight @ (inside & lake_cells).sum(axis=1)
            if river_cells is not None:
                river_removed += weight @ (inside & river_cells).sum(axis=1)
            sample_rows, sample_columns = np.nonzero(retained)
            if not sample_rows.size:
                continue
            relative_x = (x[sample_rows, sample_columns] - left) / extent_x
            relative_y = (top - y[sample_rows, sample_columns]) / extent_y
            sample_weights = weight[sample_rows]
            for total, coverage in zip(counts, land):
                add_projected_counts(total, coverage, relative_x, relative_y, sample_weights)

    grids = list(zip(counts, land))
    check_population_totals(grids, retained_total)
    return Population(window_bounds(page, bounds, window), retained_total + lake_removed + river_removed,
                      lake_removed, grids, window, river_removed)


def check_population_totals(grids, retained_total):
    for counts, _ in grids:
        if not math.isclose(counts.sum(), retained_total, rel_tol=1e-12, abs_tol=1e-6):
            raise ValueError(f"the {counts.shape[1]:,}-pixel map lost population during aggregation")


def validate_population_page(page):
    if page.axes != "YX" or "GDAL_NODATA" not in page.tags:
        raise ValueError("expected a single-channel population raster with a NoData tag")


def read_population(source: Path | WorldPopMosaic, levels: list[Level], *,
                    slice_name="world", slice_window=None, slice_bounds=None, projection=GEOGRAPHIC, azimuthal=None,
                    river_polygons=None):
    """Stream decoded TIFF tiles once and reduce each requested level directly."""
    with open_population_grid(source) as page:
        if not isinstance(page, WorldPopMosaic):
            validate_population_page(page)
        bounds = raster_bounds(page)
        raster_west, _, raster_east, _ = bounds
        lake_mask = WaterMask(bounds, page.shape, lakes.read_polygons(lakes.LAKES_PATH),
                              shoreline_band=lakes.SHORELINE_BAND)
        river_mask = None
        if river_polygons is not None:
            # WorldPop's 100 m WGS 84 grid has three-arc-second cells.
            if not isinstance(page, WorldPopMosaic):
                spacings = page.geotiff_tags["ModelPixelScale"][:2]
                if not all(math.isclose(step, WORLDPOP_100M_SPACING, rel_tol=0.01) for step in spacings):
                    raise ValueError("--rivers requires a 100 m WorldPop source (3-arc-second cells)")
            river_mask = WaterMask(bounds, page.shape, river_polygons, shoreline_band=0)
        if azimuthal is not None:
            return read_lambert_population(page, bounds, levels, azimuthal, lake_mask, river_mask)
        window = source_window(page.shape, bounds, slice_name, slice_window, slice_bounds=slice_bounds)
        first_row, last_row, first_column, last_column = window
        if slice_window is not None or slice_bounds is not None or slice_name != "world":
            bounds = window_bounds(page, bounds, window)
        source_shape = (last_row - first_row, last_column - first_column)
        earth = EqualEarth(bounds, world=slice_name == "world") if projection == EQUAL_EARTH else None
        if earth is None:
            row_edges = None
            if projection == EQUAL_AREA:
                latitudes = np.linspace(bounds[3], bounds[1], source_shape[0] + 1)
                row_edges = -equal_area_northing(latitudes)  # Rows run from north to south.
            column_windows = [(first_column, last_column, 0)]
            accumulators = [Bins(source_shape, (level.height, level.width), row_edges=row_edges) for level in levels]
        else:
            latitudes = np.linspace(bounds[3], bounds[1], 2 * source_shape[0] + 1)
            row_edges, scales, weights = equal_earth_bands(latitudes)
            step = (raster_east - raster_west) / page.imagewidth
            column_windows = list(longitude_windows(raster_west, step, page.imagewidth, earth))
            accumulators = [EqualEarthBins(row_edges, level, earth.bounds) for level in levels]
        retained_total = lake_removed = river_removed = 0.0
        for values, valid, in_lake, in_river, top, left, shift in population_chunks(
                page, first_row, last_row, column_windows, lake_mask, river_mask):
            if earth is None:
                retained_total += float(np.sum(values, dtype=np.float64, where=valid))
                if in_lake is not None:
                    lake_removed += float(np.sum(values, dtype=np.float64, where=in_lake))
                if in_river is not None:
                    river_removed += float(np.sum(values, dtype=np.float64, where=in_river))
                for bins in accumulators:
                    bins.add(values, valid, top - first_row, left - first_column)
            else:
                first_band = 2 * (top - first_row)
                bands = slice(first_band, first_band + 2 * values.shape[0])
                west = raster_west - earth.meridian + left * step + shift
                chunk = EqualEarthChunk(values, valid, first_band, scales[bands], weights[bands], west, step)
                west, _, east, _ = earth.bounds
                retained_total += chunk.total(west, east)
                for bins in accumulators:
                    bins.add(chunk)
                if in_lake is not None:
                    chunk.set_population(values, in_lake)
                    lake_removed += chunk.total(west, east)
                if in_river is not None:
                    chunk.set_population(values, in_river)
                    river_removed += chunk.total(west, east)

    grids = [(bins.counts, bins.land) for bins in accumulators]
    check_population_totals(grids, retained_total)
    return Population(bounds, retained_total + lake_removed + river_removed, lake_removed, grids, window,
                      river_removed)

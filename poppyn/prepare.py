"""Generate a Poppyn population map from a WorldPop GeoTIFF."""

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from subprocess import CalledProcessError
from time import monotonic

import numpy as np

from . import basemap, lakes
from .cache import ArrayCache, cache_key, file_digest
from .cities import normalise
from .crop import resolve_crop
from .output import staged_output, write_json
from .population import WORLDPOP_100M_SPACING, Population, Source, level_for_source, read_population
from .projection import EQUAL_AREA, EQUAL_AREA_CRS, EQUAL_EARTH, GEOGRAPHIC, LAMBERT_AZIMUTHAL, equal_area_bounds
from .redistribution import round_marks, settle
from .render import MAP_FILENAME, OSM_RIVER_CREDIT, annotate, binary_image, heatmap_image, write_map
from .sources import (
    DEFAULT_SOURCE, require_river_source, require_worldpop_mosaic,
    require_worldpop_source, source_credit,
)
from .statics import CONTINENTAL_AREAS, REGIONS


DEFAULT_GPU = Path(".pixi/poppyn-redistribute")
DEFAULT_OUTPUT = Path("data/output/v4")
# Retain the former prepare.py digest so existing V4 caches survive rendering changes.
# Bump this version when this module changes the cached population grids or their metadata.
POPULATION_CACHE_VERSION = "96df1c300a59cbdccd02f9735116269d816eac0f26e2dcf2e3d3b1cc683b79bb"


def pinholes(land, marks):
    interior = land[1:-1, 1:-1] & ~marks[1:-1, 1:-1]
    height, width = interior.shape
    for y, x in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        interior &= marks[y:y + height, x:x + width]
    return int(interior.sum())


def _sum_aligned_blocks(grid):
    """Sum aligned 2 × 2 blocks for the error report, padding odd edges."""
    height, width = grid.shape
    if height % 2 or width % 2:
        grid = np.pad(grid, ((0, height % 2), (0, width % 2)))
    return grid.reshape((height + 1) // 2, 2, (width + 1) // 2, 2).sum(axis=(1, 3))


def local_errors(initial, settled, marks):
    """Report errors against the original and settled population on aligned blocks."""
    reports = []
    size = 1
    marks = marks.astype(np.int32)
    while initial.shape != (1, 1) and size < 128:
        size *= 2
        initial, settled, marks = map(_sum_aligned_blocks, (initial, settled, marks))
        if size in (2, 8, 32, 128):
            reports.append({
                "blockWidth": size,
                "meanAbsoluteNetErrorMarks": float(np.abs(marks - initial).mean()),
                "maxAbsoluteNetErrorMarks": float(np.abs(marks - initial).max()),
                "maxAbsoluteRoundingErrorMarks": float(np.abs(marks - settled).max()),
            })
    return reports


def population_for_run(source, crop, level, cache, key, river_polygons):
    cached = cache.load(f"population-{key}", "metadata", "counts", "land")
    if cached is not None:
        metadata, counts, land = cached
        bounds, total, lake_removed, window, river_removed = json.loads(metadata.item())
        print("Reusing population estimates from an earlier run.", flush=True)
        return Population(tuple(bounds), total, lake_removed, counts, land, tuple(window),
                          river_removed)

    print("Reading WorldPop estimates and grouping them into map pixels.", flush=True)
    population = read_population(source, crop, level, river_polygons)
    cache.save(f"population-{key}",
               metadata=np.array(json.dumps([population.bounds, population.population, population.lake_removed,
                                             population.window, population.river_removed])),
               counts=population.counts, land=population.land)
    return population


def solve_level(level, counts, land, wrap_x, cache, key, solver_options):
    cached = cache.load(f"binary-{key}", "marks", "audit")
    if cached is not None:
        marks, audit = cached
        print(f"Reusing the {level.width:,}-pixel map from an earlier run.", flush=True)
        return marks, {**json.loads(audit.item()), "redistributionCacheHit": True}

    def progress(passes, overflow, drift):
        print(f"  After {passes:,} rounds, dense pixels still hold about {overflow * target:,.0f} "
              f"people above their capacity. The total differs by {drift * target:+,.1f} people "
              "due to numerical rounding.", flush=True)

    target = level.people_per_mark
    print(f"Spreading population on the {level.width:,} by {level.height:,} map. "
          f"One bright pixel represents {target:,} people.", flush=True)
    solved = settle(counts, land, target, wrap_x=wrap_x, progress=progress, **solver_options)
    total = float(counts.sum(dtype=np.float64))
    marks = round_marks(solved.grid, land, math.floor(total / target + 0.5))
    number_of_marks = int(marks.sum())
    initial_mass = counts / target
    settled_mass = np.where(land, solved.grid, 0).astype(np.float64)
    audit = {
        "aggregatedPopulation": total,
        "passes": solved.passes,
        "redistributionSeconds": solved.seconds,
        "redistributionCacheHit": False,
        "overflowMarks": solved.overflow,
        "massDriftMarks": solved.mass_drift,
        "floatConversionDriftMarks": solved.conversion_drift,
        "marks": number_of_marks,
        "peopleRepresented": number_of_marks * target,
        "populationRoundingResidualPeople": total - number_of_marks * target,
        "netRedistributionPeople": float(np.abs(settled_mass - initial_mass).sum() * target / 2),
        "eligiblePinholes": pinholes(land, marks),
        "localErrors": local_errors(initial_mass, np.minimum(settled_mass, 1), marks),
    }
    cache.save(f"binary-{key}", marks=marks, audit=np.array(json.dumps(audit)))
    print(f"Placed {number_of_marks:,} bright pixels representing about "
          f"{number_of_marks * target:,} people. Spreading took {solved.seconds:.1f} seconds.", flush=True)
    return marks, audit


def generate(source, output, crop, level, *, raw=False, annotated=False, colour_nodata=False, rivers=None,
             cache_dir=None, force_rerun=False, report_path=None, **solver_options):
    start = monotonic()
    river_polygons = river_file = river_credit = None
    if rivers is not None:
        # WorldPop's 100 m WGS 84 grid has three-arc-second cells.
        if not math.isclose(source.spacing, WORLDPOP_100M_SPACING, rel_tol=0.01):
            raise ValueError("--rivers requires a 100 m WorldPop source (3-arc-second cells)")
        require_river_source(rivers, source, crop)
        river_polygons = lakes.read_polygons(rivers)
        river_file = {"sourceFile": rivers.name, "sha256": file_digest(rivers)}
        river_credit = OSM_RIVER_CREDIT
    cache = ArrayCache(cache_dir, force_rerun)
    population_key = binary_key = ""
    if cache.directory is not None:
        code = Path(__file__).parent
        population_key = cache_key(
            [(path.name, file_digest(path)) for path in source.paths], crop.bounds, crop.projection,
            None if crop.frame is None else crop.frame.metadata(),
            level.metadata(), np.__version__, version("tifffile"), version("imagecodecs"),
            file_digest(code / "population.py"), file_digest(code / "projection.py"),
            file_digest(code / "statics.py"), POPULATION_CACHE_VERSION,
            file_digest(Path(lakes.__file__)), file_digest(lakes.LAKES_PATH),
            None if river_file is None else river_file["sha256"],
        )
        if not raw:
            options = solver_options.copy()
            gpu = options.pop("gpu", None)
            binary_key = cache_key(population_key, options, file_digest(Path(gpu)) if gpu else "numpy",
                                   file_digest(code / "redistribution.py"))
    population = population_for_run(source, crop, level, cache, population_key, river_polygons)
    west, _, east, _ = population.bounds
    wrap_x = crop.frame is None and math.isclose(east - west, 360, abs_tol=0.0001)
    report = {
        # A city is reported by its matched name, which can be more specific than the typed query.
        "slice": "world" if crop.is_world else normalise(crop.title).replace(" ", "-"),
        "sourceFiles": [path.name for path in source.paths],
        "sourceWindow": None if crop.is_world else population.window,
        "sourcePopulation": population.population,
        "lakePopulationRemovedPeople": population.lake_removed,
        "aggregationSeconds": monotonic() - start,
        "levels": [],
    }
    prepared_population = population.population - population.lake_removed - population.river_removed
    print(f"Prepared estimates for about {prepared_population:,.0f} people "
          f"in {report['aggregationSeconds']:.1f} seconds.", flush=True)
    if population.lake_removed:
        print(f"The lake mask removed estimates for {population.lake_removed:,.2f} people in open water.",
              flush=True)
    if river_file is not None:
        report["riverData"] = river_file
        report["riverPopulationRemovedPeople"] = population.river_removed
        print(f"The river mask removed estimates for {population.river_removed:,.2f} people in mapped channels.",
              flush=True)
    projection_metadata = {} if crop.frame is None else crop.frame.metadata()
    if crop.projection == EQUAL_AREA:
        projection_metadata = {"crs": EQUAL_AREA_CRS, "projectedBounds": equal_area_bounds(population.bounds)}
    report.update(projection_metadata)
    projection_name = {EQUAL_EARTH: "Equal Earth", LAMBERT_AZIMUTHAL: "Lambert Azimuthal Equal Area"}.get(
        crop.projection, "Cylindrical equal-area")

    counts, land = population.counts, population.land
    metadata = level.metadata()
    outside = crop.frame.outside(level.width, level.height) & ~land if crop.projection == EQUAL_EARTH else None
    display_land, river_pixels = basemap.Basemap(population.bounds, crop, river_polygons).masks(
        level.width, level.height)
    display_land |= land
    if river_pixels is not None:
        if raw:
            river_pixels &= ~land  # Keep estimated population visible in the heatmap.
        display_land &= ~river_pixels
    no_coverage = None
    if colour_nodata:
        no_coverage = display_land & ~land
        if outside is not None:
            no_coverage &= ~outside
        if not no_coverage.any():
            no_coverage = None
    if raw:
        print(f"Colouring the {level.width:,} by {level.height:,} map by estimated population.", flush=True)
        image, maximum = heatmap_image(counts, display_land, outside=outside, no_coverage=no_coverage)
        metadata.pop("peoplePerMark")
        metadata["maxPeoplePerPixel"] = maximum
        audit = {"aggregatedPopulation": float(counts.sum(dtype=np.float64))}
        title = f"Raw Population Heatmap: {crop.title}"
        subtitle = f"WorldPop population estimates"
        lines = [f"Log scale from 0 to {maximum:,.1f} people per pixel."]
    else:
        marks, audit = solve_level(level, counts, land, wrap_x, cache, binary_key, solver_options)
        image = binary_image(display_land, marks, outside=outside, no_coverage=no_coverage)
        title = f"People As Pixels: {crop.title}"
        subtitle = f"One pixel for every {level.people_per_mark:,} people"
        lines = [
            f"{audit['peopleRepresented']:,} people are represented.",
            f"{audit['marks']:,} white pixels are placed at their approximate locations.",
            "A diffusion algorithm is used to spread out dense areas and join sparse",
            "areas to a single representative pixel."
        ]
    if annotated:
        image = annotate(image, title, subtitle, lines, population.bounds,
                         projected_bounds=projection_metadata.get("projectedBounds"),
                         projection_name=projection_name,
                         source_credit=source_credit(source), river_credit=river_credit)
    with staged_output(output.parent.resolve() / output.name) as staged:
        write_map(staged / MAP_FILENAME, image, attribution=river_credit)
    report["levels"].append({**metadata, **audit})
    if report_path is not None:
        write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path,
                        help=f"explicit WorldPop GeoTIFF path (default: {DEFAULT_SOURCE})")
    parser.add_argument("output", nargs="?", type=Path,
                        help=f"output directory override (default: a named run under {DEFAULT_OUTPUT})")
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--gpu", type=Path, default=DEFAULT_GPU,
                        help="path to the compiled Mojo executable (default: %(default)s)")
    engine.add_argument("--cpu", action="store_true", help="use NumPy instead of the GPU")
    parser.add_argument("--slice",
                        help=("world, a city, "
                              f"a region ({', '.join(REGIONS)}), "
                              f"or a continental area ({', '.join(CONTINENTAL_AREAS)})"))
    parser.add_argument("--resolution", choices=("1km", "100m"),
                        help="WorldPop source resolution (default: 1km; 100m combines country files as needed)")
    grid_size = parser.add_mutually_exclusive_group(required=True)
    grid_size.add_argument("--width", type=int, help="width of the map in pixels")
    grid_size.add_argument("--pixel-size", type=int, metavar="METRES",
                           help="side length of a Lambert Azimuthal pixel at full resolution, in metres")
    parser.add_argument("--projection", choices=(GEOGRAPHIC, EQUAL_AREA, EQUAL_EARTH, LAMBERT_AZIMUTHAL),
                        default=GEOGRAPHIC, help="map grid (default: %(default)s)")
    parser.add_argument("--pop-target", type=int, required=True, help="people represented by one bright pixel")
    parser.add_argument("--annotated", action="store_true", help="draw a title and credits on the map")
    parser.add_argument("--colour-nodata", action="store_true", help="use a distinct shade for inland NoData")
    parser.add_argument("--rivers", type=Path, metavar="GEOJSON",
                        help="mask OpenStreetMap river polygons from a local GeoJSON file (100 m sources only)")
    parser.add_argument("--raw", action="store_true", help="export a heatmap of the aggregated source population")
    parser.add_argument("--force-rerun", action="store_true", help="recompute and refresh cached data")
    parser.add_argument("--batch-passes", type=int, default=256)
    parser.add_argument("--max-passes", type=int, help="optional hard limit on redistribution rounds")
    parser.add_argument("--overflow-tolerance", type=float, default=0.20,
                        help="allowed population above pixel capacity, in bright pixels' worth of people")
    parser.add_argument("--drift-tolerance", type=float, default=0.20,
                        help="allowed change in the population total, in bright pixels' worth of people")
    parser.add_argument("--report", type=Path, help="write population accounting and timing as JSON")
    args = parser.parse_args()
    if args.pixel_size is not None and (args.pixel_size < 1 or args.projection != LAMBERT_AZIMUTHAL):
        parser.error("--pixel-size requires a positive number of metres and --projection lambert-azimuthal")
    if args.width is not None and args.width < 1:
        parser.error("--width must be positive")
    if args.pop_target < 1:
        parser.error("--pop-target must be positive")
    if args.resolution is not None and args.source is not None:
        parser.error("use either --resolution to select a WorldPop file or an explicit GeoTIFF path")
    if args.rivers is not None and args.source is None and args.resolution != "100m":
        parser.error("--rivers requires --resolution 100m or an explicit 100 m GeoTIFF")
    gpu = None if args.raw or args.cpu else args.gpu

    try:
        crop, width = resolve_crop(args.slice, args.projection, width=args.width, pixel_size=args.pixel_size)
        if args.source is not None:
            source = Source.from_file(args.source)
        elif args.resolution == "100m":
            source = require_worldpop_mosaic(crop)
        else:
            source = require_worldpop_source()
        crop = crop.for_source(source)

        output = args.output
        if output is None:
            suffix = "" if args.projection == GEOGRAPHIC else f"_{args.projection}"
            if args.resolution == "100m":
                suffix += "_100m"
            if args.rivers is not None:
                suffix += "_rivers"
            if args.annotated:
                suffix += "_annotated"
            output = DEFAULT_OUTPUT / f"{'raw_' if args.raw else ''}{crop.name}_{width}_{args.pop_target}{suffix}"
        output = output.parent.resolve() / output.name
        mode = "population heatmap" if args.raw else "binary population map"
        processor = "" if args.raw else " on the CPU" if gpu is None else " on the GPU"
        print(f"Making a {width:,}-pixel-wide {mode} for {crop.title}{processor}.", flush=True)
        print(f"Output will be published to {output}", flush=True)

        if gpu is not None and (not gpu.is_file() or not os.access(gpu, os.X_OK)):
            raise ValueError(f"GPU executable is missing or not executable at {gpu}. "
                             "Run 'pixi run --locked build-gpu' to build the default, or use --cpu.")
        level = level_for_source(source, crop, width, args.pop_target)
        generate(source, output, crop, level, raw=args.raw, annotated=args.annotated,
                 colour_nodata=args.colour_nodata, rivers=args.rivers, cache_dir=Path("data/cache/v3"),
                 force_rerun=args.force_rerun, report_path=args.report, gpu=gpu, batch_passes=args.batch_passes,
                 max_passes=args.max_passes, overflow_tolerance=args.overflow_tolerance,
                 drift_tolerance=args.drift_tolerance)
    except ValueError as error:
        parser.error(str(error))
    except (OSError, CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {output / MAP_FILENAME}", flush=True)

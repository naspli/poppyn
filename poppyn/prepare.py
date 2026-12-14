"""Generate a Poppyn population map from a WorldPop GeoTIFF."""

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
from subprocess import CalledProcessError
from time import monotonic

import numpy as np

from . import basemap, lakes
from .cache import ArrayCache, cache_key, file_digest
from .cities import CITY_HALF_SIZE_KM, find_city, normalise
from .output import catalogue_stage, publish_catalogue, write_json
from .population import Population, WorldPopMosaic, levels_for_source, read_population
from .projection import (
    EQUAL_AREA, EQUAL_AREA_CRS, EQUAL_EARTH, GEOGRAPHIC, LAMBERT_AZIMUTHAL,
    EqualEarth, LambertAzimuthal, equal_area_bounds,
)
from .redistribution import round_marks, settle
from .render import MAP_FILENAME, OSM_RIVER_CREDIT, annotate, binary_image, heatmap_image, write_map, write_tiles
from .sources import (
    DEFAULT_SOURCE, projected_source_bounds, require_natural_earth, require_river_source, require_worldpop_mosaic,
    require_worldpop_source, source_credit,
)
from .statics import CONTINENTAL_AREAS, REGIONS, WORLD_SLICES


DEFAULT_GPU = Path(".pixi/poppyn-redistribute")
DEFAULT_OUTPUT = Path("data/output/v4")
# Retain the former prepare.py digest so existing V4 caches survive rendering changes.
# Bump this version when this module changes the cached population grids or their metadata.
POPULATION_CACHE_VERSION = "96df1c300a59cbdccd02f9735116269d816eac0f26e2dcf2e3d3b1cc683b79bb"
SLICE_TITLES = {
    "britain-and-ireland": "Britain and Ireland",
    "gulf-of-guinea": "Gulf of Guinea",
    "java-and-bali": "Java and Bali",
    "rhine-meuse": "Rhine–Meuse",
    "west-and-central-asia": "West and Central Asia",
}


def area_title(name):
    return SLICE_TITLES.get(name, name.replace("-", " ").replace("_", " ").title())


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


def population_for_run(source, levels, cache, key, **reader_options):
    fields = [f"{kind}_{level.width}" for level in levels for kind in ("counts", "land")]
    cached = cache.load(f"population-{key}", "metadata", *fields)
    if cached is not None:
        metadata, *arrays = cached
        bounds, total, lake_removed, window, river_removed = json.loads(metadata.item())
        print("Reusing population estimates from an earlier run.", flush=True)
        return Population(tuple(bounds), total, lake_removed, list(zip(arrays[::2], arrays[1::2])),
                          tuple(window), river_removed)

    print("Reading WorldPop estimates and grouping them into map pixels.", flush=True)
    population = read_population(source, levels, **reader_options)
    cache.save(f"population-{key}",
               metadata=np.array(json.dumps([population.bounds, population.population, population.lake_removed,
                                             population.window, population.river_removed])),
               **dict(zip(fields, (array for grid in population.grids for array in grid))))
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


def generate(source, output, levels, *, tile_width=None, slice_name="world", slice_window=None,
             slice_bounds=None, slice_title=None, projection=GEOGRAPHIC, azimuthal=None, annotated=False, raw=False,
             colour_nodata=False, rivers=None, cache_dir=None, force_rerun=False, report_path=None, **solver_options):
    if (slice_window is not None or slice_bounds is not None) and (not slice_name or slice_name == "world"):
        raise ValueError("custom slices require a name")
    require_natural_earth(basemap.LAND_PATH, lakes.LAKES_PATH)
    if rivers is not None:
        require_river_source(rivers, source, slice_name, slice_window, slice_bounds=slice_bounds,
                             projection=projection, azimuthal=azimuthal)
    output = output.parent.resolve() / output.name
    if report_path is not None:
        report_path = report_path.parent.resolve() / report_path.name
        if report_path == output:
            raise ValueError("report path must differ from the catalogue directory")
    with catalogue_stage(output, report_path, raw=raw) as staged:
        report = render_catalogue(staged, source, levels, tile_width, slice_name, slice_window,
                                  projection, annotated, raw, ArrayCache(cache_dir, force_rerun), solver_options,
                                  slice_bounds=slice_bounds, slice_title=slice_title, azimuthal=azimuthal,
                                  colour_nodata=colour_nodata, rivers=rivers)
        publish_catalogue(staged, output, report, report_path)
        return report


def render_catalogue(staged, source, levels, tile_width, slice_name, slice_window, projection,
                     annotated, raw, cache, solver_options, *, slice_bounds=None, slice_title=None, azimuthal=None,
                     colour_nodata=False, rivers=None):
    start = monotonic()
    region_bounds = slice_bounds or WORLD_SLICES.get(slice_name)
    population_key = binary_key = ""
    river_polygons = None
    river_file = None
    if rivers is not None:
        river_polygons = lakes.read_polygons(rivers)
        river_file = {"sourceFile": rivers.name, "sha256": file_digest(rivers)}
    river_credit = OSM_RIVER_CREDIT if river_file else None
    source_files = source.paths if isinstance(source, WorldPopMosaic) else (source,)
    if cache.directory is not None:
        code = Path(__file__).parent
        source_key = ([(path.name, file_digest(path)) for path in source_files] if isinstance(source, WorldPopMosaic)
                      else file_digest(source))
        population_key = cache_key(
            source_key, slice_window, region_bounds, projection,
            None if azimuthal is None else azimuthal.metadata(),
            [level.metadata() for level in levels], np.__version__, version("tifffile"), version("imagecodecs"),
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
    population = population_for_run(source, levels, cache, population_key, slice_name=slice_name,
                                    slice_window=slice_window, slice_bounds=slice_bounds, projection=projection,
                                    azimuthal=azimuthal, river_polygons=river_polygons)
    west, _, east, _ = population.bounds
    earth = EqualEarth(population.bounds, world=slice_name == "world") if projection == EQUAL_EARTH else None
    wrap_x = earth is None and azimuthal is None and math.isclose(east - west, 360, abs_tol=0.0001)
    report = {
        "slice": slice_name,
        "sourceWindow": None if slice_window is None and slice_name == "world" else population.window,
        "sourcePopulation": population.population,
        "lakePopulationRemovedPeople": population.lake_removed,
        "aggregationSeconds": monotonic() - start,
        "levels": [],
    }
    if len(source_files) == 1:
        report["sourceFile"] = source_files[0].name
    if isinstance(source, WorldPopMosaic):
        report["sourceFiles"] = [path.name for path in source_files]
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
    tiles_directory = staged / f"tiles_{tile_width}"
    manifest = {"version": 3, "tileSize": tile_width, "bounds": population.bounds, "levels": []}
    if river_credit:
        manifest["attribution"] = river_credit
    projection_metadata = {}
    projection_name = "Cylindrical equal-area"
    if projection == EQUAL_AREA:
        projection_metadata = {"crs": EQUAL_AREA_CRS, "projectedBounds": equal_area_bounds(population.bounds)}
    elif earth is not None:
        projection_metadata = earth.metadata()
        projection_name = "Equal Earth"
    elif azimuthal is not None:
        projection_metadata = azimuthal.metadata()
        projection_name = "Lambert Azimuthal Equal Area"
    manifest.update(projection_metadata)
    report.update(projection_metadata)
    if raw:
        manifest.update(kind="raw", colourScale="log1p")
    name = slice_title or (area_title(slice_name) if slice_name != "world" else "the World")
    background = basemap.Basemap(population.bounds, projection, earth, azimuthal=azimuthal, river_polygons=river_polygons)
    for split, (level, (counts, land)) in enumerate(zip(levels, population.grids)):
        metadata = level.metadata()
        outside = None if earth is None else earth.outside(level.width, level.height) & ~land
        display_land, river_pixels = background.masks(level.width, level.height)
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
            title = f"Raw Population Heatmap: {name}"
            subtitle = f"WorldPop population estimates"
            lines = [f"Log scale from 0 to {maximum:,.1f} people per pixel."]
        else:
            marks, audit = solve_level(level, counts, land, wrap_x, cache,
                                       cache_key(binary_key, level.width), solver_options)
            image = binary_image(display_land, marks, outside=outside, no_coverage=no_coverage)
            title = f"People As Pixels: {name}"
            subtitle = f"One pixel for every {level.people_per_mark:,} people"
            lines = [
                f"{audit['peopleRepresented']:,} people are represented.",
                f"{audit['marks']:,} white pixels are placed at their approximate locations.",
                "A diffusion algorithm is used to spread out dense areas and join sparse",
                "areas to a single representative pixel."
            ]
        tile_count = bytes_written = 0
        if tile_width is not None:
            tile_count, bytes_written = write_tiles(tiles_directory / str(split), image, tile_width=tile_width,
                                                    attribution=river_credit)
            manifest["levels"].append({"split": split, **metadata})
            print(f"Saved {tile_count:,} tiles for the {level.width:,}-pixel map.", flush=True)
        if split == len(levels) - 1:
            cover = image
            if annotated:
                cover = annotate(image, title, subtitle, lines, population.bounds,
                                 projected_bounds=projection_metadata.get("projectedBounds"),
                                 projection_name=projection_name,
                                 source_credit=source_credit(source), river_credit=river_credit)
            write_map(staged / MAP_FILENAME, cover, raw=raw, attribution=river_credit)
        report["levels"].append({**metadata, **audit, "tiles": tile_count, "tileBytes": bytes_written})
    if tile_width is not None:
        write_json(tiles_directory / "manifest.json", manifest)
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
    parser.add_argument("--slice", dest="slice_name",
                        help=("world, a city, a name for --slice-idx, "
                              f"a region ({', '.join(REGIONS)}), "
                              f"or a continental area ({', '.join(CONTINENTAL_AREAS)})"))
    parser.add_argument("--slice-idx", dest="slice_window", type=int, nargs=4,
                        metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"), help="custom half-open source window")
    parser.add_argument("--resolution", choices=("1km", "100m"),
                        help="WorldPop source resolution (default: 1km; 100m combines country files as needed)")
    grid_size = parser.add_mutually_exclusive_group(required=True)
    grid_size.add_argument("--width", "--max-width", type=int, help="width of the map in pixels")
    grid_size.add_argument("--pixel-size", type=int, metavar="METRES",
                           help="side length of a Lambert Azimuthal pixel at full resolution, in metres")
    parser.add_argument("--projection", choices=(GEOGRAPHIC, EQUAL_AREA, EQUAL_EARTH, LAMBERT_AZIMUTHAL),
                        default=GEOGRAPHIC, help="map grid (default: %(default)s)")
    parser.add_argument("--tile-width", type=int, help="also export tiles of this size at multiple zoom steps")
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
    args = vars(parser.parse_args())
    resolution = args.pop("resolution")
    width, pixel_size = args.pop("width"), args.pop("pixel_size")
    projection = args["projection"]
    if pixel_size is not None and (pixel_size < 1 or projection != LAMBERT_AZIMUTHAL):
        parser.error("--pixel-size requires a positive number of metres and --projection lambert-azimuthal")
    if width is not None and width < 1:
        parser.error("--width must be positive")
    if resolution is not None and args["source"] is not None:
        parser.error("use either --resolution to select a WorldPop file or an explicit GeoTIFF path")
    if args["rivers"] is not None and args["source"] is None and resolution != "100m":
        parser.error("--rivers requires --resolution 100m or an explicit 100 m GeoTIFF")
    cpu = args.pop("cpu")
    if args["raw"] or cpu:
        args["gpu"] = None
    query = (args["slice_name"] or "").strip()
    name = re.sub(r"\s+", "-", query.lower())
    window = args["slice_window"]
    city = None
    if window is not None:
        if not re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", name) or len(name) > 64:
            parser.error("--slice-idx requires a --slice name of up to 64 letters, digits, spaces, hyphens or underscores")
        if name in ("world", *WORLD_SLICES):
            parser.error(f"use a distinct name for the custom slice (\"{name}\" is reserved)")
        top, bottom, left, right = window
        if not (0 <= top < bottom and 0 <= left < right):
            parser.error("--slice-idx requires non-negative, increasing row and column indices")
    elif name:
        name = name.replace("–", "-")
        if name not in ("world", *WORLD_SLICES):
            try:
                city = find_city(query)
            except (ValueError, OSError) as error:
                parser.error(str(error))
            name = city.slug
            if args["projection"] == LAMBERT_AZIMUTHAL:
                args["azimuthal"] = LambertAzimuthal(city.longitude, city.latitude, CITY_HALF_SIZE_KM * 1000)
            else:
                args["slice_bounds"] = city.bounds()
            args["slice_title"] = city.label
            print(f"Matched {city.label} ({city.latitude:.3f}°, {city.longitude:.3f}°). "
                  f"Selecting about {CITY_HALF_SIZE_KM} km in each direction.", flush=True)
    args["slice_name"] = name or "world"
    try:
        if projection == LAMBERT_AZIMUTHAL:
            if city is not None:
                if pixel_size is not None:
                    width, remainder = divmod(2 * CITY_HALF_SIZE_KM * 1000, pixel_size)
                    if remainder:
                        raise ValueError("--pixel-size must divide the city crop width of 100,000 metres")
            else:
                if window is None:
                    if name not in WORLD_SLICES:
                        raise ValueError("--projection lambert-azimuthal requires a named or custom crop")
                    bounds = WORLD_SLICES[name]
                else:
                    grid = args["source"]
                    if grid is None:
                        grid = WorldPopMosaic(()) if resolution == "100m" else require_worldpop_source("1km", None)
                    bounds = projected_source_bounds(grid, name, window, None, GEOGRAPHIC, None)
                args["azimuthal"], width = LambertAzimuthal.for_crop(bounds, width=width, pixel_size=pixel_size)
        if args["source"] is None:
            if resolution == "100m":
                args["source"] = require_worldpop_mosaic(args["slice_name"], window, slice_bounds=args.get("slice_bounds"),
                                                         projection=projection, azimuthal=args.get("azimuthal"))
            else:
                args["source"] = require_worldpop_source("1km", city)
    except ValueError as error:
        parser.error(str(error))
    except OSError as error:
        parser.exit(1, f"{error}\n")
    tile_width = args["tile_width"]
    pop_target = args.pop("pop_target")
    report_path = args.pop("report")
    if args["output"] is None:
        prefix = "raw_" if args["raw"] else ""
        suffix = "" if args["projection"] == GEOGRAPHIC else f"_{args['projection']}"
        if resolution == "100m":
            suffix += "_100m"
        if args["rivers"] is not None:
            suffix += "_rivers"
        if args["annotated"]:
            suffix += "_annotated"
        output_slice = normalise(query).replace(" ", "-") if city is not None else args["slice_name"]
        run_name = f"{prefix}{output_slice}_{width}_{pop_target}{suffix}"
        args["output"] = DEFAULT_OUTPUT / run_name

    output = args["output"].parent.resolve() / args["output"].name
    mode = "population heatmap" if args["raw"] else "binary population map"
    processor = (" on the GPU" if args["gpu"] else " on the CPU") if not args["raw"] else ""
    title = args.get("slice_title") or area_title(args["slice_name"])
    print(f"Making a {width:,}-pixel-wide {mode} for {title}{processor}.", flush=True)
    print(f"Output will be published to {output}", flush=True)
    try:
        gpu = args["gpu"]
        if gpu is not None and (not gpu.is_file() or not os.access(gpu, os.X_OK)):
            raise ValueError(f"GPU executable is missing or not executable at {gpu}. "
                             "Run 'pixi run --locked build-gpu' to build the default, or use --cpu.")
        args["levels"] = levels_for_source(args["source"], width, pop_target, tile_width=tile_width,
                                           slice_name=args["slice_name"], slice_window=window,
                                           slice_bounds=args.get("slice_bounds"), projection=args["projection"],
                                           azimuthal=args.get("azimuthal"))
        generate(**args, cache_dir=Path("data/cache/v3"), report_path=report_path)
    except (ValueError, OSError, CalledProcessError) as error:
        parser.exit(1, f"Generation failed for {output}\n{error}\n")
    print(f"Saved {output / MAP_FILENAME}", flush=True)

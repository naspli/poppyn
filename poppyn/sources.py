"""Locate local map data and describe how to obtain missing files."""

import json
import math
from pathlib import Path
from shlex import quote

from .countries import countries_in_region, longitude_ranges
from .population import WORLDPOP_100M_SPACING, Source, source_window, window_bounds
from .projection import EQUAL_EARTH, EqualEarth


RAW_DIR = Path("data/raw")
COUNTRY_BOUNDARIES = RAW_DIR / "ne_10m_admin_0_map_units.geojson"
COUNTRY_BOUNDARIES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
    "ne_10m_admin_0_map_units.geojson"
)
WORLDPOP_URL = "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025"
DEFAULT_SOURCE = RAW_DIR / "global_pop_2025_CN_1km_R2025A_v1.tif"
COUNTRY_CODES = Path(__file__).with_name("data") / "worldpop_countries.json"
POSTPASS_URL = "https://postpass.geofabrik.de/api/interpreter"


def require_worldpop_source():
    require_worldpop_files("1km", [(DEFAULT_SOURCE, "0_Mosaicked/v1/1km")])
    return Source.from_file(DEFAULT_SOURCE)


def country_source(code):
    return RAW_DIR / f"{code.lower()}_pop_2025_CN_100m_R2025A_v1.tif", f"{code}/v1/100m"


def require_worldpop_files(resolution, sources):
    missing = [(path, folder) for path, folder in sources if not path.is_file()]
    if missing:
        expected = "\n".join(f"Expected WorldPop {resolution} file at {path}." for path, _ in missing)
        commands = []
        for path, folder in missing:
            url = f"{WORLDPOP_URL}/{folder}/constrained/{path.name}"
            commands.append(f"  curl --fail --location --retry 3 --output {path}.part {url} && mv {path}.part {path}")
        raise FileNotFoundError(
            f"{expected}\n"
            "Run these download commands from the Poppyn repository, then rerun Poppyn.\n"
            f"  mkdir -p {RAW_DIR}\n"
            + "\n".join(commands)
        )


def require_worldpop_mosaic(slice_name, *, slice_bounds, projection, azimuthal):
    # Country files share one global grid, so crops at a country's edge are not clipped.
    grid = Source((), (-180, -90, 180, 90), WORLDPOP_100M_SPACING)
    with COUNTRY_CODES.open(encoding="utf-8") as data:
        available = set(json.load(data).values())
    if slice_name == "world":
        codes = available
    else:
        if not COUNTRY_BOUNDARIES.is_file():
            partial = COUNTRY_BOUNDARIES.with_suffix(".geojson.part")
            raise FileNotFoundError(
                f"Expected Natural Earth country boundaries at {COUNTRY_BOUNDARIES}.\n"
                "Run these download commands from the Poppyn repository, then rerun Poppyn.\n"
                f"  mkdir -p {RAW_DIR}\n"
                f"  curl --fail --location --retry 3 --output {partial} {COUNTRY_BOUNDARIES_URL}"
                f" && mv {partial} {COUNTRY_BOUNDARIES}"
            )
        bounds = projected_source_bounds(grid, slice_name, slice_bounds, projection, azimuthal)
        codes = countries_in_region(COUNTRY_BOUNDARIES, bounds, available, azimuthal=azimuthal)
    if not codes:
        raise ValueError("no WorldPop 100 m country files cover the selected region")
    sources = [country_source(code) for code in sorted(codes)]
    require_worldpop_files("100m", sources)
    return Source(tuple(path for path, _ in sources), grid.bounds, grid.spacing)


def projected_source_bounds(source, slice_name, slice_bounds, projection, azimuthal):
    if azimuthal is not None:
        return azimuthal.geographic_bounds
    window = source_window(source, slice_name, slice_bounds=slice_bounds)
    west, south, east, north = window_bounds(source, window)
    if projection == EQUAL_EARTH:
        earth = EqualEarth((west, south, east, north), world=slice_name == "world")
        west = earth.meridian - earth.max_longitude_delta
        east = earth.meridian + earth.max_longitude_delta
    return west, south, east, north


def require_river_source(path, source, slice_name, *, slice_bounds, projection, azimuthal):
    if path.exists():
        return
    west, south, east, north = projected_source_bounds(source, slice_name, slice_bounds, projection, azimuthal)
    # Include source cells touching the edges, and split a crop that crosses the antimeridian.
    south, north = max(-90, south - 0.001), min(90, north + 0.001)
    ranges = longitude_ranges(west - 0.001, east + 0.001)
    envelopes = " OR ".join(f"geom && ST_MakeEnvelope({left:.8f}, {south:.8f}, {right:.8f}, {north:.8f}, 4326)"
                            for left, right in ranges)
    query = quote(f"q=SELECT osm_type, osm_id, geom FROM postpass_polygon WHERE ({envelopes}) "
                  "AND (tags @> '{\"natural\":\"water\",\"water\":\"river\"}' OR tags @> '{\"waterway\":\"riverbank\"}')")

    partial = path.with_name(path.name + ".part")
    part = quote(str(partial))
    commands = [
        f"mkdir -p -- {quote(str(path.parent))}",
        "curl --fail --silent --show-error --get --user-agent 'curl (city river polygon download)' "
        f"--data-urlencode {query} --output {part} {POSTPASS_URL}",
    ]
    if path.suffix == ".gz":
        commands.append(f"gzip -f -- {part}")
        partial = partial.with_suffix(".part.gz")
    commands.append(f"mv -- {quote(str(partial))} {quote(str(path))}")
    command = " && \\\n    ".join(commands)
    raise FileNotFoundError(
        f"Expected OpenStreetMap river polygons at {path}.\n"
        "To download them, run this command, then rerun Poppyn.\n"
        f"  {command}"
    )


def source_credit(source):
    if math.isclose(source.spacing, WORLDPOP_100M_SPACING, rel_tol=0.01):
        return "Population estimates from WorldPop Global2 (2025), 100 m · DOI 10.5258/SOTON/WP00839 · CC BY 4.0"
    if [path.name for path in source.paths] == [DEFAULT_SOURCE.name]:
        return "Population estimates from WorldPop Global2 (2025), R2025A v1 · DOI 10.5258/SOTON/WP00845 · CC BY 4.0"
    return None

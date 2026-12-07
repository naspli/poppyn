"""Locate local map data and describe how to obtain missing files."""

import json
from pathlib import Path
import re
from shlex import quote

from .countries import countries_in_region, longitude_ranges
from .population import WorldPopMosaic, open_population_grid, raster_bounds, source_window, window_bounds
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


def require_worldpop_source(resolution, city):
    if resolution == "100m":
        if city is None:
            raise ValueError("--resolution 100m requires a city name in --slice")
        with COUNTRY_CODES.open(encoding="utf-8") as data:
            code = json.load(data).get(city.country.strip())
        if code is None:
            raise ValueError(f"no 2025 WorldPop 100 m file is listed for {city.country}; "
                             "pass a GeoTIFF path or use the global 1 km file")
        source, folder = country_source(code)
    else:
        source = DEFAULT_SOURCE
        folder = "0_Mosaicked/v1/1km"

    require_worldpop_files(resolution, [(source, folder)])
    return source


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


def require_worldpop_mosaic(slice_name, slice_window, *, slice_bounds, projection, azimuthal):
    with COUNTRY_CODES.open(encoding="utf-8") as data:
        available = set(json.load(data).values())
    if slice_name == "world" and slice_window is None:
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
        grid = WorldPopMosaic(())
        bounds = projected_source_bounds(grid, slice_name, slice_window, slice_bounds, projection, azimuthal)
        codes = countries_in_region(COUNTRY_BOUNDARIES, bounds, available, azimuthal=azimuthal)
    if not codes:
        raise ValueError("no WorldPop 100 m country files cover the selected region")
    sources = [country_source(code) for code in sorted(codes)]
    require_worldpop_files("100m", sources)
    return WorldPopMosaic(tuple(path for path, _ in sources))


def require_natural_earth(*paths):
    missing = [path for path in paths if not path.is_file()]
    if missing:
        checkout = quote(str(Path(__file__).resolve().parents[1]))
        files = " ".join(quote(str(path)) for path in missing)
        raise FileNotFoundError(
            "Restore the missing bundled Natural Earth outlines from Git, then rerun Poppyn.\n"
            f"  git -C {checkout} restore --source=HEAD --worktree -- {files}"
        )


def projected_source_bounds(source, slice_name, slice_window, slice_bounds, projection, azimuthal):
    if azimuthal is not None:
        return azimuthal.geographic_bounds
    with open_population_grid(source) as page:
        bounds = raster_bounds(page)
        window = source_window(page.shape, bounds, slice_name, slice_window, slice_bounds=slice_bounds)
        west, south, east, north = window_bounds(page, bounds, window)
    if projection == EQUAL_EARTH:
        earth = EqualEarth((west, south, east, north), world=slice_name == "world")
        west = earth.meridian - earth.max_longitude_delta
        east = earth.meridian + earth.max_longitude_delta
    return west, south, east, north


def require_river_source(path, source, slice_name, slice_window, *, slice_bounds, projection, azimuthal):
    if path.exists():
        return
    west, south, east, north = projected_source_bounds(source, slice_name, slice_window, slice_bounds, projection, azimuthal)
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
    if isinstance(source, WorldPopMosaic) or re.fullmatch(r"[a-z]{3}_pop_2025_CN_100m_R2025A_v1\.tif", source.name):
        return "Population estimates from WorldPop Global2 (2025), 100 m · DOI 10.5258/SOTON/WP00839 · CC BY 4.0"
    if source.name == DEFAULT_SOURCE.name:
        return "Population estimates from WorldPop Global2 (2025), R2025A v1 · DOI 10.5258/SOTON/WP00845 · CC BY 4.0"
    if source.name == "ppp_2020_1km_Aggregated.tif":
        return "Population estimates from WorldPop 2020 DOI 10.5258/SOTON/WP00647 · CC BY 4.0"
    return None

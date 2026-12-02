"""Locate local WorldPop data and describe how to obtain missing files."""

import json
from pathlib import Path
import re


RAW_DIR = Path("data/raw")
WORLDPOP_URL = "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025"
DEFAULT_SOURCE = RAW_DIR / "global_pop_2025_CN_1km_R2025A_v1.tif"
COUNTRY_CODES = Path(__file__).with_name("data") / "worldpop_countries.json"


def require_worldpop_source(resolution, city):
    if resolution == "100m":
        if city is None:
            raise ValueError("--resolution 100m requires a city name in --slice")
        with COUNTRY_CODES.open(encoding="utf-8") as data:
            code = json.load(data).get(city.country.strip())
        if code is None:
            raise ValueError(f"no 2025 WorldPop 100 m file is listed for {city.country}; "
                             "pass a GeoTIFF path or use the global 1 km file")
        source = RAW_DIR / f"{code.lower()}_pop_2025_CN_100m_R2025A_v1.tif"
        folder = f"{code}/v1/100m"
    else:
        source = DEFAULT_SOURCE
        folder = "0_Mosaicked/v1/1km"

    if not source.is_file():
        url = f"{WORLDPOP_URL}/{folder}/constrained/{source.name}"
        raise FileNotFoundError(
            f"Expected WorldPop {resolution} file at {source}.\n"
            "To download it, run these commands from the Poppyn repository, then rerun Poppyn.\n"
            f"  mkdir -p {RAW_DIR}\n"
            f"  curl --fail --location --retry 3 --output {source}.part {url} && mv {source}.part {source}"
        )
    return source


def source_credit(source):
    if source.name == DEFAULT_SOURCE.name:
        return "Population estimates from WorldPop Global2 (2025), R2025A v1 · DOI 10.5258/SOTON/WP00845 · CC BY 4.0"
    if re.fullmatch(r"[a-z]{3}_pop_2025_CN_100m_R2025A_v1\.tif", source.name):
        return "Population estimates from WorldPop Global2 (2025), 100 m · DOI 10.5258/SOTON/WP00839 · CC BY 4.0"
    if source.name == "ppp_2020_1km_Aggregated.tif":
        return "Population estimates from WorldPop 2020 DOI 10.5258/SOTON/WP00647 · CC BY 4.0"
    return None

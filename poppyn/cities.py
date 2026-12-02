"""Look up cities in the bundled GeoNames catalogue."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import gzip
import json
import math
from pathlib import Path
import re
import unicodedata


CATALOGUE = Path(__file__).with_name("data") / "cities.json.gz"
CITY_HALF_SIZE_KM = 50
EARTH_RADIUS_KM = 6371.0
MINIMUM_SIMILARITY = 0.8


def normalise(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    letters = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", letters))


@dataclass(frozen=True)
class City:
    name: str
    region: str
    country: str
    latitude: float
    longitude: float

    @property
    def label(self):
        parts = dict.fromkeys((self.name, self.region, self.country))
        return ", ".join(part for part in parts if part)

    @property
    def slug(self):
        return normalise(self.label).replace(" ", "-")

    def bounds(self):
        """Approximate a 100 km square in ground distance at the city centre."""
        latitude_delta = math.degrees(CITY_HALF_SIZE_KM / EARTH_RADIUS_KM)
        longitude_delta = latitude_delta / math.cos(math.radians(self.latitude))
        return (self.longitude - longitude_delta, max(-90, self.latitude - latitude_delta),
                self.longitude + longitude_delta, min(90, self.latitude + latitude_delta))


def find_city(query):
    name, *qualifiers = (normalise(part) for part in query.split(","))
    if not name or not all(qualifiers):
        raise ValueError("enter a city name, optionally followed by a region or country separated by commas")
    qualifiers = set(qualifiers)

    with gzip.open(CATALOGUE, "rt", encoding="utf-8") as source:
        cities = json.load(source)

    matcher = SequenceMatcher(b=name)
    word_prefix = name + " "
    # Treat a pair of swapped neighbours as a common spelling error.
    transpositions = {
        name[:i] + name[i + 1] + name[i] + name[i + 2:]
        for i in range(len(name) - 1)
    } if len(name) >= 4 else set()
    best = None
    best_score = 0.0
    # The catalogue is sorted by population, which breaks ties and chooses among namesakes.
    for row in cities:
        city_name, region, country, _, _ = row
        if qualifiers and not qualifiers.issubset((normalise(region), normalise(country))):
            continue
        candidate = normalise(city_name)
        if candidate == name:
            return City(*row)
        score = 0.0
        if candidate in transpositions:
            score = 1.0
        elif len(name) >= 4 and best_score < 1:
            matcher.set_seq1(candidate)
            cutoff = max(best_score, MINIMUM_SIMILARITY)
            if matcher.real_quick_ratio() >= cutoff and matcher.quick_ratio() >= cutoff:
                score = matcher.ratio()
            if candidate.startswith(word_prefix):
                score = max(score, MINIMUM_SIMILARITY)
        if score >= MINIMUM_SIMILARITY and score > best_score:
            best, best_score = row, score
    if best is None:
        raise ValueError(f"no city match for {query!r}; check the spelling and use full region or country names")
    return City(*best)

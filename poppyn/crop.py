"""Work out which part of the world a map shows and how it is projected."""

from dataclasses import dataclass, replace

from .cities import CITY_HALF_SIZE_KM, find_city, normalise
from .population import source_window
from .projection import EQUAL_EARTH, LAMBERT_AZIMUTHAL, EqualEarth, LambertAzimuthal
from .statics import SLICE_TITLES, WORLD_SLICES


@dataclass(frozen=True)
class Crop:
    name: str  # Slug of the typed query, used in output names.
    title: str  # Place name for captions.
    projection: str
    bounds: tuple[float, float, float, float] | None  # Requested WGS 84 bounds, or None for the world.
    frame: EqualEarth | LambertAzimuthal | None = None

    @property
    def is_world(self):
        return self.bounds is None

    def for_source(self, source):
        """Fit an Equal Earth frame to the source cells that the crop covers."""
        if self.projection != EQUAL_EARTH:
            return self
        _, bounds = source_window(source, self.bounds)
        return replace(self, frame=EqualEarth(bounds, world=self.is_world))


def resolve_crop(query, projection, *, width, pixel_size):
    """Return the crop for a world, region or city query, and the map width."""
    name = normalise(query or "").replace(" ", "-") or "world"
    if name == "world":
        if projection == LAMBERT_AZIMUTHAL:
            raise ValueError("--projection lambert-azimuthal requires a named crop")
        return Crop(name, "the World", projection, None), width

    if name in WORLD_SLICES:
        bounds = WORLD_SLICES[name]
        title = SLICE_TITLES.get(name, name.replace("-", " ").title())
        frame = None
        if projection == LAMBERT_AZIMUTHAL:
            frame, width = LambertAzimuthal.for_crop(bounds, width=width, pixel_size=pixel_size)
        return Crop(name, title, projection, bounds, frame), width

    city = find_city(query)
    print(f"Matched {city.label} ({city.latitude:.3f}°, {city.longitude:.3f}°). "
          f"Selecting about {CITY_HALF_SIZE_KM} km in each direction.", flush=True)
    frame = None
    if projection == LAMBERT_AZIMUTHAL:
        frame = LambertAzimuthal(city.longitude, city.latitude, CITY_HALF_SIZE_KM * 1000)
        if pixel_size is not None:
            width, remainder = divmod(2 * CITY_HALF_SIZE_KM * 1000, pixel_size)
            if remainder:
                raise ValueError("--pixel-size must divide the city crop width of 100,000 metres")
    return Crop(name, city.label, projection, city.bounds(), frame), width


def read_bounds(crop, source):
    """Return the geographic envelope of the source cells that the map reads."""
    if crop.projection == LAMBERT_AZIMUTHAL:
        return crop.frame.geographic_bounds
    _, (west, south, east, north) = source_window(source, crop.bounds)
    if crop.projection == EQUAL_EARTH:
        west = crop.frame.meridian - crop.frame.max_longitude_delta
        east = crop.frame.meridian + crop.frame.max_longitude_delta
    return west, south, east, north

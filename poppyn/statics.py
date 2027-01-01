"""Geographic bounds for named map regions."""

# WGS 84 degrees in (west, south, east, north) order.
# People As Pixels regions for 500 m cells and 2,500 people per pixel.
REGIONS = {
    "britain-and-ireland": (-11, 49.5, 2.5, 61.2),
    "central-mexico": (-105, 17, -95.5, 23.5),
    "eastern-australia": (143.5, -39.5, 154, -26),
    "great-lakes": (-93, 41, -75, 49.5),
    "gulf-of-guinea": (-4.8, 3.5, 7.5, 10.5),
    "japan": (129, 29.5, 146, 46.5),
    "java-and-bali": (105, -9.5, 116, -5.5),
    "lake-victoria": (29, -4.5, 39, 3),
    "lower-ganges": (82.5, 20, 93, 28.7),
    "mesopotamia": (39, 28.5, 50, 37.8),
    "nile-valley": (28.5, 23.5, 34, 32.5),
    "rhine-meuse": (3, 47, 9.5, 54),
    "southeast-brazil": (-54, -27, -39, -14),
    "upper-ganges": (74.5, 24.5, 82.5, 31.5),
    "yangtze-delta": (116, 27.5, 123, 34.5),
}

# Overlapping crops for broad geographic coverage. Choose an export scale separately.
CONTINENTAL_AREAS = {
    "africa": (-30, -39, 62, 41),
    "east-asia": (92, 5, 150, 58),
    "europe": (-20, 34, 53, 72),
    "north-america": (-138, 11, -56, 74),
    "oceania": (94, -49, 191, 8),  # East bound is 169°W, across the antimeridian.
    "south-asia": (42, -3, 105, 47),
    "south-america": (-87, -61, -30, 18),
}

WORLD_SLICES = REGIONS | CONTINENTAL_AREAS

# Caption names that title case would get wrong.
SLICE_TITLES = {
    "britain-and-ireland": "Britain and Ireland",
    "gulf-of-guinea": "Gulf of Guinea",
    "java-and-bali": "Java and Bali",
    "rhine-meuse": "Rhine–Meuse",
}

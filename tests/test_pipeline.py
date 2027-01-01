"""Population accounting checks on small fixtures with known answers."""

from contextlib import redirect_stdout
import gzip
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image
from tifffile import imwrite

from poppyn.cities import find_city
from poppyn.crop import Crop, resolve_crop
from poppyn.population import Bins, Level, Source, lambert_sample_count, level_for_source, read_population
from poppyn.prepare import generate, main as prepare_main
from poppyn.projection import (
    EQUAL_AREA, EQUAL_EARTH, GEOGRAPHIC, LAMBERT_AZIMUTHAL, LambertAzimuthal, authalic_q, equal_earth_parallel,
)
from poppyn.redistribution import _hilbert_tiles, gather, round_marks, settle
from poppyn.render import LAND, MARK, NO_COVERAGE, OUTSIDE, WATER, annotate
from poppyn.sources import COUNTRY_BOUNDARIES


def write_population_tiff(path, counts, nodata="-9999", *, step=0.25, west=12, north=33):
    imwrite(path, counts, tile=(16, 16), metadata=None, extratags=[
        (33550, "d", 3, (step, step, 0), False),
        (33922, "d", 6, (0, 0, 0, west, north, 0), False),
        (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326), False),
        (42113, "s", 0, nodata, False),
    ])
    return Source.from_file(path)


def world(source, projection=GEOGRAPHIC):
    crop, _ = resolve_crop(None, projection, width=None, pixel_size=None)
    return crop.for_source(source)


def lambert(frame):
    return Crop("fixture", "Fixture", LAMBERT_AZIMUTHAL, frame.geographic_bounds, frame)


class PopulationTests(TestCase):
    def test_country_mosaic_shared_cells(self):
        with TemporaryDirectory() as directory:
            first, second = (Path(directory) / name for name in ("first.tif", "second.tif"))
            step = 1 / 1200
            a = np.full((16, 32), -9999, dtype=np.float32)
            b = np.full((16, 32), -9999, dtype=np.float32)
            a[7, 17] = 11.5
            b[7, 9] = 8.25  # The same grid cell as a[7, 17].
            b[8, 10] = 30
            b[9, 11] = 0
            b[7, 20] = 50  # Outside the requested window.
            write_population_tiff(first, a, step=step, west=0, north=0)
            write_population_tiff(second, b, step=step, west=8 * step, north=0)
            source = Source((first, second), (-180, -90, 180, 90), step)
            crop = Crop("fixture", "Fixture", GEOGRAPHIC, (0, -16 / 1200, 24 / 1200, 0))
            population = read_population(source, crop, Level(24, 16, 1))
        counts, land = population.counts, population.land
        np.testing.assert_allclose(counts[7:10, 17:20].diagonal(), (19.75, 30, 0))
        self.assertEqual(population.population, 49.75)
        self.assertAlmostEqual(counts.sum(), population.population)
        self.assertTrue(land[9, 19])
        self.assertFalse(land[9, 18])

    def test_lambert_epsg_reference(self):
        projection = LambertAzimuthal(10, 52, 50_000)
        # EPSG:9820 ETRS-LAEA worked example. GRS 80 and WGS 84 agree to a centimetre here.
        expected_x = 3962799.45 - 4321000
        expected_y = 2999718.85 - 3210000
        x, y = projection.project(5, authalic_q(50))
        self.assertAlmostEqual(x, expected_x, delta=0.01)
        self.assertAlmostEqual(y, expected_y, delta=0.01)
        longitude, latitude = projection.inverse(expected_x, expected_y)
        self.assertAlmostEqual(longitude, 5, places=6)
        self.assertAlmostEqual(latitude, 50, places=6)

    def test_lambert_regional_frame(self):
        projection, width = LambertAzimuthal.for_crop((-11, 49.5, 2.5, 61.2), pixel_size=500)
        left, bottom, right, top = projection.bounds
        self.assertEqual((projection.meridian, projection.latitude), (-4.25, 55.35))
        self.assertEqual(width * 500, right - left)
        self.assertEqual((top - bottom) % 500, 0)
        longitude, latitude = np.meshgrid(np.linspace(-11, 2.5, 33), np.linspace(49.5, 61.2, 73))
        x, y = projection.project(longitude, authalic_q(latitude))
        self.assertTrue(((left <= x) & (x <= right) & (bottom <= y) & (y <= top)).all())

    def test_lambert_dateline(self):
        with TemporaryDirectory() as directory:
            values = np.full((20, 3600), -9999, dtype=np.float32)
            values[9, -2] = 20  # 179.8 to 179.9 E, west of the projection centre.
            values[9, 0] = 30  # 180 to 179.9 W, east of the projection centre.
            values[9, 20] = 100  # Outside the crop.
            source = write_population_tiff(Path(directory) / "population.tif", values, step=0.1, west=-180, north=1)
            population = read_population(source, lambert(LambertAzimuthal(179.9, 0, 50_000)), Level(16, 16, 1))
        grid, land = population.counts, population.land
        self.assertAlmostEqual(population.population, 50)
        self.assertAlmostEqual(grid[:, :8].sum(), 20)
        self.assertAlmostEqual(grid[:, 8:].sum(), 30)
        self.assertEqual(grid[~land].sum(), 0)

    def test_lambert_sampling_spacing(self):
        projection = LambertAzimuthal(0, 52, 50_000)
        longitude_step = math.radians(1 / 1200)
        latitude_edges = authalic_q(np.array([52, 52 - 1 / 1200]))
        coarse, fine = Level(200, 200, 1), Level(400, 400, 1)
        coarse_samples = lambert_sample_count(projection, latitude_edges, longitude_step, coarse)
        fine_samples = lambert_sample_count(projection, latitude_edges, longitude_step, fine)
        self.assertEqual(coarse_samples, 4)
        self.assertGreater(fine_samples, coarse_samples)
        self.assertGreaterEqual(fine_samples * 250 / 16, 93)  # A 3-arc-second cell spans about 93 m north to south.
        self.assertEqual(lambert_sample_count(projection, latitude_edges, longitude_step, Level(4000, 4000, 1)), 8)

    def test_lambert_whole_and_boundary_cells(self):
        with TemporaryDirectory() as directory:
            counts = np.full((16, 16), -9999, dtype=np.float32)
            counts[6, :3] = (8.5, 10, 20)  # West of, centred on and east of x=0.
            counts[0, 2] = 16  # A little over half the cell falls below the north edge.
            counts[0, 15] = 1000  # Entirely east of the crop.
            counts[12, 0] = 0  # A valid cell with no population.
            source = write_population_tiff(Path(directory) / "population.tif", counts,
                                           step=0.001, west=-0.0015, north=0.0095)
            result = read_population(source, lambert(LambertAzimuthal(0, 0, 1000)), Level(4, 4, 1))
        fine = result.counts
        edge_count = fine[0, 2]
        self.assertAlmostEqual(edge_count, 8.7, delta=2)  # Half a 4-sample row's share.
        expected = np.zeros((4, 4))
        expected[0, 2], expected[1, 1], expected[1, 2] = edge_count, 13.5, 25
        np.testing.assert_array_equal(fine, expected)
        self.assertEqual(result.population, 38.5 + edge_count)
        self.assertTrue(result.land[2, 1])

    def test_city_lookup(self):
        london = find_city("London")
        self.assertEqual(london.country, "United Kingdom")
        self.assertEqual(find_city("Londn"), london)
        self.assertEqual(find_city("London, Ontario"), find_city("London, Canada"))
        self.assertEqual(find_city("London, Ontario").country, "Canada")
        self.assertEqual(find_city("Parsi"), find_city("Paris, France"))
        self.assertEqual(find_city("Zurich").name, "Zürich")
        self.assertEqual(find_city("New York").name, "New York City")
        with self.assertRaisesRegex(ValueError, "no city match"):
            find_city("London, Antarctica")

    def test_bin_boundaries(self):
        values = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
        bins = Bins(values.shape, (2, 2))
        # The TIFF boundary does not have to line up with the aggregation grid.
        bins.add(values[:1], np.ones((1, 4), dtype=bool), 0, 0)
        bins.add(values[1:], np.ones((3, 4), dtype=bool), 1, 0)
        np.testing.assert_array_equal(bins.counts, [[14, 22], [46, 54]])
        self.assertEqual(bins.counts.sum(), values.sum())

    def test_uniform_fractional_scale(self):
        values = np.full((7, 5), 6, dtype=np.float32)
        bins = Bins(values.shape, (3, 2))
        # Both chunk boundaries follow source cells shared by adjacent output cells.
        for top, bottom in ((0, 3), (3, 7)):
            for left, right in ((0, 3), (3, 5)):
                chunk = values[top:bottom, left:right]
                bins.add(chunk, np.ones(chunk.shape, dtype=bool), top, left)
        np.testing.assert_allclose(bins.counts, np.full((3, 2), 35), rtol=0, atol=1e-12)
        self.assertAlmostEqual(bins.counts.sum(), values.sum())
        self.assertTrue(bins.land.all())

    def test_centred_source_cell(self):
        values = np.full((5, 5), -9999, dtype=np.float32)
        for population in (0, 40):
            with self.subTest(population=population):
                values[2, 2] = population
                bins = Bins(values.shape, (2, 2))
                bins.add(values, values >= 0, 0, 0)
                np.testing.assert_array_equal(bins.counts, np.full((2, 2), population / 4))
                self.assertTrue(bins.land.all())

    def test_equal_area_regridding(self):
        with TemporaryDirectory() as directory:
            values = np.full((16, 16), -9999, dtype=np.float32)
            values[:, 5] = 0
            values[8, 5] = 400
            source = write_population_tiff(Path(directory) / "population.tif", values)
            crop = world(source, EQUAL_AREA)
            level = level_for_source(source, crop, 16, 200)
            population = read_population(source, crop, level)
            counts, land = population.counts, population.land
            self.assertAlmostEqual(counts.sum(), 400)
            np.testing.assert_array_equal(np.flatnonzero(land.any(axis=0)), [5])
            self.assertTrue(land[:, 5].all())
            np.testing.assert_array_equal(counts.nonzero()[0], [8, 9, 10])

    def test_equal_earth_reference(self):
        # Published WGS 84 example with a central meridian of 90° W.
        latitude = 34 + 3 / 60 + 27.169 / 3600
        longitude_delta = 90 - (117 + 11 / 60 + 48.349 / 3600)
        northing, longitude_scale = equal_earth_parallel(latitude)
        self.assertAlmostEqual(northing, 4_242_849.758, places=2)
        self.assertAlmostEqual(longitude_delta * longitude_scale, -2_390_749.043, places=2)

    def test_lake_shores_and_islands(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_population_tiff(root / "population.tif", np.full((32, 32), 100, dtype=np.float32))
            mask_data = root / "lakes.geojson.gz"
            with gzip.open(mask_data, "wt", encoding="utf-8") as file:
                json.dump({"features": [{"geometry": {"type": "Polygon", "coordinates": [
                    [[14, 27], [18, 27], [18, 31], [14, 31], [14, 27]],
                    [[15.75, 28.75], [15.75, 29.25], [16.25, 29.25], [16.25, 28.75], [15.75, 28.75]],
                ]}}]}, file)
            with patch("poppyn.lakes.LAKES_PATH", mask_data):
                full = read_population(source, world(source), Level(32, 32, 100))
                crop = read_population(source, Crop("fixture", "Fixture", GEOGRAPHIC, (14.5, 28, 17.5, 30)),
                                       Level(12, 8, 100))
                earth = world(source, EQUAL_EARTH)
                report = generate(source, root / "out", earth, level_for_source(source, earth, 32, 100), raw=True)

            counts, land = full.counts, full.land
            # The 16-by-16 lake leaves a 12-by-12 interior. Its island and margin occupy 6 by 6.
            self.assertEqual(full.lake_removed, (12**2 - 6**2) * 100)
            self.assertEqual(full.population - counts.sum(), full.lake_removed)
            self.assertFalse(counts[~land].any())
            self.assertTrue(land[9, 14])  # Shoreline band.
            self.assertTrue(land[13, 13])  # Diagonal neighbour of the island's shoreline.
            self.assertTrue(land[16, 16])  # Island at the junction of four tiles.
            self.assertFalse(land[16, 19])  # Open water immediately beyond the island's band.
            np.testing.assert_array_equal(crop.counts, counts[12:20, 10:22])
            np.testing.assert_array_equal(crop.land, land[12:20, 10:22])
            self.assertAlmostEqual(report["lakePopulationRemovedPeople"], full.lake_removed)

    def test_equal_earth_antimeridian(self):
        with TemporaryDirectory() as directory:
            values = np.full((16, 180), -9999, dtype=np.float32)
            values[0, 179] = 100  # Within the original slice.
            values[0, 0] = 50  # Included across the antimeridian.
            values[0, 1] = 100  # Partially within the projected frame.
            values[0, 5] = 1000  # Beyond the projected frame.
            values[15, 179] = 1000  # Outside the latitude window.
            source = write_population_tiff(Path(directory) / "population.tif", values, step=2, west=-180, north=80)
            crop = Crop("fixture", "Fixture", EQUAL_EARTH, (156, 52, 180, 80)).for_source(source)
            level = level_for_source(source, crop, 12, 100)
            population = read_population(source, crop, level)
            self.assertEqual(population.bounds, (156, 52, 180, 80))
            self.assertGreater(population.population, 150)
            self.assertLess(population.population, 250)
            self.assertAlmostEqual(population.counts.sum(), population.population)
            self.assertFalse(population.counts[~population.land].any())

    def test_file_metadata_and_nodata(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            output = parent / "tiles"
            output.mkdir()
            nodata = np.finfo(np.float32).min
            raw = np.full((4, 5), nodata, dtype=np.float32)
            raw[0, 0], raw[1, 0], raw[2, 4] = 0, 30, 10
            source = write_population_tiff(parent / "population.tif", raw, str(float(nodata)), west=-30, north=-5)
            level = Level(2, 2, 40)
            population = read_population(source, world(source), level)
            counts, land = population.counts, population.land
            self.assertEqual(population.bounds, (-30, -6, -28.75, -5))
            self.assertEqual(population.population, 40)
            np.testing.assert_array_equal(land, [[True, False], [False, True]])
            np.testing.assert_array_equal(counts, [[30, 0], [0, 10]])
            generate(source, output, world(source), level)
            self.assertEqual({path.name for path in output.iterdir()}, {"poppyn-map.png"})
            with Image.open(output / "poppyn-map.png") as image:
                np.testing.assert_array_equal(image, [[2, 0], [0, 1]])

    def test_named_slice_across_tile_edges(self):
        with TemporaryDirectory() as directory:
            raw = np.full((18, 20), 1000, dtype=np.float32)
            raw[14:18, 14:19] = np.arange(1, 21).reshape(4, 5)
            raw[15, 15] = -9999
            source = write_population_tiff(Path(directory) / "population.tif", raw)
            with patch.dict("poppyn.crop.WORLD_SLICES", {"fixture": (15.55, 28.51, 16.74, 29.45)}):
                crop, _ = resolve_crop("fixture", GEOGRAPHIC, width=2, pixel_size=None)
            population = read_population(source, crop, Level(2, 2, 50))
            counts, land = population.counts, population.land
            self.assertEqual(population.bounds, (15.5, 28.5, 16.75, 29.5))
            self.assertEqual(population.window, (14, 18, 14, 19))
            self.assertEqual(population.population, 203)
            np.testing.assert_array_equal(counts, [[14.5, 33.5], [71.5, 83.5]])
            self.assertTrue(land.all())


def run_cli(root, *arguments):
    """Run the command line in-process from `root` so tests can patch module state."""
    previous = os.getcwd()
    os.chdir(root)
    try:
        with patch.object(sys, "argv", ["generate", *arguments]), redirect_stdout(io.StringIO()):
            prepare_main()
    finally:
        os.chdir(previous)


def run_script(root, *arguments):
    script = Path(__file__).resolve().parents[1] / "run_all.py"
    return subprocess.run([sys.executable, "-B", str(script), *arguments], cwd=root, capture_output=True, text=True)


def write_country_bounds(root, regions):
    """Write simple boxes for the countries that intersect the test crops."""
    features = []
    for code, (west, south, east, north) in regions.items():
        ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
        features.append({"type": "Feature", "properties": {"ISO_A3": code},
                         "geometry": {"type": "Polygon", "coordinates": [ring]}})
    path = root / COUNTRY_BOUNDARIES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    return path


def box(left, bottom, right, top):
    return [[left, bottom], [right, bottom], [right, top], [left, top], [left, bottom]]


def pixels(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class CommandLineTests(TestCase):
    def test_missing_file_instructions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            result = run_script(root, "--slice", "Buenos Aires", "--resolution", "100m", "--width", "32", "--pop-target", "1")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_map_units.geojson", result.stderr)
            self.assertEqual(list(root.iterdir()), [])

            boundaries = write_country_bounds(root, {"ARG": (-59, -35, -58.1, -34), "URY": (-58, -34.5, -57, -33),
                                                     "GBR": (-3, 50, 2, 53), "CAN": (-83, 42, -79, 45)})
            for options, urls in (
                (["--slice", "Buenos Aires", "--resolution", "100m"],
                 ["/ARG/v1/100m/constrained/arg_pop_2025_CN_100m", "/URY/v1/100m/constrained/ury_pop_2025_CN_100m"]),
                (["--slice", "Londn", "--resolution", "100m"], ["/GBR/v1/100m/constrained/gbr_pop_2025_CN_100m"]),
                (["--slice", "London, Ontario", "--resolution", "100m"], ["/CAN/v1/100m/constrained/can_pop_2025_CN_100m"]),
                (["--slice", "London"], ["/0_Mosaicked/v1/1km/constrained/global_pop_2025_CN_1km"]),
            ):
                with self.subTest(options=options):
                    result = run_script(root, *options, "--width", "29", "--pop-target", "1")
                    self.assertEqual(result.returncode, 1, result.stderr)
                    for url in urls:
                        self.assertIn(url, result.stderr)
            self.assertEqual(list(boundaries.parent.iterdir()), [boundaries])

            source = root / "population.tif"
            write_population_tiff(source, np.ones((16, 16), dtype=np.float32), step=1 / 1200, west=-0.13, north=51.52)
            rivers = Path("river masks/River's banks.geojson.gz")
            result = run_script(root, str(source), "--slice", "London", "--projection", "lambert-azimuthal",
                                "--rivers", str(rivers), "--raw", "--width", "8", "--pop-target", "1")
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(str(rivers), result.stderr)
            self.assertIn("postpass", result.stderr)
            self.assertIn("ST_MakeEnvelope", result.stderr)

    def test_two_country_lambert_city(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = write_country_bounds(root, {"ARG": (-59, -35, -58.1, -34), "URY": (-58, -34.5, -57, -33)}).parent
            paths = [raw / f"{code}_pop_2025_CN_100m_R2025A_v1.tif" for code in ("arg", "ury")]
            for path, west, north, count in zip(paths, (-58.38, -57.88), (-34.61, -34.46), (2, 3)):
                write_population_tiff(path, np.full((16, 16), count, dtype=np.float32),
                                      step=1 / 1200, west=west, north=north)
            result = run_script(root, "--slice", "Buenos Aires", "--resolution", "100m", "--projection",
                                "lambert-azimuthal", "--raw", "--width", "32", "--pop-target", "1",
                                "--report", "report.json")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["sourceFiles"], [path.name for path in paths])
            left, bottom, right, top = report["projectedBounds"]
            self.assertEqual((right - left, top - bottom), (100_000, 100_000))
            self.assertEqual(report["width"], report["height"])
            city = find_city("Buenos Aires")
            self.assertAlmostEqual(report["centreLatitude"], city.latitude, places=2)
            self.assertAlmostEqual(report["centralMeridian"], city.longitude, places=2)
            self.assertAlmostEqual(report["aggregatedPopulation"], 1280)
            self.assertEqual(pixels(root / "data/output/v4/raw_buenos-aires_32_1_lambert-azimuthal_100m"
                                    / "poppyn-map.png").size, (32, 32))

    def test_named_region_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data/raw/global_pop_2025_CN_1km_R2025A_v1.tif"
            source.parent.mkdir(parents=True)
            write_population_tiff(source, np.ones((64, 128), dtype=np.float32))
            options = ("--slice", "test-region", "--width", "9", "--pop-target", "100")
            output = root / "data/output/v4"
            with patch.dict("poppyn.statics.WORLD_SLICES", {"test-region": (12.25, 31.25, 14.5, 32.75)}):
                run_cli(root, *options, "--cpu")
                plain = (output / "test-region_9_100/poppyn-map.png").read_bytes()
                run_cli(root, *options, "--raw")
                run_cli(root, "--width", "128", "--pop-target", "100", "--raw", "--annotated")
            self.assertEqual(pixels(output / "test-region_9_100/poppyn-map.png").size, (9, 6))
            self.assertEqual((output / "test-region_9_100/poppyn-map.png").read_bytes(), plain)
            self.assertTrue((output / "raw_test-region_9_100/poppyn-map.png").is_file())
            self.assertEqual(pixels(output / "raw_world_128_100_annotated/poppyn-map.png").width, 128)


class OutputTests(TestCase):
    def test_inland_nodata_colours(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.full((16, 16), -9999, dtype=np.float32)
            values[4, 4], values[8, 4], values[8, 8] = 100, 0, 50
            source = write_population_tiff(root / "population.tif", values, step=1, west=-8, north=8)
            land_path, lake_path = (root / f"{name}.geojson.gz" for name in ("land", "lake"))
            for path, extent in ((land_path, 6), (lake_path, 3)):
                with gzip.open(path, "wt", encoding="utf-8") as file:
                    json.dump({"features": [{"geometry": {"type": "Polygon", "coordinates": [
                        box(-extent, -extent, extent, extent)]}}]}, file)
            with patch("poppyn.basemap.LAND_PATH", land_path), patch("poppyn.lakes.LAKES_PATH", lake_path):
                for projection in (GEOGRAPHIC, EQUAL_AREA, EQUAL_EARTH):
                    crop = world(source, projection)
                    level = level_for_source(source, crop, 16, 100)
                    for raw in (False, True):
                        with self.subTest(projection=projection, raw=raw):
                            output = root / f"{projection}-{raw}"
                            report = generate(source, output, crop, level, raw=raw, colour_nodata=True)
                            self.assertAlmostEqual(report["lakePopulationRemovedPeople"], 50)
                            self.assertAlmostEqual(report["aggregatedPopulation"], 100)
                            colours = pixels(output / "poppyn-map.png")
                            middle = colours.height // 2
                            self.assertEqual(colours.getpixel((0, middle)), WATER)  # Sea.
                            self.assertEqual(colours.getpixel((2, middle)), NO_COVERAGE)  # Inland NoData.
                            self.assertEqual(colours.getpixel((8, middle)), WATER)  # Lake.
                            if projection == GEOGRAPHIC:
                                self.assertEqual(colours.getpixel((4, middle)), LAND)  # Valid zero.
                            if not raw:
                                bright = np.all(np.asarray(colours) == MARK, axis=-1)
                                self.assertEqual(bright.sum(), 1)
                            generate(source, output, crop, level, raw=raw)
                            self.assertEqual(pixels(output / "poppyn-map.png").getpixel((2, middle)), LAND)

    def test_river_banks_and_island(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "population.tif"
            rivers = root / "rivers.geojson"
            step = 1 / 1200
            west, north = 12, 33
            values = np.zeros((16, 16), dtype=np.float32)
            values[7, 7] = 10  # In the river.
            values[8, 7] = 20  # On the island.
            values[9, 8] = 30  # Just outside the river.
            source = write_population_tiff(path, values, step=step, west=west, north=north)

            def ring(*cells):
                return [[west + x * step, north - y * step] for x, y in cells]

            rivers.write_text(json.dumps({"type": "FeatureCollection", "features": [{
                "type": "Feature", "geometry": {"type": "Polygon", "coordinates": [
                    ring((6.8, 2), (8.2, 2), (8.2, 14), (6.8, 14), (6.8, 2)),
                    ring((6.9, 8), (8.1, 8), (8.1, 9), (6.9, 9), (6.9, 8)),
                ]},
            }]}), encoding="utf-8")
            level = Level(16, 16, 100)
            options = dict(cache_dir=root / "cache", raw=True, colour_nodata=True)
            baseline = generate(source, root / "baseline", world(source), level, **options)
            self.assertEqual(baseline["aggregatedPopulation"], 60)
            masked = generate(source, root / "masked", world(source), level, rivers=rivers, **options)
            self.assertEqual(masked["riverPopulationRemovedPeople"], 10)
            self.assertEqual(masked["aggregatedPopulation"], 50)
            with patch("poppyn.prepare.read_population", side_effect=AssertionError("re-read source")):
                reused = generate(source, root / "masked", world(source), level, rivers=rivers, **options)
            self.assertEqual(reused["riverPopulationRemovedPeople"], 10)
            with Image.open(root / "masked/poppyn-map.png") as image:
                self.assertIn("OpenStreetMap contributors", image.info["Attribution"])
            colours = pixels(root / "masked/poppyn-map.png")
            self.assertEqual(colours.getpixel((7, 7)), WATER)
            self.assertEqual(colours.getpixel((7, 8)), pixels(root / "baseline/poppyn-map.png").getpixel((7, 8)))
            self.assertEqual(colours.getpixel((8, 7)), LAND)

            # Both coarse pixels contain a valid bank cell and are centred in the river.
            values.fill(0)
            values[6, 6], values[10, 6] = 10, 100
            source = write_population_tiff(path, values, step=step, west=west, north=north)
            coarse = generate(source, root / "mixed", world(source), Level(8, 8, 100), rivers=rivers,
                              colour_nodata=True)
            self.assertEqual((coarse["aggregatedPopulation"], coarse["marks"]), (110, 1))
            colours = pixels(root / "mixed/poppyn-map.png")
            self.assertEqual(colours.getpixel((3, 3)), WATER)
            self.assertEqual(colours.getpixel((3, 5)), MARK)
            self.assertEqual(colours.getpixel((4, 3)), LAND)

    def test_equal_earth_outside_versus_water(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_population_tiff(root / "world.tif", np.ones((24, 72), dtype=np.float32),
                                           step=5, west=-180, north=60)
            crop = world(source, EQUAL_EARTH)
            level = level_for_source(source, crop, 48, 100)
            for raw in (False, True):
                with self.subTest(raw=raw):
                    report = generate(source, root / str(raw), crop, level, raw=raw)
                    self.assertAlmostEqual(report["aggregatedPopulation"], 1728)
                    self.assertEqual(report["centralMeridian"], 0)
                    colours = pixels(root / str(raw) / "poppyn-map.png")
                    self.assertEqual(colours.getpixel((0, 0)), OUTSIDE)
                    self.assertEqual(colours.getpixel((colours.width // 2, 0)), WATER)

    def test_raw_heatmap_colours(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_population_tiff(root / "population.tif",
                                           np.array([[0, 1, 5], [-9999, 10, 100]], dtype=np.float32),
                                           west=-30, north=-5)
            with patch("poppyn.prepare.settle", side_effect=AssertionError("raw export ran the solver")):
                report = generate(source, root / "raw", world(source), Level(3, 2, 50), raw=True)
            self.assertEqual(report["maxPeoplePerPixel"], 100)
            with Image.open(root / "raw/poppyn-map.png") as image:
                pixel_values = np.asarray(image)
            self.assertEqual(pixel_values[1, 0], 0)
            self.assertEqual(pixel_values[1, 2], 255)
            self.assertEqual(np.unique(pixel_values).size, 6)

    def test_annotation_translucency(self):
        captions = ("World population", "One bright pixel per 62,500 people",
                    ["Dense areas spread out and sparse populations share a pixel."], (-180, -72, 180, 84))
        darker = annotate(Image.new("RGB", (480, 208), (0, 0, 0)), *captions)
        lighter = annotate(Image.new("RGB", (480, 208), (80, 80, 80)), *captions)
        title = np.asarray(darker, dtype=int)[:50, :, 0]
        strongest_ink = title == title.max()
        self.assertGreater(title.max(), 0)
        # Even in the solid parts of the lettering, some background must show through.
        light_title = np.asarray(lighter, dtype=int)[:50, :, 0]
        self.assertTrue((light_title[strongest_ink] > title[strongest_ink]).all())
        self.assertTrue((light_title[strongest_ink] - title[strongest_ink] < 80).all())
        self.assertEqual(lighter.getpixel((240, 104)), (80, 80, 80))

    def test_cache_reuse_and_invalidation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "tiles"
            level = Level(2, 2, 20)
            options = {"cache_dir": root / "cache"}
            source = write_population_tiff(root / "population.tif", np.full((2, 2), 5, dtype=np.float32))
            crop = world(source)
            generate(source, output, crop, level, **options)
            original = (output / "poppyn-map.png").read_bytes()
            with patch("poppyn.prepare.read_population", side_effect=AssertionError("re-read source")), \
                    patch("poppyn.prepare.settle", side_effect=AssertionError("repeated settlement")):
                generate(source, output, crop, level, **options)
            generate(source, output, crop, level, force_rerun=True, **options)
            self.assertEqual((output / "poppyn-map.png").read_bytes(), original)
            write_population_tiff(root / "population.tif", np.full((2, 2), 10, dtype=np.float32))
            report = generate(source, output, crop, level, **options)
            self.assertEqual(report["marks"], 2)
            self.assertNotEqual((output / "poppyn-map.png").read_bytes(), original)


class RedistributionTests(TestCase):
    def test_gather_reflection(self):
        start = np.array([[4.0, 0], [-1, 0]])
        expected = np.array([[3.25, 0.75], [-1, 0]])
        result = gather(start)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result[result >= 0].sum(), start[start >= 0].sum())

    def test_gather_longitude_wrap(self):
        start = np.array([[3.0, 0, 0]])
        np.testing.assert_array_equal(gather(start), [[2.5, 0.5, 0]])
        np.testing.assert_array_equal(gather(start, wrap_x=True), [[2, 0.5, 0.5]])

    def test_settlement_capacity_errors(self):
        counts = np.array([[0.0, 0, 3]])
        land = np.array([[True, False, True]])
        with self.assertRaisesRegex(ValueError, "eligible cells cannot represent"):
            settle(counts, land, 1)
        counts[0, 2] = 1.75
        with self.assertRaisesRegex(ValueError, "stalled.*overfull land component"):
            settle(counts, land, 1)

    def test_settlement_pass_limit(self):
        counts = np.zeros((1, 12))
        counts[0, 6] = 5
        land = np.ones(counts.shape, dtype=bool)
        progress = []
        with self.assertRaisesRegex(ValueError, "requested limit of 3 rounds"):
            settle(counts, land, 1, batch_passes=2, max_passes=3,
                   progress=lambda passes, overflow, drift: progress.append((passes, overflow)))
        self.assertEqual(progress[-1][0], 3)
        self.assertLess(progress[-1][1], progress[0][1])

        result = settle(counts, land, 1, batch_passes=2)
        self.assertGreater(result.passes, 3)
        self.assertEqual(round_marks(result.grid, land, 5).sum(), 5)

    def test_spike_blob(self):
        grids = []
        for row, col in ((14, 16), (18, 19)):
            counts = np.zeros((35, 37))
            counts[row, col] = 50
            land = np.ones_like(counts, dtype=bool)
            result = settle(counts, land, 1, batch_passes=128, max_passes=512)
            self.assertLess(abs(result.mass_drift), 1e-9)
            marks = round_marks(result.grid, land, 50)
            self.assertEqual(marks.sum(), 50)
            neighbourhoods = np.lib.stride_tricks.sliding_window_view(marks, (3, 3))
            self.assertFalse(((neighbourhoods.sum(axis=(2, 3)) == 8) & ~marks[1:-1, 1:-1]).any())
            grids.append(result.grid[row - 8:row + 9, col - 8:col + 9])
        np.testing.assert_allclose(*grids, rtol=0, atol=1e-10)

    def test_rounding_budget_and_local_bounds(self):
        rng = np.random.default_rng(41)
        counts = rng.random((19, 13))
        counts[2, 3] = 1
        counts[3, 2] = 0
        land = np.ones_like(counts, dtype=bool)
        land[2, 2] = False
        counts[~land] = 0
        budget = math.floor(counts.sum() + 0.5)
        marks = round_marks(counts, land, budget)
        np.testing.assert_array_equal(marks, round_marks(counts, land, budget))
        self.assertEqual(marks.sum(), budget)
        self.assertTrue(marks[2, 3])
        self.assertFalse(marks[3, 2])
        self.assertFalse(marks[2, 2])
        height, width = counts.shape
        for size in (2, 4, 8, 16, 32):
            for y in range(0, height, size):
                for x in range(0, width, size):
                    window = np.s_[y:y + size, x:x + size]
                    population = counts[window].sum()
                    self.assertIn(marks[window].sum(), (math.floor(population), math.ceil(population)))

    def test_hilbert_path(self):
        for height, width in ((32, 32), (137, 259)):
            path = np.array([(row, col) for row, col, *_ in _hilbert_tiles(height, width, 1)])
            indices = np.ravel_multi_index(path.T, (height, width))
            np.testing.assert_array_equal(np.sort(indices), np.arange(height * width))
            if height == width:
                np.testing.assert_array_equal(np.abs(np.diff(path, axis=0)).sum(axis=1), 1)

    def test_rounding_prefix_error(self):
        y, x = np.ogrid[:137, :259]
        counts = ((3 * x + 5 * y) % 17) / 16
        land = (x + 2 * y) % 11 != 0
        counts[~land] = 0
        counts[0, 0] = 0.125
        land[0, 0] = True
        path = np.array([(row, col) for row, col, *_ in _hilbert_tiles(*counts.shape, 1)]).T
        cells = tuple(path)
        population = counts[cells].cumsum()
        for budget in (math.floor(population[-1]), math.ceil(population[-1])):
            marks = round_marks(counts.astype(np.float32), land, budget)
            self.assertEqual(marks.sum(), budget)
            self.assertFalse(marks[counts == 0].any())
            self.assertTrue(marks[counts == 1].all())
            prefix_error = np.r_[0, marks[cells].cumsum() - population]
            # An interval's error is the difference between any two prefix errors.
            self.assertLess(np.ptp(prefix_error), 1)


if __name__ == "__main__":
    main()

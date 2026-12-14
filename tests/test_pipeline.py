"""Population accounting checks on small fixtures with known answers."""

from concurrent.futures import ThreadPoolExecutor
from fcntl import LOCK_NB, flock
import gzip
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, main_thread, current_thread
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from PIL import Image
from tifffile import imwrite

from poppyn.cities import find_city
from poppyn.output import catalogue_stage
from poppyn.population import Bins, Level, WorldPopMosaic, lambert_sample_count, levels_for_source, read_population
from poppyn.prepare import generate
from poppyn.projection import EQUAL_AREA, EQUAL_EARTH, GEOGRAPHIC, LambertAzimuthal, authalic_q, equal_earth_parallel
from poppyn.redistribution import _hilbert_tiles, gather, round_marks, settle
from poppyn.render import LAND, MARK, NO_COVERAGE, OUTSIDE, WATER, annotate, binary_image, write_tiles
from poppyn.sources import COUNTRY_BOUNDARIES


def write_population_tiff(path, counts, nodata="-9999", *, step=0.25, west=12, north=33):
    imwrite(path, counts, tile=(16, 16), metadata=None, extratags=[
        (33550, "d", 3, (step, step, 0), False),
        (33922, "d", 6, (0, 0, 0, west, north, 0), False),
        (34735, "H", 16, (1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326), False),
        (42113, "s", 0, nodata, False),
    ])


class PopulationTests(TestCase):
    def test_country_mosaic_preserves_populations_and_valid_zero_at_shared_cells(self):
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
            population = read_population(WorldPopMosaic((first, second)), [Level(24, 16, 1)],
                                         slice_name="fixture", slice_window=(108000, 108016, 216000, 216024))
        counts, land = population.grids[0]
        np.testing.assert_allclose(counts[7:10, 17:20].diagonal(), (19.75, 30, 0))
        self.assertEqual(population.population, 49.75)
        self.assertAlmostEqual(counts.sum(), population.population)
        self.assertTrue(land[9, 19])
        self.assertFalse(land[9, 18])

    def test_lambert_azimuthal_matches_epsg_reference(self):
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

    def test_lambert_regional_frame_contains_the_crop_at_the_requested_cell_size(self):
        projection, width = LambertAzimuthal.for_crop((-11, 49.5, 2.5, 61.2), pixel_size=500)
        left, bottom, right, top = projection.bounds
        self.assertEqual((projection.meridian, projection.latitude), (-4.25, 55.35))
        self.assertEqual(width * 500, right - left)
        self.assertEqual((top - bottom) % 500, 0)
        self.assertGreater(top - bottom, right - left)
        longitude, latitude = np.meshgrid(np.linspace(-11, 2.5, 33), np.linspace(49.5, 61.2, 73))
        x, y = projection.project(longitude, authalic_q(latitude))
        self.assertTrue(((left <= x) & (x <= right) & (bottom <= y) & (y <= top)).all())

    def test_lambert_city_crop_preserves_population_on_both_sides_of_dateline(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "population.tif"
            values = np.full((20, 3600), -9999, dtype=np.float32)
            values[9, -2] = 20  # 179.8 to 179.9 E, west of the projection centre.
            values[9, 0] = 30  # 180 to 179.9 W, east of the projection centre.
            values[9, 20] = 100  # Outside the crop.
            write_population_tiff(source, values, step=0.1, west=-180, north=1)
            population = read_population(source, [Level(16, 16, 1)], azimuthal=LambertAzimuthal(179.9, 0, 50_000))
        grid, land = population.grids[0]
        self.assertAlmostEqual(population.population, 50)
        self.assertAlmostEqual(grid[:, :8].sum(), 20)
        self.assertAlmostEqual(grid[:, 8:].sum(), 30)
        self.assertEqual(grid[~land].sum(), 0)

    def test_lambert_sampling_uses_finer_spacing_as_output_pixels_get_smaller(self):
        projection = LambertAzimuthal(0, 52, 50_000)
        longitude_step = math.radians(1 / 1200)
        latitude_edges = authalic_q(np.array([52, 52 - 1 / 1200]))
        coarse, fine = Level(200, 200, 1), Level(1000, 1000, 1)
        coarse_samples = lambert_sample_count(projection, latitude_edges, longitude_step, [coarse])
        fine_samples = lambert_sample_count(projection, latitude_edges, longitude_step, [fine])
        both_samples = lambert_sample_count(projection, latitude_edges, longitude_step, [coarse, fine])
        self.assertEqual(coarse_samples, 4)
        self.assertGreater(fine_samples, coarse_samples)
        self.assertGreaterEqual(fine_samples * 100 / 16, 93)  # A 3-arc-second cell spans about 93 m north to south.
        self.assertEqual(fine_samples % 2, 0)
        self.assertEqual(both_samples, fine_samples)

    def test_lambert_aggregation_handles_whole_cells_and_both_kinds_of_boundary(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "population.tif"
            counts = np.full((16, 16), -9999, dtype=np.float32)
            counts[6, :3] = (8.5, 10, 20)  # West of, centred on and east of x=0.
            counts[0, 2] = 16  # A little over half the cell falls below the north edge.
            counts[0, 15] = 1000  # Entirely east of the crop.
            counts[12, 0] = 0  # A valid cell with no population.
            write_population_tiff(source, counts, step=0.001, west=-0.0015, north=0.0095)
            levels = [Level(2, 2, 1), Level(4, 4, 1)]
            result = read_population(source, levels, azimuthal=LambertAzimuthal(0, 0, 1000))
        coarse, _ = result.grids[0]
        fine, covered = result.grids[1]
        edge_count = fine[0, 2]
        self.assertAlmostEqual(edge_count, 8.7, delta=2)  # Half a 4-sample row's share.
        np.testing.assert_array_equal(coarse, [[13.5, 25 + edge_count], [0, 0]])
        expected = np.zeros((4, 4))
        expected[0, 2], expected[1, 1], expected[1, 2] = edge_count, 13.5, 25
        np.testing.assert_array_equal(fine, expected)
        self.assertEqual(result.population, 38.5 + edge_count)
        self.assertTrue(covered[2, 1])

    def test_city_lookup_distinguishes_namesakes_and_accepts_spelling_variants(self):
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

    def test_bin_boundaries_and_split_source(self):
        values = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
        bins = Bins(values.shape, (2, 2))
        # The TIFF boundary does not have to line up with the aggregation grid.
        bins.add(values[:1], np.ones((1, 4), dtype=bool), 0, 0)
        bins.add(values[1:], np.ones((3, 4), dtype=bool), 1, 0)
        np.testing.assert_array_equal(bins.counts, [[14, 22], [46, 54]])
        self.assertEqual(bins.counts.sum(), values.sum())

    def test_uniform_population_stays_uniform_at_fractional_scale(self):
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

    def test_centred_source_cell_shares_equally_across_four_output_cells(self):
        values = np.full((5, 5), -9999, dtype=np.float32)
        for population in (0, 40):
            with self.subTest(population=population):
                values[2, 2] = population
                bins = Bins(values.shape, (2, 2))
                bins.add(values, values >= 0, 0, 0)
                np.testing.assert_array_equal(bins.counts, np.full((2, 2), population / 4))
                self.assertTrue(bins.land.all())

    def test_equal_area_regridding_preserves_population_and_nodata(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "population.tif"
            values = np.full((16, 16), -9999, dtype=np.float32)
            values[:, 5] = 0
            values[8, 5] = 400
            write_population_tiff(source, values)
            levels = levels_for_source(source, 16, 200, slice_name="world", slice_window=None,
                                       projection="equal-area")
            counts, land = read_population(source, levels, projection="equal-area").grids[0]
            self.assertEqual(counts.shape, (18, 16))
            self.assertAlmostEqual(counts.sum(), 400)
            np.testing.assert_array_equal(np.flatnonzero(land.any(axis=0)), [5])
            self.assertTrue(land[:, 5].all())
            rows, columns = counts.nonzero()
            np.testing.assert_array_equal(rows, [8, 9, 10])
            np.testing.assert_array_equal(columns, [5, 5, 5])

    def test_equal_earth_matches_authors_reference_coordinates(self):
        # Published WGS 84 example with a central meridian of 90° W.
        latitude = 34 + 3 / 60 + 27.169 / 3600
        longitude_delta = 90 - (117 + 11 / 60 + 48.349 / 3600)
        northing, longitude_scale = equal_earth_parallel(latitude)
        self.assertAlmostEqual(northing, 4_242_849.758, places=2)
        self.assertAlmostEqual(longitude_delta * longitude_scale, -2_390_749.043, places=2)

    def test_lake_mask_keeps_shores_and_islands_across_source_tile_and_crop_edges(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            write_population_tiff(source, np.full((32, 32), 100, dtype=np.float32))
            mask_data = root / "lakes.geojson.gz"
            with gzip.open(mask_data, "wt", encoding="utf-8") as file:
                json.dump({"features": [{"geometry": {"type": "Polygon", "coordinates": [
                    [[14, 27], [18, 27], [18, 31], [14, 31], [14, 27]],
                    [[15.75, 28.75], [15.75, 29.25], [16.25, 29.25], [16.25, 28.75], [15.75, 28.75]],
                ]}}]}, file)
            with patch("poppyn.lakes.LAKES_PATH", mask_data):
                full = read_population(source, [Level(32, 32, 100)])
                crop = read_population(source, [Level(12, 8, 100)], slice_name="fixture",
                                       slice_window=(12, 20, 10, 22))
                levels = levels_for_source(source, 32, 100, slice_name="world", slice_window=None,
                                           projection=EQUAL_EARTH)
                report = generate(source, root / "out", levels, projection=EQUAL_EARTH, raw=True,
                                  cache_dir=root / "cache")
                cached = generate(source, root / "out", levels, projection=EQUAL_EARTH, raw=True,
                                  cache_dir=root / "cache")

            counts, land = full.grids[0]
            # The 16-by-16 lake leaves a 12-by-12 interior. Its island and margin occupy 6 by 6.
            self.assertEqual(full.lake_removed, (12**2 - 6**2) * 100)
            self.assertEqual(full.population - counts.sum(), full.lake_removed)
            self.assertFalse(counts[~land].any())
            self.assertTrue(land[9, 14])  # Shoreline band.
            self.assertTrue(land[13, 13])  # Diagonal neighbour of the island's shoreline.
            self.assertTrue(land[16, 16])  # Island at the junction of four tiles.
            self.assertFalse(land[16, 19])  # Open water immediately beyond the island's band.
            np.testing.assert_array_equal(crop.grids[0][0], counts[12:20, 10:22])
            np.testing.assert_array_equal(crop.grids[0][1], land[12:20, 10:22])
            self.assertAlmostEqual(report["lakePopulationRemovedPeople"], full.lake_removed)
            self.assertAlmostEqual(report["levels"][0]["aggregatedPopulation"], counts.sum())
            self.assertEqual(cached["lakePopulationRemovedPeople"], report["lakePopulationRemovedPeople"])

    def test_equal_earth_slice_includes_extra_population_across_antimeridian(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "population.tif"
            values = np.full((16, 180), -9999, dtype=np.float32)
            values[0, 179] = 100  # Within the original slice.
            values[0, 0] = 50  # Included across the antimeridian.
            values[0, 1] = 100  # Partially within the projected frame.
            values[0, 5] = 1000  # Beyond the projected frame.
            values[15, 179] = 1000  # Outside the latitude window.
            write_population_tiff(source, values, step=2, west=-180, north=80)
            options = {"slice_name": "fixture", "slice_window": (0, 14, 168, 180), "projection": EQUAL_EARTH}
            levels = levels_for_source(source, 12, 100, tile_width=5, **options)
            population = read_population(source, levels, **options)
            self.assertEqual(population.bounds, (156, 52, 180, 80))
            self.assertGreater(population.population, 150)
            self.assertLess(population.population, 250)
            for counts, land in population.grids:
                self.assertAlmostEqual(counts.sum(), population.population)
                self.assertFalse(counts[~land].any())

    def test_file_metadata_nodata_and_publish(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            source = parent / "population.tif"
            output = parent / "tiles"
            output.mkdir()
            nodata = np.finfo(np.float32).min
            raw = np.full((4, 5), nodata, dtype=np.float32)
            raw[0, 0], raw[1, 0], raw[2, 4] = 0, 30, 10
            write_population_tiff(source, raw, str(float(nodata)), west=-30, north=-5)
            level = Level(2, 2, 40)
            population = read_population(source, [level])
            counts, land = population.grids[0]
            self.assertEqual(population.bounds, (-30, -6, -28.75, -5))
            self.assertEqual(population.population, 40)
            np.testing.assert_array_equal(land, [[True, False], [False, True]])
            np.testing.assert_array_equal(counts, [[30, 0], [0, 10]])
            generate(source, output, [level])
            self.assertEqual({path.name for path in output.iterdir()}, {"poppyn-map.png"})
            with Image.open(output / "poppyn-map.png") as image:
                np.testing.assert_array_equal(image, [[2, 0], [0, 1]])

    def test_named_slice_crosses_tiff_tile_edges(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "population.tif"
            raw = np.full((18, 20), 1000, dtype=np.float32)
            raw[14:18, 14:19] = np.arange(1, 21).reshape(4, 5)
            raw[15, 15] = -9999
            write_population_tiff(source, raw)
            with patch.dict("poppyn.population.WORLD_SLICES", {"fixture": (15.55, 28.51, 16.74, 29.45)}):
                population = read_population(source, [Level(2, 2, 50)], slice_name="fixture")
            counts, land = population.grids[0]
            self.assertEqual(population.bounds, (15.5, 28.5, 16.75, 29.5))
            self.assertEqual(population.window, (14, 18, 14, 19))
            self.assertEqual(population.population, 203)
            np.testing.assert_array_equal(counts, [[14.5, 33.5], [71.5, 83.5]])
            self.assertTrue(land.all())

    def test_png_edge_tile_dimensions(self):
        level = Level(513, 515, 1)
        land = np.zeros((level.height, level.width), dtype=bool)
        marks = np.zeros_like(land)
        land[-1, -1] = marks[-1, -1] = True
        with TemporaryDirectory() as directory:
            output = Path(directory)
            count, _ = write_tiles(output / "0", binary_image(land, marks), tile_width=512, bits=2)
            self.assertEqual(count, 4)
            with Image.open(output / "0/1/1.png") as image:
                self.assertEqual(image.size, (1, 3))
                self.assertEqual(image.getpixel((0, 2)), 2)


def write_country_bounds(root, regions):
    """Write simple boxes for the countries that intersect the test crops."""
    features = []
    for code, (west, south, east, north) in regions.items():
        ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
        features.append({
            "type": "Feature",
            "properties": {"ISO_A3": code},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    path = root / COUNTRY_BOUNDARIES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    return path


class OutputTests(TestCase):
    def test_cli_prints_download_instructions_for_missing_worldpop_sources(self):
        script = Path(__file__).resolve().parents[1] / "run_all.py"
        command = [sys.executable, "-B", str(script), "--width", "29", "--pop-target", "1"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            boundaries = write_country_bounds(root, {"GBR": (-3, 50, 2, 53), "CAN": (-83, 42, -79, 45)})
            for options, folder, filename in (
                (["--slice", "Londn", "--resolution", "100m"], "GBR/v1/100m",
                 "gbr_pop_2025_CN_100m_R2025A_v1.tif"),
                (["--slice", "London, Ontario", "--resolution", "100m"], "CAN/v1/100m",
                 "can_pop_2025_CN_100m_R2025A_v1.tif"),
                (["--slice", "London"], "0_Mosaicked/v1/1km", "global_pop_2025_CN_1km_R2025A_v1.tif"),
            ):
                with self.subTest(options=options):
                    result = subprocess.run([*command, *options], cwd=directory, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("mkdir -p data/raw", result.stderr)
                    self.assertIn(f"--output data/raw/{filename}.part", result.stderr)
                    self.assertIn(f"/2025/{folder}/constrained/{filename}", result.stderr)
                    self.assertIn(f"mv data/raw/{filename}.part data/raw/{filename}", result.stderr)
                    self.assertEqual(list(boundaries.parent.iterdir()), [boundaries])

    def test_cli_requires_and_reads_both_countries_for_buenos_aires(self):
        script = Path(__file__).resolve().parents[1] / "run_all.py"
        command = [sys.executable, "-B", str(script), "--slice", "Buenos Aires", "--resolution", "100m",
                   "--projection", "lambert-azimuthal", "--raw", "--width", "32", "--pop-target", "1",
                   "--report", "report.json"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            result = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_map_units.geojson", result.stderr)
            self.assertIn(f"mv {COUNTRY_BOUNDARIES}.part {COUNTRY_BOUNDARIES}", result.stderr)
            self.assertEqual(list(root.iterdir()), [])

            boundaries = write_country_bounds(root, {"ARG": (-59, -35, -58.1, -34),
                                                     "URY": (-58, -34.5, -57, -33)})
            result = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            for code in ("ARG", "URY"):
                self.assertIn(f"/{code}/v1/100m/constrained/", result.stderr)

            raw = boundaries.parent
            paths = [raw / f"{code}_pop_2025_CN_100m_R2025A_v1.tif" for code in ("arg", "ury")]
            for path, west, north, count in zip(paths, (-58.38, -57.88), (-34.61, -34.46), (2, 3)):
                write_population_tiff(path, np.full((16, 16), count, dtype=np.float32),
                                      step=1 / 1200, west=west, north=north)
                if path == paths[0]:
                    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("/URY/v1/100m/constrained/", result.stderr)
                    self.assertNotIn("/ARG/v1/100m/constrained/", result.stderr)
            result = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["sourceFiles"], [path.name for path in paths])
            self.assertAlmostEqual(report["levels"][0]["aggregatedPopulation"], 1280)

    def test_cli_suggests_a_localised_download_for_missing_river_data(self):
        script = Path(__file__).resolve().parents[1] / "run_all.py"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            write_population_tiff(source, np.ones((16, 16), dtype=np.float32),
                                  step=1 / 1200, west=-0.13, north=51.52)
            rivers = Path("river masks/River's banks.geojson.gz")
            result = subprocess.run([sys.executable, "-B", str(script), str(source),
                                     "--slice", "London", "--projection", "lambert-azimuthal",
                                     "--rivers", str(rivers), "--raw", "--width", "8", "--pop-target", "1"],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(str(rivers), result.stderr)
            command = result.stderr.split("\n  mkdir", 1)[1].replace("\\\n", " ")
            words = shlex.split("mkdir" + command)
            self.assertEqual(words[words.index("--user-agent") + 1], "curl (city river polygon download)")
            query = words[words.index("--data-urlencode") + 1]
            west, south, east, north = map(float, re.search(r"ST_MakeEnvelope\(([^)]*), 4326\)", query)[1].split(", "))
            self.assertLess(west, -0.8)
            self.assertGreater(east, 0.5)
            self.assertLess(south, 51.06)
            self.assertGreater(north, 51.96)
            self.assertLess(east - west, 3)
            self.assertEqual(words[words.index("--output") + 1], f"{rivers}.part")
            self.assertEqual(words[words.index("gzip"):words.index("gzip") + 4], ["gzip", "-f", "--", f"{rivers}.part"])
            self.assertEqual(words[-2:], [f"{rivers}.part.gz", str(rivers)])
            self.assertEqual(list(root.iterdir()), [source])

    def test_missing_natural_earth_files_can_be_restored_together(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            land_path = root / "ne_10m_land.geojson.gz"
            lake_path = root / "ne_10m_lakes.geojson.gz"
            with patch("poppyn.basemap.LAND_PATH", land_path), patch("poppyn.lakes.LAKES_PATH", lake_path):
                with self.assertRaises(FileNotFoundError) as error:
                    generate(root / "population.tif", root / "output", [Level(8, 8, 1)], raw=True)
            command = shlex.split(str(error.exception).splitlines()[-1])
            self.assertEqual(command[0], "git")
            self.assertIn("restore", command)
            self.assertEqual(command[-2:], [str(land_path), str(lake_path)])
            self.assertEqual(list(root.iterdir()), [])

    def test_cli_100m_lambert_azimuthal_exports_the_square_city_crop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_country_bounds(root, {"GBR": (-3, 50, 2, 53)})
            source = root / "data/raw/gbr_pop_2025_CN_100m_R2025A_v1.tif"
            report_path = root / "report.json"
            write_population_tiff(source, np.ones((60, 60), dtype=np.float32),
                                  step=1 / 1200, west=-0.15, north=51.54)
            script = Path(__file__).resolve().parents[1] / "run_all.py"
            result = subprocess.run([sys.executable, "-B", str(script), "--slice", "London", "--resolution", "100m",
                                     "--projection", "lambert-azimuthal", "--raw", "--width", "29",
                                     "--tile-width", "16", "--pop-target", "1", "--report", str(report_path)],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["sourceFile"], source.name)
            self.assertEqual(report["projectedBounds"], [-50_000, -50_000, 50_000, 50_000])
            self.assertAlmostEqual(report["centreLatitude"], 51.51, places=2)
            self.assertAlmostEqual(report["centralMeridian"], -0.126, places=3)
            # Every cell in this small fixture near the crop's centre contributes one person.
            self.assertAlmostEqual(report["sourcePopulation"], 3600)
            for level in report["levels"]:
                self.assertEqual(level["width"], level["height"])
                self.assertAlmostEqual(level["aggregatedPopulation"], report["sourcePopulation"])
            output = root / "data/output/v4/raw_london_29_1_lambert-azimuthal_100m"
            with Image.open(output / "poppyn-map.png") as image:
                self.assertEqual(image.size, (29, 29))
            manifest = json.loads((output / "tiles_16/manifest.json").read_text())
            self.assertEqual(manifest["crs"], report["crs"])
            self.assertEqual(manifest["projectedBounds"], report["projectedBounds"])

    def test_cli_city_slice_reads_the_window_centred_on_london(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            report_path = root / "report.json"
            write_population_tiff(source, np.ones((60, 60), dtype=np.float32),
                                  step=0.05, west=-1.5, north=53)
            script = Path(__file__).resolve().parents[1] / "run_all.py"
            result = subprocess.run([sys.executable, "-B", str(script), str(source),
                                     "--slice", "Londn, England", "--raw", "--width", "29", "--pop-target", "1",
                                     "--report", str(report_path)], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Matched London, England, United Kingdom", result.stdout)
            report = json.loads(report_path.read_text())
            # London (51.51° N, 0.13° W) needs about 0.45° of latitude and
            # 0.72° of longitude on each side at this scale.
            self.assertEqual(report["sourceWindow"], [20, 39, 13, 42])
            self.assertAlmostEqual(report["sourcePopulation"], 551)
            image_path = root / "data/output/v4/raw_londn-england_29_1/poppyn-map.png"
            with Image.open(image_path) as image:
                self.assertEqual(image.size, (29, 19))

    def test_cli_custom_lambert_crop_uses_square_pixels_and_preserves_included_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            report_path = root / "report.json"
            counts = np.full((16, 16), -9999, dtype=np.float32)
            counts[7, 7], counts[8, 8] = 21.75, 11.25
            counts[0, 0] = 9  # Outside the projected frame.
            write_population_tiff(source, counts, step=0.05, west=11.6, north=40.8)
            script = Path(__file__).resolve().parents[1] / "run_all.py"
            result = subprocess.run([sys.executable, "-B", str(script), str(source),
                                     "--slice", "fixture", "--slice-idx", "2", "14", "4", "12",
                                     "--projection", "lambert-azimuthal", "--raw", "--width", "11",
                                     "--pop-target", "1", "--report", str(report_path)],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(report_path.read_text())
            level, = report["levels"]
            left, bottom, right, top = report["projectedBounds"]
            self.assertEqual(level["width"], 11)
            self.assertGreater(level["height"], level["width"])
            self.assertAlmostEqual((right - left) / level["width"], (top - bottom) / level["height"])
            self.assertAlmostEqual(report["sourcePopulation"], 33)
            self.assertAlmostEqual(level["aggregatedPopulation"], 33)

    def test_cli_annotation_uses_its_own_output_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            write_population_tiff(source, np.ones((64, 128), dtype=np.float32))
            script = Path(__file__).resolve().parents[1] / "run_all.py"
            command = [sys.executable, "-B", str(script), str(source), "--raw", "--width", "128",
                       "--pop-target", "100"]
            output = root / "data/output/v4"
            result = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            plain = output / "raw_world_128_100/poppyn-map.png"
            plain_bytes = plain.read_bytes()
            result = subprocess.run([*command, "--annotated"], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            annotated = output / "raw_world_128_100_annotated/poppyn-map.png"
            with Image.open(annotated) as image:
                self.assertEqual(image.size, (128, 64))
                self.assertEqual(image.mode, "RGB")
            self.assertEqual(plain.read_bytes(), plain_bytes)

    def test_inland_nodata_has_its_own_colour_on_maps_and_tiles(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            values = np.full((16, 16), -9999, dtype=np.float32)
            values[4, 4] = 100
            values[8, 4] = 0
            values[8, 8] = 50
            write_population_tiff(source, values, step=1, west=-8, north=8)
            land_path, lake_path = (root / f"{name}.geojson.gz" for name in ("land", "lake"))
            for path, extent in ((land_path, 6), (lake_path, 3)):
                ring = [[-extent, -extent], [extent, -extent], [extent, extent], [-extent, extent], [-extent, -extent]]
                with gzip.open(path, "wt", encoding="utf-8") as file:
                    json.dump({"features": [{"geometry": {"type": "Polygon", "coordinates": [ring]}}]}, file)
            with patch("poppyn.basemap.LAND_PATH", land_path), patch("poppyn.lakes.LAKES_PATH", lake_path):
                for projection in (GEOGRAPHIC, EQUAL_AREA, EQUAL_EARTH):
                    levels = levels_for_source(source, 16, 100, slice_name="world", slice_window=None,
                                               projection=projection)
                    for raw in (False, True):
                        with self.subTest(projection=projection, raw=raw):
                            output = root / f"{projection}-{raw}"
                            report = generate(source, output, levels, projection=projection, raw=raw, tile_width=16,
                                              colour_nodata=True)
                            self.assertAlmostEqual(report["lakePopulationRemovedPeople"], 50)
                            self.assertAlmostEqual(report["levels"][0]["aggregatedPopulation"], 100)
                            with Image.open(output / "poppyn-map.png") as image:
                                colours = image.convert("RGB")
                                middle = image.height // 2
                                self.assertEqual(colours.getpixel((0, middle)), WATER)  # Sea.
                                self.assertEqual(colours.getpixel((2, middle)), NO_COVERAGE)  # Inland NoData.
                                self.assertEqual(colours.getpixel((8, middle)), WATER)  # Lake.
                                if projection == GEOGRAPHIC:
                                    self.assertEqual(colours.getpixel((4, middle)), LAND)  # Valid zero.
                                if not raw:
                                    bright = np.all(np.asarray(colours) == MARK, axis=-1)
                                    self.assertEqual(bright.sum(), 1)
                                    self.assertLess(np.nonzero(bright)[0][0], middle)
                                    self.assertLess(np.nonzero(bright)[1][0], 6)
                            with Image.open(output / "tiles_16/0/0/0.png") as tile:
                                self.assertEqual(tile.convert("RGB").getpixel((2, middle)), NO_COVERAGE)
                                self.assertEqual(tile.convert("RGB").getpixel((8, middle)), WATER)
                            default = generate(source, output, levels, projection=projection, raw=raw)
                            self.assertAlmostEqual(default["levels"][0]["aggregatedPopulation"], 100)
                            with Image.open(output / "poppyn-map.png") as image:
                                self.assertEqual(image.convert("RGB").getpixel((2, middle)), LAND)
                                self.assertEqual(image.convert("RGB").getpixel((8, middle)), WATER)

    def test_river_banks_and_island_are_respected_before_aggregation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            rivers = root / "rivers.geojson"
            step = 1 / 1200
            west, north = 12, 33
            values = np.zeros((16, 16), dtype=np.float32)
            values[7, 7] = 10  # In the river.
            values[8, 7] = 20  # On the island.
            values[9, 8] = 30  # Just outside the river.
            write_population_tiff(source, values, step=step, west=west, north=north)

            def ring(left, top, right, bottom):
                return [[west + x * step, north - y * step]
                        for x, y in ((left, top), (right, top), (right, bottom), (left, bottom), (left, top))]

            rivers.write_text(json.dumps({"type": "FeatureCollection", "features": [{
                "type": "Feature", "geometry": {"type": "Polygon", "coordinates": [
                    ring(6.8, 2, 8.2, 14),
                    ring(6.9, 8, 8.1, 9),
                ]},
            }]}), encoding="utf-8")
            levels = [Level(16, 16, 100)]
            options = dict(cache_dir=root / "cache", raw=True, tile_width=16, colour_nodata=True)
            original = generate(source, root / "baseline", levels, **options)
            self.assertEqual(original["levels"][0]["aggregatedPopulation"], 60)
            masked = generate(source, root / "masked", levels, rivers=rivers, **options)
            self.assertEqual(masked["sourcePopulation"], 60)
            self.assertEqual(masked["riverPopulationRemovedPeople"], 10)
            self.assertEqual(masked["levels"][0]["aggregatedPopulation"], 50)
            with patch("poppyn.prepare.read_population", side_effect=AssertionError("re-read source")):
                reused = generate(source, root / "masked", levels, rivers=rivers, **options)
            self.assertEqual(reused["riverPopulationRemovedPeople"], 10)
            with (Image.open(root / "masked/poppyn-map.png") as image,
                  Image.open(root / "baseline/poppyn-map.png") as baseline):
                self.assertIn("OpenStreetMap contributors", image.info["Attribution"])
                colours = image.convert("RGB")
                self.assertEqual(colours.getpixel((7, 7)), WATER)
                self.assertEqual(colours.getpixel((7, 8)), baseline.convert("RGB").getpixel((7, 8)))
                self.assertEqual(colours.getpixel((8, 7)), LAND)
            with Image.open(root / "masked/tiles_16/0/0/0.png") as image:
                self.assertEqual(image.convert("RGB").getpixel((7, 7)), WATER)

            # Both coarse pixels contain a valid bank cell and are centred in the river.
            values.fill(0)
            values[6, 6] = 10
            values[10, 6] = 100
            write_population_tiff(source, values, step=step, west=west, north=north)
            coarse = generate(source, root / "mixed", [Level(8, 8, 100)], rivers=rivers,
                              tile_width=8, colour_nodata=True)
            self.assertEqual(coarse["levels"][0]["aggregatedPopulation"], 110)
            self.assertEqual(coarse["levels"][0]["marks"], 1)
            for image_path in ("poppyn-map.png", "tiles_8/0/0/0.png"):
                with Image.open(root / "mixed" / image_path) as image:
                    colours = image.convert("RGB")
                    self.assertEqual(colours.getpixel((3, 3)), WATER)
                    self.assertEqual(colours.getpixel((3, 5)), MARK)
                    self.assertEqual(colours.getpixel((4, 3)), LAND)

            write_population_tiff(source, values, step=10 * step, west=west, north=north)
            with self.assertRaisesRegex(ValueError, "requires a 100 m WorldPop source"):
                generate(source, root / "invalid", levels, rivers=rivers, **options)

    def test_equal_earth_world_distinguishes_outside_from_water(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "world.tif"
            write_population_tiff(source, np.ones((24, 72), dtype=np.float32), step=5, west=-180, north=60)
            levels = levels_for_source(source, 48, 100, tile_width=16, slice_name="world", slice_window=None,
                                       projection=EQUAL_EARTH)
            for raw in (False, True):
                with self.subTest(raw=raw):
                    output = root / ("raw" if raw else "binary")
                    report = generate(source, output, levels, tile_width=16, projection=EQUAL_EARTH, raw=raw)
                    self.assertAlmostEqual(report["sourcePopulation"], 1728)
                    self.assertEqual(report["centralMeridian"], 0)
                    self.assertAlmostEqual(report["levels"][-1]["aggregatedPopulation"], 1728)
                    with Image.open(output / "poppyn-map.png") as image:
                        colours = image.convert("RGB")
                        self.assertEqual(colours.getpixel((0, 0)), OUTSIDE)
                        self.assertEqual(colours.getpixel((image.width // 2, 0)), WATER)
                    with Image.open(output / "tiles_16/2/0/0.png") as tile:
                        self.assertEqual(tile.convert("RGB").getpixel((0, 0)), OUTSIDE)

    def test_cli_names_maps_by_width_and_includes_an_exact_maximum(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data/raw/global_pop_2025_CN_1km_R2025A_v1.tif"
            source.parent.mkdir(parents=True)
            write_population_tiff(source, np.ones((8, 10), dtype=np.float32))
            published = root / "data/output/v3/test-region_9_100/poppyn-map.png"
            published.parent.mkdir(parents=True)
            Image.new("P", (9, 6)).save(published)
            original = published.read_bytes()
            script = Path(__file__).resolve().parents[1] / "run_all.py"
            command = [sys.executable, "-B", str(script),
                       "--slice", "Test Region", "--slice-idx", "1", "7", "1", "10",
                       "--tile-width", "4", "--width", "9", "--pop-target", "100"]
            result = subprocess.run([*command, "--cpu"], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(published.read_bytes(), original)
            output = root.resolve() / "data/output/v4/test-region_9_100"
            map_path = output / "poppyn-map.png"
            with Image.open(map_path) as image:
                self.assertEqual(image.size, (9, 6))
                pixels = np.asarray(image.convert("RGB"))
            tiles = output / "tiles_4"
            manifest = json.loads((tiles / "manifest.json").read_text())
            self.assertEqual(manifest["version"], 3)
            self.assertEqual(manifest["tileSize"], 4)
            self.assertEqual(
                [(entry["split"], entry["width"], entry["height"], entry["peoplePerMark"])
                 for entry in manifest["levels"]],
                [(0, 4, 3, 450), (1, 8, 5, 135), (2, 9, 6, 100)],
            )
            self.assertEqual({path.name for path in tiles.iterdir() if path.is_dir()}, {"0", "1", "2"})
            self.assertEqual(list(tiles.rglob("map*.png")), [])
            covered = np.zeros(pixels.shape[:2], dtype=bool)
            for path in (tiles / "2").glob("*/*.png"):
                y, x = int(path.stem) * 4, int(path.parent.name) * 4
                with Image.open(path) as tile:
                    self.assertEqual(tile.size, (min(4, 9 - x), min(4, 6 - y)))
                    window = np.s_[y:y + tile.height, x:x + tile.width]
                    self.assertFalse(covered[window].any())
                    np.testing.assert_array_equal(tile.convert("RGB"), pixels[window])
                    covered[window] = True
            self.assertTrue(covered.all())

            result = subprocess.run([*command, "--raw"], cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            raw_run = output.parent / "raw_test-region_9_100"
            self.assertTrue((raw_run / "poppyn-map.png").is_file())
            raw_manifest = json.loads((raw_run / "tiles_4/manifest.json").read_text())
            self.assertEqual(raw_manifest["kind"], "raw")

            original_map = map_path.read_bytes()
            report = root / "projected.json"
            result = subprocess.run([*command, "--cpu", "--projection", "equal-area", "--report", str(report)],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            projected = output.parent / "test-region_9_100_equal-area"
            with Image.open(projected / "poppyn-map.png") as image:
                self.assertEqual(image.size, (9, 7))
            projected_manifest = json.loads((projected / "tiles_4/manifest.json").read_text())
            self.assertEqual(projected_manifest["crs"], "EPSG:6933")
            self.assertEqual(projected_manifest["bounds"], manifest["bounds"])
            projected_report = json.loads(report.read_text())
            self.assertAlmostEqual(projected_report["levels"][-1]["aggregatedPopulation"], 54)
            self.assertEqual(projected_report["levels"][-1]["marks"], 1)
            self.assertEqual(map_path.read_bytes(), original_map)

            result = subprocess.run([*command, "--raw", str(source), str(output)],
                                    cwd=root, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(map_path.read_bytes(), original_map)
            self.assertEqual(json.loads((tiles / "manifest.json").read_text()), manifest)

    def test_raw_map_and_tiles_share_the_same_heatmap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            output = root / "raw"
            write_population_tiff(source, np.array([[0, 1, 5], [-9999, 10, 100]], dtype=np.float32),
                                  west=-30, north=-5)
            with patch("poppyn.prepare.settle", side_effect=AssertionError("raw export ran the solver")):
                generate(source, output, [Level(3, 2, 50)], tile_width=3, raw=True)
            manifest = json.loads((output / "tiles_3/manifest.json").read_text())
            self.assertEqual(manifest["colourScale"], "log1p")
            self.assertEqual(manifest["levels"][0]["maxPeoplePerPixel"], 100)
            with Image.open(output / "poppyn-map.png") as image:
                pixels = np.asarray(image)
                self.assertEqual(pixels[1, 0], 0)
                self.assertEqual(pixels[1, 2], 255)
                self.assertEqual(np.unique(pixels).size, 6)
                with Image.open(output / "tiles_3/0/0/0.png") as tile:
                    np.testing.assert_array_equal(image, tile)


    def test_annotation_keeps_underlying_map_visible(self):
        captions = ("World population", "One bright pixel per 62,500 people",
                    ["Dense areas spread out and sparse populations share a pixel."],
                    (-180, -72, 180, 84))
        darker = annotate(Image.new("RGB", (480, 208), (0, 0, 0)), *captions)
        lighter = annotate(Image.new("RGB", (480, 208), (80, 80, 80)), *captions)
        self.assertEqual(darker.size, (480, 208))
        self.assertEqual(lighter.size, darker.size)
        dark_red = np.asarray(darker, dtype=int)[:, :, 0]
        light_red = np.asarray(lighter, dtype=int)[:, :, 0]
        title = dark_red[:50]
        strongest_ink = title == title.max()
        self.assertGreater(title.max(), 0)
        # Even in the solid parts of the lettering, some background must show through.
        self.assertTrue((light_red[:50][strongest_ink] > title[strongest_ink]).all())
        self.assertTrue((light_red[:50][strongest_ink] - title[strongest_ink] < 80).all())
        self.assertEqual(lighter.getpixel((240, 104)), (80, 80, 80))

    def test_city_map_title_is_as_legible_as_on_a_1920_pixel_map(self):
        def title_ink_size(width):
            image = annotate(Image.new("RGB", (width, 1000)), "People As Pixels: Delhi",
                             "One pixel for every 500 people", [], (76, 28, 78, 30))
            top = np.asarray(image)[:100, :, 0]
            rows, columns = np.nonzero(top == top.max())
            return int(np.ptp(rows)), int(np.ptp(columns))

        self.assertEqual(title_ink_size(1000), title_ink_size(1920))

    def test_rerun_accepts_an_export_above_pillows_pixel_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            output = root / "map"
            levels = [Level(2, 2, 20)]
            write_population_tiff(source, np.full((2, 2), 5, dtype=np.float32))
            generate(source, output, levels)

            write_population_tiff(source, np.full((2, 2), 10, dtype=np.float32))
            with patch.object(Image, "MAX_IMAGE_PIXELS", 1):
                with self.assertRaises(Image.DecompressionBombError):
                    Image.open(output / "poppyn-map.png")
                report = generate(source, output, levels)

            self.assertEqual(report["levels"][0]["marks"], 2)
            with Image.open(output / "poppyn-map.png") as image:
                self.assertEqual(np.count_nonzero(np.asarray(image) == 2), 2)

    def test_waiting_export_retries_when_the_lock_file_is_replaced(self):
        opened_old_lock, proceed, blocked_on_current = Event(), Event(), Event()
        attempts = 0

        def acquire(fd, operation):
            nonlocal attempts
            if current_thread() is not main_thread():
                attempts += 1
                if attempts == 1:
                    opened_old_lock.set()
                    self.assertTrue(proceed.wait(timeout=5))
                elif attempts == 2:
                    with self.assertRaises(BlockingIOError):
                        flock(fd, operation | LOCK_NB)
                    blocked_on_current.set()
            flock(fd, operation)

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as worker:
            output = Path(directory) / "map"
            lock = output.with_name(".map.lock")

            def stage_again():
                with catalogue_stage(output, None, raw=False):
                    self.assertTrue(lock.is_file())

            with patch("poppyn.output.fcntl.flock", side_effect=acquire):
                with catalogue_stage(output, None, raw=False):
                    waiting = worker.submit(stage_again)
                    self.assertTrue(opened_old_lock.wait(timeout=5))
                self.assertFalse(lock.exists())
                with catalogue_stage(output, None, raw=False):
                    proceed.set()
                    self.assertTrue(blocked_on_current.wait(timeout=5))
                    self.assertFalse(waiting.done())
                waiting.result(timeout=5)
            self.assertFalse(lock.exists())

    def test_cached_rerun_reuses_results_and_source_changes_invalidate_them(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "population.tif"
            output = root / "tiles"
            levels = [Level(2, 2, 20)]
            options = {"cache_dir": root / "cache", "tile_width": 2}
            write_population_tiff(source, np.full((2, 2), 5, dtype=np.float32))
            generate(source, output, levels, **options)
            original_bytes = (output / "poppyn-map.png").read_bytes()
            with patch("poppyn.prepare.read_population", side_effect=AssertionError("re-read source")), \
                    patch("poppyn.prepare.settle", side_effect=AssertionError("repeated settlement")):
                generate(source, output, levels, **options)
            self.assertEqual((output / "poppyn-map.png").read_bytes(), original_bytes)
            report = generate(source, output, levels, force_rerun=True, **options)
            self.assertFalse(report["levels"][0]["redistributionCacheHit"])
            self.assertEqual((output / "poppyn-map.png").read_bytes(), original_bytes)
            write_population_tiff(source, np.full((2, 2), 10, dtype=np.float32))
            report = generate(source, output, levels, **options)
            self.assertEqual(report["levels"][0]["marks"], 2)
            self.assertNotEqual((output / "poppyn-map.png").read_bytes(), original_bytes)

            latest_bytes = (output / "poppyn-map.png").read_bytes()
            write_population_tiff(source, np.full((2, 2), 15, dtype=np.float32))
            with self.assertRaises(FileNotFoundError):
                generate(source, output, levels, report_path=root / "missing" / "report.json", **options)
            self.assertEqual((output / "poppyn-map.png").read_bytes(), latest_bytes)
            self.assertFalse((root / ".tiles.lock").exists())

            unrelated = output / "notes.txt"
            unrelated.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside the catalogue layout"):
                generate(source, output, levels, **options)
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep")


class RedistributionTests(TestCase):
    def test_gather_reflects_at_land_mask_and_domain_edges(self):
        start = np.array([[4.0, 0], [-1, 0]])
        expected = np.array([[3.25, 0.75], [-1, 0]])
        result = gather(start)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result[result >= 0].sum(), start[start >= 0].sum())

    def test_gather_can_wrap_across_longitude(self):
        start = np.array([[3.0, 0, 0]])
        np.testing.assert_array_equal(gather(start), [[2.5, 0.5, 0]])
        np.testing.assert_array_equal(gather(start, wrap_x=True), [[2, 0.5, 0.5]])

    def test_settlement_rejects_insufficient_global_or_island_capacity(self):
        counts = np.array([[0.0, 0, 3]])
        land = np.array([[True, False, True]])
        with self.assertRaisesRegex(ValueError, "eligible cells cannot represent"):
            settle(counts, land, 1)
        counts[0, 2] = 1.75
        with self.assertRaisesRegex(ValueError, "stalled.*overfull land component"):
            settle(counts, land, 1)

    def test_settlement_can_continue_past_an_explicit_pass_limit(self):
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

    def test_spike_forms_one_translatable_filled_blob(self):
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

    def test_rounding_preserves_budget_and_local_bounds(self):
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

    def test_hilbert_path_covers_every_cell_and_visits_neighbours_on_a_square(self):
        for height, width in ((32, 32), (137, 259)):
            path = np.array([(row, col) for row, col, *_ in _hilbert_tiles(height, width, 1)])
            indices = np.ravel_multi_index(path.T, (height, width))
            np.testing.assert_array_equal(np.sort(indices), np.arange(height * width))
            if height == width:
                np.testing.assert_array_equal(np.abs(np.diff(path, axis=0)).sum(axis=1), 1)

    def test_rounding_stays_within_one_dot_along_the_path_for_both_budgets(self):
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

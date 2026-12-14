# Poppyn
### Binary Population Data Generation and Plotting

Heatmaps of population have a lot of data, and look awesome. 
But they are hard to parse.
For example, no matter how good your eye is, and how good the legend in the heatmap is,
you can't intuitively tell that two orange pixels are equal to one red pixel.

Poppyn turns a population raster into a binary map. Each bright pixel represents the same number of people. Excess population spreads into neighbouring cells and fractional populations add up to whole dots. This trades some local geographical accuracy for a more direct visual comparison of population.

See full justification on [this blog-post](https://medium.com/@naspli/making-spatial-population-data-easier-to-comprehend-053e6035c000)

## Set up Poppyn

Install Pixi with `brew install pixi` on macOS, then run these commands from the repository root. Pixi installs Python, the data-processing libraries, Mojo and MAX together in `.pixi/envs/default` using the versions recorded in `pixi.lock`. The manifest covers Apple silicon and Linux on x86-64 and ARM64. [Pixi installation guide](https://pixi.prefix.dev/latest/installation/)

```sh
pixi install --locked
pixi run --locked test
```

## Generate maps

Download `global_pop_2025_CN_1km_R2025A_v1.tif` to `data/raw/`. Poppyn aggregates, redistributes and rounds the 2025 population estimates to produce a PNG map. [Download GeoTIFF](https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/0_Mosaicked/v1/1km/constrained/global_pop_2025_CN_1km_R2025A_v1.tif)

Cite Bondarenko et al. (2025), WorldPop, University of Southampton, *Global2 global population counts at 30 arc seconds, R2025A v1*, 2025 estimate. Annotated maps include the dataset DOI `10.5258/SOTON/WP00845`. [Dataset citation](https://hub.worldpop.org/doi/10.5258/SOTON/WP00845) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

To use the legacy 2020 source, pass `data/raw/ppp_2020_1km_Aggregated.tif` explicitly. Tifffile can log a `GDAL_NODATA` warning for that raster. Poppyn reads the tag directly at the raster’s precision. [Legacy dataset](https://hub.worldpop.org/geodata/summary?id=24777)

On macOS, GPU builds require Xcode’s Metal Toolchain. Install it with `xcodebuild -downloadComponent metalToolchain`. On Linux, follow Modular’s driver requirements for your GPU. [Apple’s installation guide](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components) · [Modular’s GPU requirements](https://max.modular.com/gpu/hardware-compatibility/)

Build the Mojo executable and check it against the CPU reference.

```sh
pixi run --locked verify-gpu
```

```sh
pixi run --locked generate --width 7680 --pop-target 62500 --annotated
```

By default, this reads the global 1 km GeoTIFF from `data/raw/` and runs `.pixi/poppyn-redistribute`. If the data file is missing, Poppyn prints the download command and exits. Run `pixi run --locked build-gpu` if the executable is missing. Supply an explicit GeoTIFF as the first positional argument or use `--gpu PATH` to override these paths.

`--width` sets the map width in pixels. The height follows the source window's aspect ratio. `--pop-target` sets how many people a bright pixel represents. The example writes `data/output/v4/world_7680_62500_annotated/poppyn-map.png`. Published maps from older versions keep their original paths under `data/output/`.

`--annotated` adds `_annotated` to the default directory name and draws a translucent title, population scale, image dimensions, pixel area and credits directly on the PNG. Font sizing starts from at least a 1,920-pixel reference width, then scales down if the text needs more room. This keeps captions legible on 1,000 × 1,000 city maps.

Before projection and downsampling, Poppyn masks open lakes using the bundled Natural Earth 1:10 million lake outlines. It keeps the original WorldPop estimates within two source cells of a mapped shoreline, including around islands. A cell is masked when its centre and all the centres in its surrounding 5 × 5 neighbourhood are in mapped water. The population estimates in those cells are removed from the total, and `--report` records the reduction as `lakePopulationRemovedPeople`. This applies to binary maps and raw heatmaps. [Natural Earth v5.1.2 source](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_10m_lakes.geojson) · [Public domain terms](https://www.naturalearthdata.com/about/terms-of-use/)

Downsampling shares each remaining WorldPop cell's population among the output cells it overlaps, in proportion to the overlap in the raster grid. This assumes an even spread within each source cell and preserves the corrected total. An output cell can receive population during redistribution if it overlaps a valid, unmasked source cell, including one with zero estimated population.

Inland pixels with no valid WorldPop coverage use the empty-land colour by default. Add `--colour-nodata` to shade those pixels in a colour between land and sea on binary maps and heatmaps. Natural Earth land and lake outlines identify the water background. A pixel with a valid zero population is eligible and uses the empty-land colour when unlit. Valid WorldPop coverage after water masking determines population eligibility in both colour schemes. [Natural Earth land outlines](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_10m_land.geojson)

If a required bundled Natural Earth file is missing, Poppyn prints a `git restore` command that restores it from the local checkout.

### Optional projection

Add `--projection equal-area` to use the cylindrical equal-area projection EPSG:6933. Poppyn selects the source window and applies the lake mask, then aggregates directly onto the projected grid before redistribution. The map height follows the projected aspect ratio, and each pixel covers the same ground area. The projection compresses north–south distances towards the poles. [Projection reference](https://nsidc.org/data/user-resources/help-center/guide-ease-grids)

```sh
pixi run --locked generate --width 7680 --pop-target 62500 --projection equal-area --annotated
```

This writes `data/output/v4/world_7680_62500_equal-area_annotated/poppyn-map.png`. The projection works with named and custom slices, raw heatmaps and tiles. Projected tile manifests and reports record the `crs` and `projectedBounds` in metres. The `bounds` field in tile manifests still gives the source window in longitude and latitude. `--projection geographic` is the default.

Use `--projection equal-earth` for the curved Equal Earth outline. The world map extends to both poles, and the area beyond its outline has a separate background shade. Redistribution stops at the curved world seam. [Equal Earth reference](https://proj.org/en/stable/operations/projections/eqearth.html)

```sh
pixi run --locked generate --width 7680 --pop-target 62500 --projection equal-earth --annotated
```

This writes `data/output/v4/world_7680_62500_equal-earth_annotated/poppyn-map.png`. For a named or custom slice, Equal Earth uses the slice’s midpoint longitude as its central meridian. The output uses the smallest projected rectangle enclosing the slice. Population in the extra area, including across the antimeridian where applicable, enters the run. The report and tile manifest record the central meridian and projected extent. The report's `sourceWindow` gives the slice's source pixel indices before projection.

Equal Earth divides each source row into two latitude bands and uses their mean projected width to approximate the curved cell edges. Each band retains its ground area, and the aggregate is checked against the population included in the projected frame at every resolution.

Use `--projection lambert-azimuthal` to centre a Lambert Azimuthal Equal Area map on a city, named region or custom `--slice-idx` crop. The projection centres on the city's coordinates or the midpoint of the geographic bounds. City maps span 100 km on each axis. Regional maps enclose the projected crop in a rectangle with square pixels at full resolution, and include any population inside that rectangle. Use `--width` to set its width in pixels or `--pixel-size` to set the cell size in metres. With `--pixel-size`, regional bounds snap outwards to the pixel grid, and a city pixel size must divide the 100 km width exactly. The lake mask is applied before projection. Poppyn assigns a source cell's full population directly when its projected footprint fits inside one pixel at every requested level. For cells near boundaries, a grid of equal-area samples approximates their overlap. Its spacing targets one-sixteenth of the smallest output pixel side, using an even number of samples per side and a minimum grid of 4 × 4. The report and tile manifest include the projection centre and projected bounds in metres. [Lambert Azimuthal Equal Area reference](https://proj.org/en/stable/operations/projections/laea.html)

### Optional tiling

Add `--tile-width 675` to write `tiles_675/` beside the full map. Split `0` starts at a map width of 675 pixels or the requested width if smaller. Each subsequent split doubles that width, with the last split using the exact requested width. Coarser maps represent proportionally more people per bright pixel based on the number of grid cells. Each split contains only image tiles, at `{split}/{column}/{row}.png`, and edge tiles can be smaller than 675 pixels. The manifest in `tiles_675/` records the geographic bounds, map sizes and population scale for each split. The caption is drawn on the full image.

Pass an output directory after an explicit GeoTIFF to choose another destination, and use `--report PATH` to save a population audit with the source filenames. For a quick CPU run, use `--cpu --width 480 --pop-target 16000000`.

### Redistribution and rounding

Redistribution sends excess population to neighbouring pixels while that excess falls measurably. It stops successfully at the overflow tolerance and reports a stall if the excess falls by less than 0.0001 bright pixels' worth of population over at least 4,096 rounds. Use `--max-passes` to set a separate hard limit for a run.

The CPU then visits the settled pixels along a Hilbert curve and lights a pixel when the rounded running total increases. Both redistribution engines use this deterministic rounding step. It places exactly the number of dots obtained by rounding the map's population to the nearest whole dot. Uniform populations can produce repeating patterns, including a checkerboard at half a dot per pixel.

### Regional and city slices

Use `--slice` with a region such as `britain-and-ireland`, `japan` or `nile-valley`, or a continental area such as `east-asia`, `africa` or `north-america`. Run `pixi run --locked generate --help` for both lists. Presets use WGS 84 bounds in `(west, south, east, north)` order. Their rectangular crops can include neighbouring countries. Poppyn snaps the bounds outwards to source cell edges within the input raster. [Slice definitions](poppyn/statics.py)

The 15 regions form a People As Pixels series with 500 m × 500 m Lambert Azimuthal Equal Area pixels and 2,500 people per bright pixel. The continental areas are overlapping crops for a future series with its own scale.

```sh
pixi run --locked generate --slice britain-and-ireland --resolution 100m \
  --projection lambert-azimuthal --pixel-size 500 --pop-target 2500
```

This produces a 1,956 × 2,641 map at `data/output/v4/britain-and-ireland_1956_2500_lambert-azimuthal_100m/poppyn-map.png`.

```sh
pixi run --locked generate --slice east-asia --width 727 --pop-target 62500
```

This produces a 727-pixel-wide geographic map at `data/output/v4/east-asia_727_62500/poppyn-map.png`. Each bright pixel represents 62,500 people.

Use `--slice London` to look up a city and select approximately 50 km in each direction from its centre. With `lambert-azimuthal`, the crop is square in projected metres. For the other projections, the initial geographic crop adjusts the east–west extent for the city's latitude, then snaps outwards to the source raster's cell edges and clips to its coverage.

```sh
pixi run --locked generate --slice London --width 120 --pop-target 5000 --projection lambert-azimuthal
```

City lookup works offline and tolerates missing accents and minor spelling errors. An exact match takes priority, with the most populous city chosen when several share a name. Use a region or country to select a namesake, for example `--slice "London, Ontario"` or `--slice "London, Canada"`. Poppyn prints the chosen city's full name and coordinates. The output directory uses the entered slice name, lowercased with spaces and commas replaced by hyphens, so the example writes to `data/output/v4/london_120_5000_lambert-azimuthal/poppyn-map.png`. A qualified name such as `London, Ontario` uses `london-ontario`.

Place names and coordinates © GeoNames, licensed under CC BY 4.0. The bundled catalogue comes from the 23 November 2026 GeoNames `cities5000` snapshot used by The Shape of Daylight. It retains names, regions, countries and coordinates in population order and omits the time zone column. [Source snapshot](https://github.com/naspli/nasplitech/blob/103d51fd3c5cab5df38e827693128b0b571f5a8e/projects/daylight/data/cities.json) · [GeoNames data](https://download.geonames.org/export/dump/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### 100 m WorldPop coverage

Use `--resolution 100m` for a city, named region or custom source window. Poppyn finds the 2025 WorldPop country files needed for the crop and prints a `curl` command for each missing file. Run those commands manually and rerun the same Poppyn command with the cached files. `--slice world` requires all country files in the catalogue. An existing GeoTIFF can also be passed as the first positional argument. [WorldPop 100 m dataset](https://hub.worldpop.org/doi/10.5258/SOTON/WP00839) · [2025 WorldPop file directory](https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/)

For example, the Buenos Aires crop uses `data/raw/arg_pop_2025_CN_100m_R2025A_v1.tif` and `data/raw/ury_pop_2025_CN_100m_R2025A_v1.tif` because it reaches Colonia del Sacramento across the Río de la Plata.

```sh
pixi run --locked generate --slice 'Buenos Aires' --resolution 100m --projection lambert-azimuthal \
  --width 1000 --pop-target 500 --annotated
```

The example writes `data/output/v4/buenos-aires_1000_500_lambert-azimuthal_100m_annotated/poppyn-map.png`. Reports list the country inputs under `sourceFiles`. Annotated 100 m maps cite DOI `10.5258/SOTON/WP00839`.

Poppyn uses the Natural Earth v5.1.2 1:10 million map units to select WorldPop files for a crop. If `data/raw/ne_10m_admin_0_map_units.geojson` is missing, Poppyn prints its download command first. Run it once, then rerun Poppyn to identify any missing WorldPop files. Both inputs are read locally during generation. For regional Equal Earth maps, the geographic envelope covers the full projected frame and can also include neighbouring land outside it. [Natural Earth v5.1.2 map units](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_10m_admin_0_map_units.geojson)

Poppyn streams overlapping tiles from each country onto a common 3-arc-second grid before masking and projection. Where country files supply valid counts for the same grid cell, their estimates are added. NoData contributes nothing and leaves any estimate from another file available.

### Optional river mask for 100 m sources

Pass `--rivers PATH` with a local WGS 84 GeoJSON or compressed GeoJSON (`.geojson.gz`) containing OpenStreetMap river polygons. Include the mapped water between the banks as Polygon or MultiPolygon features, with holes for islands. The option works with `--resolution 100m` and explicit WorldPop GeoTIFFs on the same three-arc-second grid. It adds `_rivers` to the default output directory name. If the requested file is missing, Poppyn prints a `curl` command for the map area and destination. Run it yourself to download the file. Generation reads the local file and works offline.

For example, this command exports the river polygons around the 100 km London crop from Geofabrik's Postpass service. The four numbers are the west, south, east and north bounds in degrees. Keep the returned file, which includes the OSM snapshot timestamp, to reproduce the run. `--report` records its filename and SHA-256 checksum. A river-only GeoJSON exported from a dated Geofabrik download also works. [Geofabrik Postpass](https://postpass.geofabrik.de/) · [Geofabrik regional extracts](https://download.geofabrik.de/)

```sh
mkdir -p data/raw
curl -fSsG 'https://postpass.geofabrik.de/api/interpreter' \
  --user-agent 'curl (city river polygon download)' \
  --data-urlencode "q=SELECT osm_type, osm_id, geom FROM postpass_polygon
    WHERE geom && ST_MakeEnvelope(-0.88, 51.04, 0.62, 51.98, 4326)
    AND ((tags->>'natural' = 'water' AND tags->>'water' = 'river') OR tags->>'waterway' = 'riverbank')" \
  -o data/raw/london-rivers.geojson

pixi run --locked generate --slice London --resolution 100m --projection lambert-azimuthal \
  --width 1000 --pop-target 500 --rivers data/raw/london-rivers.geojson
```

Poppyn adds the polygons to the Natural Earth water background and excludes source cells whose centres fall inside the river before projection. Rivers use the mapped banks directly so narrow channels can register. Lakes keep their two-cell shoreline band. At output scale a pixel can still receive population if it overlaps valid bank cells. On binary maps, unlit pixels centred in the river use the water colour and bright pixels remain visible. Raw heatmaps show the retained population estimates in those mixed pixels. The report records estimates removed by rivers as `riverPopulationRemovedPeople`, excluding any estimates already accounted for by the lake mask.

River outlines © OpenStreetMap contributors, available under the ODbL. Poppyn adds credit to annotated maps and PNG metadata. Include visible attribution alongside any unannotated maps or tiles you publish. [OpenStreetMap copyright and licence](https://www.openstreetmap.org/copyright)

### Custom source windows

For a custom slice, provide both a distinct `--slice` name and `--slice-idx TOP BOTTOM LEFT RIGHT`. The indices are zero-based and the bottom and right limits are exclusive. With `--resolution 100m`, indices use the global 3-arc-second grid of 216,000 rows and 432,000 columns, starting at 180° W and 90° N. With a single GeoTIFF, indices refer to that file. Names are lowercased and spaces become hyphens in the run directory.

```sh
pixi run --locked generate --slice "Tokyo Region" --slice-idx 4500 6500 37100 39100 \
  --width 356 --pop-target 62500 --annotated
```

### Raw heatmaps and reruns

Add `--raw` to export a heatmap of people per pixel after applying the water mask and before redistribution. It uses a logarithmic colour scale and runs without a GPU executable. The world command with both `--raw` and `--annotated` writes `data/output/v4/raw_world_7680_62500_annotated/poppyn-map.png`. Tiling also works with this export.

Poppyn stores aggregated grids and solved binary maps in the existing `data/cache/v3/` directory. Cache keys include the source contents, lake outlines, any river polygons, the window, the resolutions and the relevant code. A change to the rounding code invalidates solved maps. Annotation and `--colour-nodata` reuse the solved map, and a raw export can reuse the aggregated grids. Rerunning replaces the generated map and tile set with the files requested by the latest command. Use `--force-rerun` to recompute and refresh the cache as well.

`pixi run --locked generate --help` lists all options for the `run_all.py` entry point.

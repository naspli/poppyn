# Poppyn
### Binary Population Data Generation and Plotting

Heatmaps of population have a lot of data, and look awesome. 
But they are hard to parse.
For example, no matter how good your eye is, and how good the legend in the heatmap is,
you can't intuitively tell that two orange pixels are equal to one red pixel.

Poppyn turns a population raster into a binary map. Each bright pixel represents the same number of people. Excess population spreads into neighbouring cells and fractional populations add up to whole dots. This trades some local geographical accuracy for a more direct visual comparison of population.

See full justification on [this blog-post](https://medium.com/@naspli/making-spatial-population-data-easier-to-comprehend-053e6035c000)

## Setup

Poppyn uses Pixi to install Python, the data libraries, Mojo and MAX at the versions recorded in `pixi.lock`. Install it with `brew install pixi` on macOS ([installation guide](https://pixi.prefix.dev/latest/installation/)), then run these from the repository root.

```sh
pixi install --locked
pixi run --locked test
pixi run --locked verify-gpu
```

`verify-gpu` builds the Mojo redistribution executable and checks it against the NumPy version. On macOS this needs Xcode's Metal Toolchain: `xcodebuild -downloadComponent metalToolchain` ([Apple's guide](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components)). On Linux, see [Modular's GPU requirements](https://max.modular.com/gpu/hardware-compatibility/). Add `--cpu` to any run to use NumPy instead.

## Generating a world map

Download the 2025 WorldPop 1 km GeoTIFF, [`global_pop_2025_CN_1km_R2025A_v1.tif`](https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/0_Mosaicked/v1/1km/constrained/global_pop_2025_CN_1km_R2025A_v1.tif), to `data/raw/`. If it's missing, Poppyn prints the download command and stops.

```sh
pixi run --locked generate --width 7680 --pop-target 62500
```

`--width` is the map width in pixels, and the height follows from the projection. `--pop-target` is the number of people each bright pixel represents. Maps are written to a named directory under `data/output/v4/`. To use another GeoTIFF, pass its path as the first argument, optionally followed by an output directory.

Open lakes from Natural Earth are masked out before the population is grouped into map pixels, keeping the estimates along their shores. `pixi run --locked generate --help` lists every option, including the solver limits.

## Projections

`--projection geographic` is the default: a plain latitude and longitude grid. On a world map, population can spread across the antimeridian.

`--projection equal-area` uses the cylindrical equal-area projection [EPSG:6933](https://nsidc.org/data/user-resources/help-center/guide-ease-grids). Every pixel covers the same ground area, and north–south distances are squashed towards the poles.

`--projection equal-earth` uses the [Equal Earth](https://proj.org/en/stable/operations/projections/eqearth.html) projection, with its curved outline. The area outside the outline gets its own shade. A regional map is centred on the region's middle meridian and includes any population inside the projected rectangle.

`--projection lambert-azimuthal` centres a [Lambert Azimuthal Equal Area](https://proj.org/en/stable/operations/projections/laea.html) map on a city or region, so it needs `--slice`. City maps are 100 km square. Instead of `--width`, you can give `--pixel-size` in metres. For a city it must divide 100,000 exactly.

## Regions and cities

`--slice` picks a part of the world. It takes one of 15 regions such as `britain-and-ireland`, `japan` or `nile-valley`, a continental area such as `east-asia` or `africa`, or a city. `--help` lists the regions and areas, and their bounds are in [`poppyn/statics.py`](poppyn/statics.py).

```sh
pixi run --locked generate --slice east-asia --width 727 --pop-target 62500
```

Cities come from a bundled GeoNames catalogue and are matched offline, tolerating missing accents and small typos. When several cities share a name, the most populous wins. Add a region or country to choose another, as in `--slice "London, Ontario"`. Poppyn prints the city it matched, and maps about 50 km in each direction from it.

Add `--resolution 100m` to use the 100 m WorldPop country files. Poppyn works out which countries the crop touches, using Natural Earth map units, and prints a `curl` command for each missing file (and for the map units, the first time). A crop can cross borders: Buenos Aires uses both the Argentina and Uruguay files.

```sh
pixi run --locked generate --slice britain-and-ireland --resolution 100m \
  --projection lambert-azimuthal --pixel-size 500 --pop-target 2500
pixi run --locked generate --slice 'Buenos Aires' --resolution 100m --projection lambert-azimuthal \
  --width 1000 --pop-target 500 --annotated
```

## Rivers

With 100 m data, `--rivers PATH` masks OpenStreetMap river polygons from a local GeoJSON (or `.geojson.gz`) file, so populated banks stand out against the water. If the file is missing, Poppyn prints a command to download the polygons for the map area. For example, for London using [Geofabrik's Postpass](https://postpass.geofabrik.de/) service:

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

Keep the downloaded file to reproduce a map. `--report` records its name and checksum.

## Heatmaps, annotation and the cache

`--raw` exports a logarithmic heatmap of people per pixel before redistribution, which is handy for comparison. `--annotated` draws a title, the scale and the credits on the map. `--colour-nodata` gives inland areas without WorldPop coverage their own shade.

Population grids and solved maps are cached in `data/cache/`, so changing only the annotation or colours is quick. `--force-rerun` recomputes them. `--report PATH` writes the population accounting and timings as JSON.

## Data credits and licences

- Population: Bondarenko et al. (2025), WorldPop, University of Southampton. Global2 1 km, [DOI 10.5258/SOTON/WP00845](https://hub.worldpop.org/doi/10.5258/SOTON/WP00845), and 100 m, [DOI 10.5258/SOTON/WP00839](https://hub.worldpop.org/doi/10.5258/SOTON/WP00839). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Land, lakes and country map units: [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) v5.1.2, public domain.
- Place names and coordinates: © [GeoNames](https://download.geonames.org/export/dump/) `cities5000`, CC BY 4.0.
- River outlines: © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright). Annotated maps carry this credit; credit it alongside unannotated maps you publish.

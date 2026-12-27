# Ghost Fleet

Finds vessels that show up on satellite radar but not in AIS, the system ships use to broadcast
who and where they are. Radar images come from Sentinel-1. A hull with no matching broadcast is
flagged as a suspected ghost vessel.

A flag is a lead, not proof. Small boats are often not required to carry AIS, and reception has
gaps.

![The map of the demo, with one suspect open](docs/demo_map.png)

## Set up

You need Python 3.11 or newer. The demo and the tests need no accounts.

Windows (PowerShell):

```powershell
git clone https://github.com/broly5556-ship-it/Ghost-Fleet.git
cd Ghost-Fleet
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.cli demo --open
```

Linux or macOS:

```bash
git clone https://github.com/broly5556-ship-it/Ghost-Fleet.git
cd Ghost-Fleet
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.cli demo --open
```

The last command makes an invented radar scene, finds the ships in it, compares them with invented AIS,
checks the verdicts against the answer key and opens the map. `python -m pytest` runs the tests.

The commands below are written as `python`. Use the same `.venv` Python as above, or activate the
environment first.

## How it works

```mermaid
flowchart LR
    S1[Sentinel-1 radar image] --> D[Find ships]
    C[Coastline] --> D
    D --> M[Match]
    A[AIS positions] --> I[Work out where each ship<br>was at the moment of the image]
    I --> M
    M --> V[Verdict and risk score<br>for every ship]
    Z[Protected areas, economic zones,<br>platforms] --> V
    V --> O[Map, GeoJSON, CSV, Parquet]
    O --> P[(PostGIS, optional)]
```

A radar image shows every large metal object at sea. AIS shows only ships that broadcast. The program
moves each AIS ship to where it was at the second the image was taken, corrects for the sideways shift
that radar gives moving ships, and pairs the two. What is left over on the radar side is looked at more
closely before it is called a suspect.

## Commands

| Command | Does |
| --- | --- |
| `demo` | Everything, on an invented scene, offline |
| `ingest` | Downloads radar images and AIS |
| `detect` | Finds the ships in downloaded radar images |
| `match` | Compares them with AIS, and writes the map and tables |
| `run` | `ingest`, `detect` and `match` in one go |

```bash
python -m src.cli run --area kattegat --from 2026-06-08 --to 2026-06-12
```

`run` needs a free Sentinel Hub account, see [Live data](#live-data). To repeat one step with other
settings, without downloading again:

```bash
python -m src.cli detect data/scenes --area kattegat
python -m src.cli match data/scenes --area kattegat --min-confidence 0.8
```

Add `--help` to any command for all options, and `--verbose` before the command for the log of every
step.

**Areas.** `config/areas.yaml` has four, and you can add your own there:

| Name | Where | AIS |
| --- | --- | --- |
| `galapagos` | Inside the Galapagos Marine Reserve | Global Fishing Watch |
| `south-atlantic-squid` | Squid grounds off Argentina, around "mile 201". The season is roughly November to April | Global Fishing Watch |
| `los-angeles` | Approaches to Los Angeles and Long Beach | NOAA |
| `kattegat` | Between Denmark and Sweden | Denmark |

For a one-off box, use `--bbox WEST SOUTH EAST NORTH --ais SOURCE`.

## What you get

Each radar image gets a folder in `results/`:

| File | Holds |
| --- | --- |
| `map.html` | The map. One file, so it can be sent to someone else |
| `ships.csv`, `ships.parquet` | One row per ship, with its verdict and everything known about it |
| `detections.geojson` | Ships found on radar |
| `ais_positions.geojson` | Where each AIS ship was at the moment of the image |
| `matches.geojson` | Lines from each AIS ship to its hull on radar |
| `ghosts.geojson` | The suspects |
| `run.json` | Image, sources, settings and counts |
| `detections.json` | What `match` reads |

The GeoJSON files open in QGIS or on [geojson.io](https://geojson.io).

The demo prints this:

```
     14 radar targets, 11 of them at sea
      7 matched with a ship on AIS
      3 inconclusive
      4 suspected ghosts

   risk      latitude   longitude   length
   70.8      -1.85222   -92.13740     60 m
   51.8      -1.83588   -92.20573     66 m
   48.6      -1.73357   -92.22973     60 m
   42.6      -1.87470   -92.22913     30 m
```

- **At sea** means more than 150 m from land. The other three targets touch the coast, so they could be
  piers or rocks, and are inconclusive.
- **On the map**, green rings are matched ships, with a line to where AIS put them. Red pulsing markers
  are suspects, numbered from the highest risk. Yellow is inconclusive, and blue is on AIS only.
- **Click a suspect** for a close-up of the radar image, the risk points and the details. The first one
  is square because a ship went dark: number 200000009 stopped broadcasting three hours earlier and
  could have reached this spot. A dashed line leads to where it was last heard.

The map works offline, except for the satellite background.

## Verdicts

Every hull gets one verdict:

| Verdict | Meaning |
| --- | --- |
| `MATCHED_LEGAL` | An AIS ship was where this hull is |
| `SUSPECTED_GHOST` | Clearly a hull, in open water, and nothing on AIS can explain it |
| `DARK_EVENT_CORROBORATED` | The same, and a ship that could have got here stopped broadcasting over an hour earlier |
| `INCONCLUSIVE` | There may be a harmless explanation, given in `reason` |

`AIS_ONLY` is for the reverse: a ship on AIS that radar did not show.

**Score.** Suspects get 0 to 100 points, listed in `risk_factors`: confidence (25), length (20), went
dark (20), distance from shore (15), inside a protected area (15), inside an economic zone (5). The
score ranks what to look at first. It is not the chance that a ship is breaking the law.

**Zones.** Give polygon files with `--mpa` and `--eez`, or list them in `config/areas.yaml`. Official
boundaries are at [Protected Planet](https://www.protectedplanet.net/) and
[Marine Regions](https://www.marineregions.org/downloads.php). The Galapagos boundary that comes with
this project is approximate: everything within 40 nautical miles of a line around the islands. It is
not the legal boundary.

**Platforms and wind farms.** They look like ships without AIS. Give known positions with
`--structures`. When a command covers images from three or more days, whatever stays in one spot in at
least three of them is treated as fixed.

**Tried on real data.** In a Sentinel-1 image of Los Angeles from 18 April 2021, 59 clear hulls were more
than 1.5 km from the coast. 43 matched an AIS ship, 12 had a possible harmless explanation, and 4 were
left as suspects. One of those four was within 65 m of the same spot in all three images, so it is
probably moored there. The other three were there on that day only. What they are is not known.

## Live data

Copy `.env.example` to `.env` and fill in what you have. Git ignores `.env`.

| Source | Gives | Limits |
| --- | --- | --- |
| [Sentinel Hub on Copernicus Data Space](https://dataspace.copernicus.eu/) | Sentinel-1 VV and VH at 10 m | Free account with a monthly quota |
| [Danish Maritime Authority](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) | Raw AIS in Danish waters, no key needed | From March 2024, about 3 days late, about 600 MB per day |
| [NOAA Marine Cadastre](https://hub.marinecadastre.gov/pages/vesseltraffic) | Raw AIS in US coastal waters except Alaska, no key needed | From 2015, published months later, about 200 MB per day |
| [Global Fishing Watch API](https://globalfishingwatch.org/our-apis/) | One AIS position per vessel per hour on a 0.01° grid (about 1.1 km) | No speed or course, about 96 hours late |
| Spire Maritime (now Kpler) | Latest position of each vessel | Paid, being discontinued, no history |

**Radar images, from Sentinel Hub**

1. Register at [Copernicus Data Space](https://dataspace.copernicus.eu/). It is free.
2. Open the [dashboard](https://shapps.dataspace.copernicus.eu/dashboard/), then User Settings, then
   OAuth clients, and choose Create.
3. Copy the ID and the secret to `SH_CLIENT_ID` and `SH_CLIENT_SECRET` in `.env`. The secret is shown only
   once.

The free account has 10,000 processing units a month. Areas of about 1° by 1° and a few days at a time
use it sparingly.

**AIS, from Global Fishing Watch** (for `galapagos` and `south-atlantic-squid`)

1. [Register](https://globalfishingwatch.org/our-apis/tokens/signup). It is free for non-commercial use.
2. [Create a token](https://globalfishingwatch.org/our-apis/tokens) and copy it to `GFW_API_TOKEN` in `.env`.
3. If you publish results, credit Global Fishing Watch.

Downloads are kept in `data/` and reused, so repeating a run does not download them again. The daily files
in `data/ais_raw/` can be deleted once you are done with those dates.

Danish and US AIS come from receivers on land. More than about 40 nautical miles from the coast,
ships that are broadcasting normally may not be heard, so treat unmatched hulls there with care.

## Better detection

**Coastline.** Without `--coastline`, a public-domain coastline from Natural Earth is downloaded. It can be
off by a kilometre or more, so nothing within 1.5 km of it is called a suspect. To look closer to shore,
download the [OpenStreetMap land polygons](https://osmdata.openstreetmap.de/data/land-polygons.html)
(WGS84, split) and pass them with `--coastline`. The limit is then 150 m.

**CFAR or YOLO.** CFAR compares each pixel with the sea around it and works straight away. On 379
open-sea test images from OSSDD that played no part in tuning it, it found 1,649 of 1,664 labelled
ships (99%) and also reported 745 things that are not in the labels. Counting only confidence 0.9 and
up, it found 1,630 (98%) and reported 297 extra. Some extras are real small boats without AIS, which
the labels leave out. Images with land were not scored, because the dataset has no coastlines.

YOLO has to be trained first. Open the notebook
[in Colab](https://colab.research.google.com/github/broly5556-ship-it/Ghost-Fleet/blob/main/notebooks/train_yolo_sar.ipynb),
run it on a GPU, and put the resulting `best.pt` in `models/`. Then:

```bash
python -m pip install -r requirements-yolo.txt
python -m src.vision.benchmark --weights models/best.pt
```

and add `--detector yolo` to `detect` or `run`. Only load weights you trust, because a `.pt` file can run
code. Ultralytics is licensed AGPL-3.0, and the OSSDD labels are CC BY-NC-SA 4.0 (non-commercial).

## Database

To keep the results of many images together, load them into PostgreSQL with PostGIS:

```bash
createdb ghost_fleet
psql ghost_fleet -f sql/schema.sql
psql ghost_fleet -c "\copy verdict_import FROM 'results/synthetic/ships.csv' CSV HEADER"
```

Loading the same image again replaces its earlier rows. The view `ghost_hotspot` shows where suspects keep
turning up.

## Layout

```
src/
  contracts.py              Pydantic models shared by every stage
  config.py                 Settings from .env
  geo.py                    UTM, geodesic and SAR geometry
  logging_setup.py          Structured logging
  ingestion/
    ais_client.py           AISProvider, Global Fishing Watch, Spire
    sar_client.py           SARProvider, Sentinel Hub
    open_ais.py             Free raw AIS from Denmark and the US
    mock_provider.py        Synthetic data, replay from disk
    http.py                 Retries and backoff
    errors.py
  vision/
    detector.py             Detector interface, whole-scene detection, YOLO
    cfar_detector.py        CFAR, needs no training
    tiling.py               640 px overlapping chips, one box per ship across chips
    land_mask.py            Coastlines and the 150 m buffer
    georef.py               Pixels to latitude, longitude and metres
    preprocess.py           Decibels, normalisation, speckle
    labelled_data.py        OSSDD training and test images
    benchmark.py            CFAR against YOLO on labelled images
  matching/
    interpolator.py         Where each AIS ship was at the moment of the image
    matcher.py              Azimuth shift, match radius, one-to-one assignment
    classifier.py           A verdict for every ship, and the risk score
    zones.py                Protected areas and economic zones
    structures.py           Oil platforms and other fixed objects
  pipeline/
    areas.py                Named areas from config/areas.yaml
    runner.py               The stages, in order
    exporters.py            GeoJSON, CSV and Parquet
  viz/
    map_builder.py          The map, as one HTML file
    vendor/                 Leaflet and jQuery, so that the map opens offline
  cli.py                    The commands
config/
  areas.yaml                Area presets
  zones/                    Approximate boundary of the Galapagos reserve
sql/
  schema.sql                Optional PostgreSQL/PostGIS database
notebooks/
  train_yolo_sar.ipynb      Trains the YOLO weights on a free Colab GPU
tests/
```

## Rules the code follows

- A provider that cannot answer raises an error. It never returns an empty table, because "no AIS
  here" is exactly what makes a ship look like a ghost.
- An AIS archive with a hole at the time of the image is refused for the same reason.
- Distances are geodesic or in UTM metres, never in degrees.
- All times are UTC. `t_SAR` is the midpoint of the acquisition.
- Radar values are linear sigma0 with no speckle filter.
- No target on land or within 150 m of it is reported as a ship.

# Ghost Fleet

Finds vessels that show up on satellite radar but not in AIS, the system ships use to broadcast
who and where they are. Radar images come from Sentinel-1. A hull with no matching broadcast is
flagged as a suspected ghost vessel.

A flag is a lead, not proof. Small boats are often not required to carry AIS, and reception has
gaps.

**Status:** Phase 3 of 4. Data ingestion, ship detection and matching work. The map and the CLI come
next.

## Set up

You need Python 3.11 or newer. The tests and the synthetic data need no API keys.

Windows (PowerShell):

```powershell
git clone https://github.com/broly5556-ship-it/Ghost-Fleet.git
cd Ghost-Fleet
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

Linux or macOS:

```bash
git clone https://github.com/broly5556-ship-it/Ghost-Fleet.git
cd Ghost-Fleet
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
```

To write the synthetic scene to `data/synthetic/`, run `python -m src.ingestion.mock_provider`
with the same `.venv` Python.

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
notebooks/
  train_yolo_sar.ipynb      Trains the YOLO weights on a free Colab GPU
tests/
```

Phase 4 adds `src/pipeline/`, `src/viz/` and `src/cli.py`.

## Live data

Copy `.env.example` to `.env` and fill in what you have. Git ignores `.env`.

| Source | Gives | Limits |
| --- | --- | --- |
| [Sentinel Hub on Copernicus Data Space](https://dataspace.copernicus.eu/) | Sentinel-1 VV and VH at 10 m | Free account with a monthly quota |
| [Danish Maritime Authority](https://www.dma.dk/safety-at-sea/navigational-information/ais-data) | Raw AIS in Danish waters, no key needed | From March 2024, about 3 days late, about 600 MB per day |
| [NOAA Marine Cadastre](https://hub.marinecadastre.gov/pages/vesseltraffic) | Raw AIS in US coastal waters except Alaska, no key needed | From 2015, published months later, about 200 MB per day |
| [Global Fishing Watch API](https://globalfishingwatch.org/our-apis/) | One AIS position per vessel per hour on a 0.01° grid (about 1.1 km) | No speed or course, about 96 hours late |
| Spire Maritime (now Kpler) | Latest position of each vessel | Paid, being discontinued, no history |

```python
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.config import Settings
from src.contracts import BoundingBox, TimeWindow
from src.ingestion.mock_provider import ReplayAISProvider
from src.ingestion.open_ais import DanishAISProvider
from src.ingestion.sar_client import SentinelHubProvider

settings = Settings.from_env()
aoi = BoundingBox(west=11.4, south=56.0, east=11.8, north=56.2)  # Kattegat
dates = TimeWindow.around(datetime(2026, 6, 10, tzinfo=UTC), timedelta(days=3), timedelta(days=3))

sar = SentinelHubProvider.from_settings(settings, Path("data/scenes"))
ais = ReplayAISProvider(Path("data/ais_dma"), DanishAISProvider(Path("data/ais_raw")))
for scene in sar.fetch_scenes(aoi, dates):
    print(scene.t_sar, scene.orbit_direction, len(ais.fetch_for_scene(scene, aoi)), "AIS positions")
```

Answers are stored on disk and reused, so repeating a run does not download them again. The daily
files in `data/ais_raw/` can be deleted once you are done with those dates.

Danish and US AIS come from receivers on land. More than about 40 nautical miles from the coast,
ships that are broadcasting normally may not be heard, so treat unmatched hulls there with care.

## Finding ships

```python
from pathlib import Path

from src.ingestion.mock_provider import generate_synthetic_dataset
from src.vision.cfar_detector import CfarDetector
from src.vision.detector import detect_scene
from src.vision.land_mask import LandMask

data = generate_synthetic_dataset(Path("data/synthetic"))
land = LandMask.for_scene(data.scene, [data.land_path])
for ship in detect_scene(data.scene, CfarDetector(), land).ships:
    print(f"{ship.lat:.5f} {ship.lon:.5f} {ship.length_m:.0f} m, confidence {ship.confidence:.2f}")
```

**Coastline.** For real scenes, `natural_earth_files(Path("data/coastline"))` downloads a public-domain
coastline that works anywhere but can be off by a kilometre or more. Near the coast, use the
[OpenStreetMap land polygons](https://osmdata.openstreetmap.de/data/land-polygons.html) (WGS84,
split) instead, or buildings and piers will be reported as ships.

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

and use `YoloDetector(Path("models/best.pt"))` in place of `CfarDetector()`. Only load weights you
trust, because a `.pt` file can run code. Ultralytics is licensed AGPL-3.0, and the OSSDD labels are
CC BY-NC-SA 4.0 (non-commercial).

## Finding ghosts

```python
from datetime import timedelta
from pathlib import Path

from src.ingestion.mock_provider import ReplayAISProvider, generate_synthetic_dataset
from src.matching.classifier import cross_reference
from src.vision.cfar_detector import CfarDetector
from src.vision.detector import detect_scene
from src.vision.land_mask import LandMask

data = generate_synthetic_dataset(Path("data/synthetic"))
land = LandMask.for_scene(data.scene, [data.land_path])
hulls = detect_scene(data.scene, CfarDetector(), land)
# Several hours of AIS before the image, to notice ships that stopped broadcasting.
ais = ReplayAISProvider(data.directory).fetch_for_scene(data.scene, lookback=timedelta(hours=11))
for result in cross_reference(data.scene, hulls, ais, land):
    print(
        result.category, result.mmsi or result.dark_event_mmsi, result.reason, result.risk_factors
    )
```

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

**Zones.** Pass `zones=Zones.from_files({ZoneKind.MPA: [...], ZoneKind.EEZ: [...]})` with polygon files,
for example from [Protected Planet](https://www.protectedplanet.net/) and
[Marine Regions](https://www.marineregions.org/downloads.php).

**Platforms and wind farms.** They look like ships without AIS. Pass `structures=` with known positions
(`structures_from_files`) or with whatever stays in one spot over three or more earlier images
(`recurring_targets`). Without this they are reported as ghosts.

**Tried on real data.** In a Sentinel-1 image of Los Angeles from 18 April 2021, 59 clear hulls were more
than 1.5 km from the coast. 43 matched an AIS ship, 12 had a possible harmless explanation, and 4 were
left as suspects. One of those four was within 65 m of the same spot in all three images, so it is
probably moored there. The other three were there on that day only. What they are is not known.

## Rules the code follows

- A provider that cannot answer raises an error. It never returns an empty table, because "no AIS
  here" is exactly what makes a ship look like a ghost.
- An AIS archive with a hole at the time of the image is refused for the same reason.
- Distances are geodesic or in UTM metres, never in degrees.
- All times are UTC. `t_SAR` is the midpoint of the acquisition.
- Radar values are linear sigma0 with no speckle filter.
- No target on land or within 150 m of it is reported as a ship.

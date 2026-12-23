# Ghost Fleet

Finds vessels that show up on satellite radar but not in AIS, the system ships use to broadcast
who and where they are. Radar images come from Sentinel-1. A hull with no matching broadcast is
flagged as a suspected ghost vessel.

A flag is a lead, not proof. Small boats are often not required to carry AIS, and reception has
gaps.

**Status:** Phase 1 of 4, data ingestion. Detection, matching, the map and the CLI come next.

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
    mock_provider.py        Synthetic data, replay from disk
    http.py                 Retries and backoff
    errors.py
tests/
```

Later phases add `src/vision/`, `src/matching/`, `src/pipeline/`, `src/viz/` and `src/cli.py`.

## Live data

Copy `.env.example` to `.env` and fill in what you have. Git ignores `.env`.

| Source | Gives | Limits |
| --- | --- | --- |
| [Sentinel Hub on Copernicus Data Space](https://dataspace.copernicus.eu/) | Sentinel-1 VV and VH at 10 m | Free account with a monthly quota |
| [Global Fishing Watch API](https://globalfishingwatch.org/our-apis/) | One AIS position per vessel per hour on a 0.01° grid (about 1.1 km) | No speed or course, about 96 hours late |
| Spire Maritime (now Kpler) | Latest position of each vessel | Paid, being discontinued, no history |

```python
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.config import Settings
from src.contracts import BoundingBox, TimeWindow
from src.ingestion.ais_client import GlobalFishingWatchProvider
from src.ingestion.mock_provider import ReplayAISProvider
from src.ingestion.sar_client import SentinelHubProvider

settings = Settings.from_env()
aoi = BoundingBox(west=-91.2, south=-1.5, east=-91.0, north=-1.3)
dates = TimeWindow.around(datetime(2026, 3, 15, tzinfo=UTC), timedelta(days=7), timedelta(days=7))

sar = SentinelHubProvider.from_settings(settings, Path("data/scenes"))
ais = ReplayAISProvider(Path("data/ais_gfw"), GlobalFishingWatchProvider.from_settings(settings))
for scene in sar.fetch_scenes(aoi, dates):
    print(scene.t_sar, scene.orbit_direction, len(ais.fetch_for_scene(scene, aoi)), "AIS positions")
```

Answers are stored on disk and reused, so repeating a run does not download them again.

## Rules the code follows

- A provider that cannot answer raises an error. It never returns an empty table, because "no AIS
  here" is exactly what makes a ship look like a ghost.
- Distances are geodesic or in UTM metres, never in degrees.
- All times are UTC. `t_SAR` is the midpoint of the acquisition.
- Radar values are linear sigma0 with no speckle filter.

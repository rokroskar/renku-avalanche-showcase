"""Geodata for the danger map: SLF warning regions and IMIS station locations.

* Warning regions: the Swiss micro-regions of the European Avalanche Warning Services (EAWS),
  https://regions.avalanches.org (source: https://gitlab.com/eaws/eaws-regions, CC BY 4.0).
  Their IDs are ``CH-<sector_id>``, matching the ``sector_id`` column of the dataset.
* Stations: the public SLF measurement API, https://measurement-api.slf.ch (code, lon, lat, elevation).

The training job downloads both and stores them with every run (``geo/``), so the app needs no
internet access and the map matches the run it shows.
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS_URL = "https://regions.avalanches.org/micro-regions/CH_micro-regions.geojson.json"
REGION_NAMES_URLS = [
    "https://regions.avalanches.org/micro-regions_names/en.json",
    "https://gitlab.com/eaws/eaws-regions/-/raw/master/public/micro-regions_names/en.json",
]
STATIONS_URL = "https://measurement-api.slf.ch/public/api/imis/stations"
ATTRIBUTION = "Regions © EAWS (CC BY 4.0) · Stations © WSL-SLF IMIS"


def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "renku-avalanche-showcase"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch(out_dir: Path | str, log=print) -> Path | None:
    """Download regions, region names and stations into ``out_dir``. Returns the dir, or None if offline."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        regions = json.loads(_get(REGIONS_URL))
        (out_dir / "ch_micro_regions.geojson").write_text(json.dumps(regions))
        stations = pd.DataFrame(json.loads(_get(STATIONS_URL)))
        stations.to_csv(out_dir / "imis_stations.csv", index=False)
    except Exception as e:  # no internet: the map is optional
        log(f"Could not download geodata ({e}); the danger map will be unavailable.")
        return None
    names = {}
    for url in REGION_NAMES_URLS:
        try:
            raw = json.loads(_get(url))
            names = {k: v for k, v in raw.items() if k.startswith("CH-")}
            break
        except Exception:
            continue
    (out_dir / "region_names.json").write_text(json.dumps(names, ensure_ascii=False))
    log(f"Geodata: {len(regions['features'])} regions, {len(stations)} stations, {len(names)} region names -> {out_dir}")
    return out_dir


class GeoData:
    def __init__(self, geo_dir: Path | str):
        geo_dir = Path(geo_dir)
        self.regions = json.loads((geo_dir / "ch_micro_regions.geojson").read_text())
        self.stations = pd.read_csv(geo_dir / "imis_stations.csv")
        names_file = geo_dir / "region_names.json"
        self.names = json.loads(names_file.read_text()) if names_file.exists() else {}
        self.region_ids = [f["properties"]["id"] for f in self.regions["features"]]
        self.centroids = {f["properties"]["id"]: _centroid(f["geometry"]) for f in self.regions["features"]}

    def name(self, region_id: str) -> str:
        return self.names.get(region_id, region_id)


def find(*dirs) -> GeoData | None:
    for d in dirs:
        if d and (Path(d) / "ch_micro_regions.geojson").exists() and (Path(d) / "imis_stations.csv").exists():
            return GeoData(d)
    return None


def region_id(sector) -> str | None:
    try:
        return f"CH-{int(sector)}"
    except (TypeError, ValueError):
        return None


def _centroid(geometry) -> tuple[float, float]:
    """Mean of the outer-ring vertices: good enough to find neighbouring regions."""
    polys = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    pts = np.array([pt[:2] for poly in polys for pt in poly[0]])
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def _km(a, b) -> float:
    (lon1, lat1), (lon2, lat2) = a, b
    x = math.radians(lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    y = math.radians(lat2 - lat1)
    return 6371 * math.hypot(x, y)


def regional_levels(day: pd.DataFrame, geo: GeoData, column: str, max_fill_km: float = 40) -> pd.DataFrame:
    """Danger level per warning region for one day.

    Regions with stations get the highest level among their stations, which mirrors the bulletin's
    rating of a region's most exposed (high-elevation) terrain. Regions without a station take the
    level of the nearest rated region within ``max_fill_km`` and are flagged as ``filled``.
    """
    d = day.assign(region=day["sector_id"].map(region_id)).dropna(subset=["region"])
    rated = d.groupby("region").agg(level=(column, "max"), stations=(column, "size"))
    rows = []
    for rid in geo.region_ids:
        if rid in rated.index:
            rows.append(dict(region=rid, level=int(rated.at[rid, "level"]), stations=int(rated.at[rid, "stations"]), filled=False))
            continue
        best, dist = None, max_fill_km
        for other in rated.index:
            if other in geo.centroids:
                km = _km(geo.centroids[rid], geo.centroids[other])
                if km < dist:
                    best, dist = other, km
        if best is not None:
            rows.append(dict(region=rid, level=int(rated.at[best, "level"]), stations=0, filled=True))
    out = pd.DataFrame(rows, columns=["region", "level", "stations", "filled"])
    out["name"] = out["region"].map(geo.name)
    return out

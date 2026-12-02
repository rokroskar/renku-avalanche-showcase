"""Loading and preparing the SLF avalanche danger dataset (EnviDat DOI 10.16904/envidat.330).

The dataset is mounted into Renku sessions, jobs and apps by a DOI data connector.
Where it is mounted depends on the context (session working directory, app image, ...),
so this module discovers the CSV files instead of hard-coding a path. Set ``DATA_DIR``
to skip discovery.

Column names are also detected rather than hard-coded, so the same code works on both
files of the dataset (``data_rf1_forecast.csv`` and ``data_rf2_tidy.csv``).
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DOI = "10.16904/envidat.330"
DOI_URL = f"https://doi.org/{DOI}"
CITATION = (
    "Pérez-Guillén, C., Techel, F., Hendrick, M., Volpi, M., van Herwijnen, A., Olevski, T., "
    "Obozinski, G., Pérez-Cruz, F., Schweizer, J. (2022). Weather, snowpack and danger ratings "
    "data for automated avalanche danger level predictions. EnviDat. doi:10.16904/envidat.330"
)

FORECAST_PATTERN = "data_rf1*.csv"
TIDY_PATTERN = "data_rf2*.csv"

# Candidate names for the special columns, matched case-insensitively.
TARGET_CANDIDATES = ["dangerlevel", "danger_level", "dl", "danger", "forecast_danger_level"]
DATE_CANDIDATES = ["datum", "date", "day", "time", "datetime", "valid_date"]
STATION_CANDIDATES = ["station_code", "station", "stn", "station_id", "imis", "code"]

# Columns that are identifiers or come from the bulletin itself rather than from the weather station
# or snowpack model: `elevation_th` is the bulletin's elevation threshold of the danger level,
# `sector_id`/`warnreg` identify the warning region, `set` is the paper's train/test flag.
LEAKY_OR_ID_COLUMNS = {"elevation_th", "sector_id", "warnreg", "set"}

# Short descriptions of the most common IMIS / SNOWPACK variables (see the dataset's README for all of them).
FEATURE_LABELS = {
    "HN24": "new snow, last 24 h (cm)",
    "HN72_24": "new snow, last 3 days (cm)",
    "HN24_7d": "new snow, last 7 days (cm)",
    "HS_mod": "snow depth, modelled (cm)",
    "HS_meas": "snow depth, measured (cm)",
    "SWE": "snow water equivalent",
    "VW": "wind speed (m/s)",
    "VW_drift": "wind speed relevant for drifting snow (m/s)",
    "DW": "wind direction (°)",
    "wind_trans24": "wind-transported snow, last 24 h",
    "wind_trans24_3d": "wind-transported snow, last 3 days",
    "wind_trans24_7d": "wind-transported snow, last 7 days",
    "TA": "air temperature (°C)",
    "RH": "relative humidity (%)",
    "TSS_mod": "snow surface temperature, modelled (°C)",
    "ISWR": "incoming shortwave radiation (W/m²)",
    "Pen_depth": "skier penetration depth (cm)",
    "Sn": "natural stability index",
    "Ss": "skier stability index",
    "sk38_pwl": "SK38 stability of the persistent weak layer",
    "ccl_pwl": "critical crack length of the persistent weak layer",
    "MS_Snow": "snowfall mass (SNOWPACK mass balance)",
    "elevation_station": "station elevation (m)",
}


def feature_label(name: str) -> str:
    return f"{name} · {FEATURE_LABELS[name]}" if name in FEATURE_LABELS else name


DANGER_LABELS = {1: "1 – Low", 2: "2 – Moderate", 3: "3 – Considerable", 4: "4 – High / 5 – Very high"}
DANGER_COLORS = {1: "#ccff66", 2: "#ffff00", 3: "#ff9900", 4: "#ff0000"}


def _search_roots() -> list[Path]:
    roots = []
    for var in ("DATA_DIR", "RENKU_WORKING_DIR", "RENKU_MOUNT_DIR"):
        if os.environ.get(var):
            roots.append(Path(os.environ[var]))
    here = Path(__file__).resolve()
    roots += [Path.cwd(), here.parents[2], here.parents[3], Path("/home/renku/work"), Path("/workspace"), Path.home()]
    seen, out = set(), []
    for r in roots:
        if r.exists() and r not in seen:
            seen.add(r)
            out.append(r)
    return out


def find_file(pattern: str) -> Path | None:
    """Find a dataset file by glob pattern, searching a few levels below each root."""
    for root in _search_roots():
        for depth in range(0, 4):
            hits = sorted(glob.glob(str(root / ("*/" * depth) / pattern)))
            if hits:
                return Path(hits[0])
    return None


def find_data_files() -> dict[str, Path | None]:
    return {"forecast": find_file(FORECAST_PATTERN), "tidy": find_file(TIDY_PATTERN)}


def _match(columns, candidates) -> str | None:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


@dataclass
class Schema:
    target: str
    date: str | None
    station: str | None
    features: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)


def detect_schema(df: pd.DataFrame) -> Schema:
    cols = list(df.columns)
    target = _match(cols, TARGET_CANDIDATES)
    if target is None:
        danger_cols = [c for c in cols if "danger" in c.lower()]
        if not danger_cols:
            raise ValueError(f"Could not find the danger level column among: {cols}")
        target = danger_cols[0]
    date = _match(cols, DATE_CANDIDATES)
    station = _match(cols, STATION_CANDIDATES)

    excluded = []
    features = []
    for c in cols:
        if c in (target, date, station):
            continue
        lc = c.lower()
        if lc in LEAKY_OR_ID_COLUMNS:
            excluded.append(c)
            continue
        # Anything describing the label itself (other danger ratings, nowcasts, ...) would leak.
        leaky = any(k in lc for k in ("danger", "nowcast", "forecast", "rating", "label", "unnamed"))
        if leaky or not pd.api.types.is_numeric_dtype(df[c]):
            excluded.append(c)
            continue
        if df[c].notna().mean() < 0.5 or df[c].nunique(dropna=True) <= 1:
            excluded.append(c)
            continue
        features.append(c)
    return Schema(target=target, date=date, station=station, features=features, excluded=excluded)


def season_of(dates: pd.Series) -> pd.Series:
    """Winter season label, e.g. 2018-11-15 and 2019-03-01 both belong to '2018-19'."""
    start_year = dates.dt.year - (dates.dt.month < 9).astype(int)
    return start_year.astype(str) + "-" + ((start_year + 1) % 100).astype(str).str.zfill(2)


def load(path: Path | str | None = None, which: str = "forecast") -> tuple[pd.DataFrame, Schema]:
    """Load one of the dataset files and return a cleaned frame plus its detected schema.

    Adds ``season`` (e.g. '2018-19') and ``danger`` (int 1-4, with 5 merged into 4) columns.
    """
    if path is None:
        path = find_data_files()[which]
        if path is None:
            raise FileNotFoundError(
                f"Could not find the {which} file of {DOI}. Is the data connector linked and mounted? "
                f"Searched below: {[str(r) for r in _search_roots()]}. Set DATA_DIR to point at it."
            )
    df = pd.read_csv(path, low_memory=False)
    schema = detect_schema(df)
    df = df[df[schema.target].notna()].copy()
    danger = pd.to_numeric(df[schema.target], errors="coerce")
    df = df[danger.between(1, 5)].copy()
    df["danger"] = danger[danger.between(1, 5)].astype(int).clip(upper=4)
    if schema.date:
        df[schema.date] = pd.to_datetime(df[schema.date], errors="coerce")
        df = df[df[schema.date].notna()]
        df["season"] = season_of(df[schema.date])
    df.attrs["source"] = str(path)
    return df, schema


def describe(df: pd.DataFrame, schema: Schema) -> str:
    lines = [
        f"source: {df.attrs.get('source')}",
        f"rows: {len(df):,}  columns: {df.shape[1]}",
        f"target: {schema.target}  date: {schema.date}  station: {schema.station}",
        f"features ({len(schema.features)}): {', '.join(schema.features)}",
        f"excluded ({len(schema.excluded)}): {', '.join(schema.excluded)}",
        "danger level counts: " + ", ".join(f"{k}: {v:,}" for k, v in df["danger"].value_counts().sort_index().items()),
    ]
    if "season" in df:
        lines.append(f"seasons: {df['season'].min()} … {df['season'].max()} ({df['season'].nunique()})")
    if schema.station:
        lines.append(f"stations: {df[schema.station].nunique()}")
    return "\n".join(lines)


def make_synthetic(n_stations: int = 40, seasons: range = range(1997, 2020), seed: int = 0) -> pd.DataFrame:
    """A small fake dataset with the same shape as the real one, for tests and offline development."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        days = pd.date_range(f"{s}-12-01", f"{s + 1}-04-15", freq="D")
        for st in range(n_stations):
            hs = np.clip(np.cumsum(rng.normal(1.0, 5, len(days))) + 80, 0, None)
            hn24 = np.clip(rng.gamma(0.6, 8, len(days)), 0, None)
            hn72 = pd.Series(hn24).rolling(3, min_periods=1).sum().to_numpy()
            wind = np.abs(rng.normal(4, 2, len(days)))
            ta = rng.normal(-6, 4, len(days))
            sk38 = np.clip(rng.lognormal(0, 0.4, len(days)) - 0.02 * hn72, 0.1, None)
            score = 0.04 * hn72 + 0.15 * wind - 0.8 * sk38 + 0.003 * hs + rng.normal(0, 0.6, len(days))
            dl = np.digitize(score, [-0.2, 1.2, 2.6, 4.0]) + 1
            for i, d in enumerate(days):
                rows.append(
                    dict(datum=d.date().isoformat(), station_code=f"ST{st:02d}", sector_id=1000 + st // 2, dangerLevel=int(min(dl[i], 5)),
                         HS_mod=hs[i], HN24=hn24[i], HN72_24=hn72[i], VW=wind[i], TA=ta[i], Sk38_pwl=sk38[i],
                         elevation_station=2000 + 20 * st)
                )
    return pd.DataFrame(rows)

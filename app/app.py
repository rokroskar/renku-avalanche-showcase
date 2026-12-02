"""Avalanche danger level app: model results dashboard + prediction API.

Serves on 0.0.0.0:$RENKU_SESSION_PORT (Renku apps) or :8000 locally.

* /            Gradio UI (results, held-out winter explorer, what-if predictor)
* /api/...     REST API (FastAPI): /api/health, /api/model, /api/predict, /docs for OpenAPI
* /gradio_api  Gradio API, usable with `gradio_client`
* /gradio_api/mcp/  MCP server exposing the predictor as a tool for AI assistants

Model loading: MODEL_DIR (e.g. a writable data connector the training job wrote to), then
the default output location. If no trained model is found the app trains a compact one
from the mounted dataset at startup, so the app always works.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avalanche import data as D  # noqa: E402
from avalanche import geo as G  # noqa: E402
from avalanche import model as M  # noqa: E402

LEVEL_NAMES = {1: "Low", 2: "Moderate", 3: "Considerable", 4: "High / Very high"}
LEVEL_COLORS = {1: "#9ccc65", 2: "#fdd835", 3: "#fb8c00", 4: "#e53935"}


# ----------------------------------------------------------------------------- model loading
def log_mounts():
    print(f"cwd={os.getcwd()} " + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith(("RENKU_", "MODEL_DIR", "DATA_DIR"))), flush=True)
    for root in D._search_roots():
        try:
            print(f"{root}: {sorted(p.name for p in root.iterdir())[:30]}", flush=True)
        except OSError as e:
            print(f"{root}: {e}", flush=True)
    log_model_dir()


def log_model_dir():
    """Walk MODEL_DIR below each search root and log what is visible at every level (mount debugging)."""
    md = os.environ.get("MODEL_DIR")
    if not md:
        return
    for root in ([Path("/")] if Path(md).is_absolute() else D._search_roots()):
        path = root
        for part in Path(md).parts:
            path = path / part
            if not path.exists():
                break
            try:
                entries = sorted(p.name for p in path.iterdir())
                print(f"[MODEL_DIR] {path}: {len(entries)} entries {entries[:12]}", flush=True)
            except OSError as e:
                print(f"[MODEL_DIR] {path}: {e!r}", flush=True)
                break


def load_or_train():
    log_mounts()
    model_dir = M.find_model_dir()
    if model_dir is not None:
        bundle, metrics, preds = M.load_artifacts(model_dir)
        return bundle, metrics, preds, f"Trained by the Renku job, loaded from `{model_dir}` (run {metrics['run_id']}).", model_dir
    print("No trained model found; training a compact model at startup.", flush=True)
    out = Path(os.environ.get("APP_CACHE_DIR", "/tmp/avalanche-model"))
    kwargs = dict(output_dir=out, models=["gradient_boosting"], max_rows=int(os.environ.get("APP_MAX_ROWS", 150_000)))
    note = "No job output found (set `MODEL_DIR`), so this compact model was trained when the app started."
    try:
        M.train(**kwargs, log=lambda m: print(m, flush=True))
    except FileNotFoundError as e:
        print(f"{e}\nFalling back to synthetic data.", flush=True)
        tmp = Path("/tmp/synthetic_rf1.csv")
        D.make_synthetic(n_stations=20).to_csv(tmp, index=False)
        df, schema = D.load(tmp)
        M.train(**kwargs, df=df, schema=schema, log=lambda m: print(m, flush=True))
        note = "⚠️ Dataset not mounted: showing a model trained on SYNTHETIC data."
    bundle, metrics, preds = M.load_artifacts(out / "latest")
    return bundle, metrics, preds, note, out / "latest"


def _install(bundle, metrics, preds, note, model_dir=None):
    """Make a model the active one. Module-level names are read by all handlers, so swapping them reloads the app."""
    global BUNDLE, METRICS, PREDS, MODEL_NOTE, MODEL, FEATURES, MEDIANS, RANGES, CLASSES, IMPORTANCE, SCHEMA, STATION, DATE, GEO
    BUNDLE, METRICS, PREDS, MODEL_NOTE = bundle, metrics, preds, note
    GEO = G.find(Path(model_dir) / "geo" if model_dir else None)
    if GEO is None and preds is not None and "sector_id" in preds:
        # Older runs carry no geodata: try to download it now.
        cache = Path(os.environ.get("APP_CACHE_DIR", "/tmp/avalanche-model")) / "geo"
        GEO = G.find(cache) or (G.GeoData(cache) if G.fetch(cache) else None)
    print(f"Map: {'available' if GEO is not None and preds is not None and 'sector_id' in preds else 'unavailable'}", flush=True)
    MODEL = bundle["model"]
    FEATURES, MEDIANS, RANGES, CLASSES = bundle["features"], bundle["medians"], bundle["ranges"], bundle["classes"]
    IMPORTANCE = pd.DataFrame(metrics["importance"])
    SCHEMA = bundle["schema"]
    STATION, DATE = SCHEMA.get("station"), SCHEMA.get("date")
    if PREDS is not None and DATE and DATE in PREDS:
        PREDS[DATE] = pd.to_datetime(PREDS[DATE])
    print(f"Active model: {metrics['best_model']} run {metrics['run_id']}", flush=True)


def reload_if_newer() -> str:
    """Load the newest job output if it differs from the active model (e.g. after a new training run)."""
    model_dir = M.find_model_dir()
    if model_dir is None:
        return f"No job output found; keeping run {METRICS['run_id']}."
    try:
        run_id = json.loads((model_dir / "metrics.json").read_text())["run_id"]
        if run_id == METRICS["run_id"]:
            return f"Already serving the newest run ({run_id})."
        bundle, metrics, preds = M.load_artifacts(model_dir)
    except Exception as e:  # a run may be half-written while the job copies it
        return f"Could not load {model_dir}: {e}"
    _install(bundle, metrics, preds, f"Trained by the Renku job, loaded from `{model_dir}` (run {run_id}).", model_dir)
    return f"Loaded run {run_id} from {model_dir}. Reload the page to refresh the charts."


def _watch(interval: int = int(os.environ.get("RELOAD_INTERVAL", 300))):
    checks = 0
    while True:
        time.sleep(interval)
        checks += 1
        try:
            msg = reload_if_newer()
            if msg.startswith("Loaded") or msg.startswith("Could not"):
                print(msg, flush=True)
            elif msg.startswith("No job output") and checks % 12 == 1:  # about hourly
                print(msg, flush=True)
                log_model_dir()
        except Exception as e:
            print(f"reload check failed: {e}", flush=True)


_install(*load_or_train())
# Slider inputs are fixed when the page is built; they keep the feature names of the first model.
TOP = [f for f in IMPORTANCE["feature"].head(8) if f in FEATURES]
threading.Thread(target=_watch, daemon=True).start()


def predict_rows(rows: list[dict]) -> list[dict]:
    X = pd.DataFrame([{f: r.get(f, MEDIANS.get(f)) for f in FEATURES} for r in rows], columns=FEATURES).astype(float)
    proba = MODEL.predict_proba(X)
    out = []
    for p in proba:
        lvl = int(CLASSES[int(np.argmax(p))])
        out.append({"danger_level": lvl, "label": LEVEL_NAMES[lvl],
                    "probabilities": {str(c): round(float(v), 4) for c, v in zip(CLASSES, p)}})
    return out


# ----------------------------------------------------------------------------- figures
def fig_confusion(name: str):
    cm = np.array(METRICS["models"][name]["test"]["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    labels = ["1", "2", "3", "4+"]
    fig = px.imshow(cmn, x=labels, y=labels, color_continuous_scale="Blues", zmin=0, zmax=1, text_auto=".2f",
                    labels=dict(x="Predicted", y="Bulletin (actual)", color="Share of row"))
    fig.update_layout(title=f"Confusion matrix — {name.replace('_', ' ')}", height=420, margin=dict(t=50, l=10, r=10, b=10))
    return fig


def fig_models():
    rows = []
    for name, r in METRICS["models"].items():
        for split_name in ("test", "test_tidy"):
            if split_name in r:
                rows += [{"model": name.replace("_", " "), "metric": m, "split": "all bulletin labels" if split_name == "test" else "quality-controlled labels", "value": r[split_name][m]}
                         for m in ("accuracy", "macro_f1", "within_one_level")]
    fig = px.bar(pd.DataFrame(rows), x="metric", y="value", color="model", barmode="group", facet_col="split",
                 text_auto=".2f", range_y=[0, 1])
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    ref = METRICS.get("paper_reference", {}).get("rf1_accuracy_on_tidy")
    if ref:
        fig.add_hline(y=ref, line_dash="dot", annotation_text=f"paper RF #1 accuracy ({ref:.2f})", annotation_position="bottom right")
    fig.update_layout(title="Held-out winters: model comparison", height=420, margin=dict(t=60, l=10, r=10, b=10))
    return fig


def fig_importance():
    top = IMPORTANCE.head(15).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["importance"], y=[D.feature_label(f) for f in top["feature"]], orientation="h",
                           error_x=dict(type="data", array=top["std"]), marker_color="#4c78a8"))
    fig.update_layout(title="What drives the prediction? (permutation importance)", xaxis_title="drop in macro-F1 when shuffled",
                      height=480, margin=dict(t=50, l=10, r=10, b=10))
    return fig


def fig_by_season():
    rows = [{"model": n.replace("_", " "), "season": s, "accuracy": a}
            for n, r in METRICS["models"].items() for s, a in r.get("accuracy_by_season", {}).items()]
    if not rows:
        return go.Figure()
    fig = px.bar(pd.DataFrame(rows), x="season", y="accuracy", color="model", barmode="group", text_auto=".2f", range_y=[0, 1])
    fig.update_layout(title="Accuracy per held-out winter", height=360, margin=dict(t=50, l=10, r=10, b=10))
    return fig


def fig_class_balance():
    cc = METRICS["dataset"]["class_counts"]
    df = pd.DataFrame({"level": [LEVEL_NAMES[int(k)] for k in cc], "rows": list(cc.values()), "k": [int(k) for k in cc]})
    fig = px.bar(df, x="level", y="rows", color="level", color_discrete_map={LEVEL_NAMES[k]: c for k, c in LEVEL_COLORS.items()})
    fig.update_layout(title="Danger levels in the dataset", showlegend=False, height=360, margin=dict(t=50, l=10, r=10, b=10))
    return fig


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def station_timeline(station: str, season: str | None = None):
    if PREDS is None or not STATION or not station:
        return go.Figure(), ""
    d = PREDS[PREDS[STATION] == station]
    if season and "season" in d:
        d = d[d["season"] == season]
    d = d.sort_values(DATE) if DATE else d
    x = d[DATE] if DATE else np.arange(len(d))
    fig = go.Figure()
    # Model probabilities as a stacked band on the primary axis...
    for c in CLASSES:
        if f"p{c}" in d:
            fig.add_trace(go.Scatter(x=x, y=d[f"p{c}"], stackgroup="p", name=f"P(level {c})", mode="none",
                                     fillcolor=_rgba(LEVEL_COLORS[c], 0.45), hoverinfo="skip"))
    # ...and the danger levels on an overlaid axis, drawn on top.
    fig.add_trace(go.Scatter(x=x, y=d["actual"], mode="lines", line=dict(shape="hv", color="black", width=2.5), name="Bulletin", yaxis="y2"))
    fig.add_trace(go.Scatter(x=x, y=d["predicted"], mode="markers", marker=dict(size=6, color="#1f4e79", symbol="circle-open"),
                             name="Model", yaxis="y2"))
    fig.update_layout(
        title=f"Station {station}{' · winter ' + season if season else ''}: bulletin vs model", height=460,
        margin=dict(t=50, l=10, r=10, b=10),
        yaxis=dict(title="Model probability", range=[0, 1], side="right", showgrid=False),
        yaxis2=dict(title="Danger level", range=[0.5, 4.5], tickvals=[1, 2, 3, 4], overlaying="y", side="left"),
        legend=dict(orientation="h", y=-0.15),
    )
    if not len(d):
        return fig, "No data for this selection."
    acc = (d["actual"] == d["predicted"]).mean()
    within = (abs(d["actual"] - d["predicted"]) <= 1).mean()
    return fig, f"**{len(d)} days** at {station} — the model matches the bulletin on **{acc:.0%}** of days and is within one level on **{within:.0%}**."


def day_overview(day: str):
    if PREDS is None or not DATE or not day:
        return go.Figure()
    d = PREDS[PREDS[DATE].dt.strftime("%Y-%m-%d") == day]
    long = pd.concat([d["actual"].value_counts().rename("Bulletin"), d["predicted"].value_counts().rename("Model")], axis=1).fillna(0)
    long = long.reindex(CLASSES, fill_value=0).reset_index(names="level").melt(id_vars="level", var_name="source", value_name="stations")
    fig = px.bar(long, x="level", y="stations", color="source", barmode="group")
    fig.update_layout(title=f"{day}: danger levels across {len(d)} stations", height=360, xaxis=dict(tickvals=CLASSES),
                      margin=dict(t=50, l=10, r=10, b=10))
    return fig


# ----------------------------------------------------------------------------- danger map
MAP_LAYERS = ["Model prediction", "Avalanche bulletin", "Difference (model − bulletin)"]
_DISCRETE = [[0, LEVEL_COLORS[1]], [0.25, LEVEL_COLORS[1]], [0.25, LEVEL_COLORS[2]], [0.5, LEVEL_COLORS[2]],
             [0.5, LEVEL_COLORS[3]], [0.75, LEVEL_COLORS[3]], [0.75, LEVEL_COLORS[4]], [1, LEVEL_COLORS[4]]]
_DIFF = [[0, "#2166ac"], [0.5, "#f7f7f7"], [1, "#b2182b"]]


def map_available() -> bool:
    return GEO is not None and PREDS is not None and "sector_id" in PREDS and DATE in PREDS


def _fmt(v, unit="", nd=0):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}{unit}"


def danger_map(day: str, layer: str, show_stations: bool = True):
    if not map_available():
        return go.Figure(), "The map needs a training run with geodata (re-run the training job with internet access)."
    if not day:
        return go.Figure(), ""
    d = PREDS[PREDS[DATE].dt.strftime("%Y-%m-%d") == day]
    model_r = G.regional_levels(d, GEO, "predicted")
    bull_r = G.regional_levels(d, GEO, "actual")
    fig = go.Figure()
    if layer.startswith("Difference"):
        r = model_r.merge(bull_r[["region", "level"]], on="region", suffixes=("", "_bulletin"))
        r["diff"] = r["level"] - r["level_bulletin"]
        fig.add_trace(go.Choroplethmap(
            geojson=GEO.regions, locations=r["region"], featureidkey="properties.id", z=r["diff"], zmin=-2, zmax=2,
            colorscale=_DIFF, marker_opacity=0.7, marker_line_width=0.6, marker_line_color="white",
            customdata=np.stack([r["name"], r["level"], r["level_bulletin"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>model %{customdata[1]} · bulletin %{customdata[2]}<extra></extra>",
            colorbar=dict(title="model − bulletin", tickvals=[-2, -1, 0, 1, 2], len=0.6),
        ))
    else:
        r = model_r if layer.startswith("Model") else bull_r
        other = (bull_r if layer.startswith("Model") else model_r).set_index("region")["level"]
        for filled in (False, True):
            sub = r[r["filled"] == filled]
            if sub.empty:
                continue
            fig.add_trace(go.Choroplethmap(
                geojson=GEO.regions, locations=sub["region"], featureidkey="properties.id", z=sub["level"],
                zmin=0.5, zmax=4.5, colorscale=_DISCRETE, marker_opacity=0.35 if filled else 0.72,
                marker_line_width=0.6, marker_line_color="white", showscale=not filled,
                customdata=np.stack([sub["name"], sub["stations"], sub["region"].map(other).fillna(0).astype(int),
                                     ["nearest region" if filled else "" for _ in range(len(sub))]], axis=1),
                hovertemplate=("<b>%{customdata[0]}</b><br>level %{z} " + ("(filled from %{customdata[3]})" if filled else "from %{customdata[1]} station(s)")
                               + "<br>" + ("bulletin" if layer.startswith("Model") else "model") + ": %{customdata[2]}<extra></extra>"),
                colorbar=dict(title="Danger level", tickvals=[1, 2, 3, 4], ticktext=["1 Low", "2 Moderate", "3 Considerable", "4+ High"], len=0.6),
                name="filled" if filled else "rated",
            ))
    if show_stations and STATION:
        st = d.merge(GEO.stations.rename(columns={"code": STATION}), on=STATION, how="inner")
        if len(st):
            new3 = st["HN72_24"].fillna(0).clip(lower=0) if "HN72_24" in st else pd.Series(0, index=st.index)
            size = 7 + 2.2 * np.sqrt(new3.to_numpy())
            lvl = st["predicted"] if not layer.startswith("Avalanche") else st["actual"]
            text = [
                f"<b>{r.get('label', r[STATION])}</b> ({r[STATION]}, {_fmt(r.get('elevation', r.get('elevation_station')), ' m')})<br>"
                f"model <b>{int(r['predicted'])}</b> · bulletin <b>{int(r['actual'])}</b> · P(≥3) {(r.get('p3', 0) + r.get('p4', 0)):.0%}<br>"
                f"new snow 24 h / 3 d / 7 d: {_fmt(r.get('HN24'), ' cm')} / {_fmt(r.get('HN72_24'), ' cm')} / {_fmt(r.get('HN24_7d'), ' cm')}<br>"
                f"snow depth {_fmt(r.get('HS_mod'), ' cm')} · wind {_fmt(r.get('VW'), ' m/s', 1)} · air {_fmt(r.get('TA'), ' °C', 1)}"
                for _, r in st.iterrows()
            ]
            fig.add_trace(go.Scattermap(lat=st["lat"], lon=st["lon"], mode="markers", hoverinfo="skip", showlegend=False,
                                        marker=dict(size=size + 3, opacity=0.9, color="#333")))
            fig.add_trace(go.Scattermap(lat=st["lat"], lon=st["lon"], mode="markers", text=text, hoverinfo="text", showlegend=False,
                                        marker=dict(size=size, opacity=1, color=[LEVEL_COLORS[int(v)] for v in lvl])))
    fig.update_layout(
        map=dict(style=os.environ.get("MAP_STYLE", "carto-positron"), center=dict(lat=46.72, lon=8.25), zoom=6.6),
        margin=dict(t=0, l=0, r=0, b=0), height=640, uirevision="ch-map", showlegend=False,
    )
    rated = model_r[~model_r["filled"]].merge(bull_r[~bull_r["filled"]][["region", "level"]], on="region", suffixes=("_m", "_b"))
    agree = (rated["level_m"] == rated["level_b"]).mean() if len(rated) else float("nan")
    within = ((rated["level_m"] - rated["level_b"]).abs() <= 1).mean() if len(rated) else float("nan")
    top = model_r.sort_values("level", ascending=False)
    hi = top[top["level"] == top["level"].max()]["name"].tolist() if len(top) else []
    summary = (f"**{pd.Timestamp(day):%A %d %B %Y}** · {len(d)} stations · {len(rated)} rated regions — "
               f"the model matches the bulletin in **{agree:.0%}** of regions (within one level in **{within:.0%}**). "
               f"Highest predicted level **{int(top['level'].max()) if len(top) else '–'}** in: {', '.join(hi[:8])}{' …' if len(hi) > 8 else ''}.")
    return fig, summary


def step_day(day: str, delta: int):
    days_ = MAP_DAYS
    if not days_:
        return day
    i = days_.index(day) if day in days_ else 0
    return days_[max(0, min(len(days_) - 1, i + delta))]


# ----------------------------------------------------------------------------- what-if predictor
def predict(*values):
    """Predict the dry-snow avalanche danger level (1-4) from the most important weather and snowpack features.

    Features that are not given are set to their median in the training data.
    """
    r = predict_rows([dict(zip(TOP, values))])[0]
    df = pd.DataFrame({"level": [f"{c} – {LEVEL_NAMES[c]}" for c in CLASSES], "probability": [r["probabilities"][str(c)] for c in CLASSES]})
    fig = px.bar(df, x="level", y="probability", color="level", range_y=[0, 1],
                 color_discrete_map={f"{c} – {LEVEL_NAMES[c]}": LEVEL_COLORS[c] for c in CLASSES})
    fig.update_layout(showlegend=False, height=320, margin=dict(t=20, l=10, r=10, b=10))
    color = LEVEL_COLORS[r["danger_level"]]
    label = f"<div style='background:{color};padding:16px;border-radius:8px;text-align:center;font-size:1.6em;color:#111'><b>Danger level {r['danger_level']}</b> — {r['label']}</div>"
    return label, fig


# ----------------------------------------------------------------------------- UI
def header_md() -> str:
    best = METRICS["models"][METRICS["best_model"]]
    ds = METRICS["dataset"]
    return f"""
# 🏔️ Avalanche danger level forecasting
Predicting the Swiss avalanche bulletin's **dry-snow danger level** from automated weather station
measurements and SNOWPACK simulations at {ds.get('rows', 0):,} station-days.
Data: SLF / EnviDat, [doi:{D.DOI}]({D.DOI_URL}) · Built and served with [Renku](https://renkulab.io).

| Best model | Accuracy | Macro-F1 | Within ±1 level | Held-out winters |
|---|---|---|---|---|
| {METRICS['best_model'].replace('_', ' ')} | {best['test']['accuracy']:.1%} | {best['test']['macro_f1']:.2f} | {best['test']['within_one_level']:.1%} | {', '.join(ds.get('test_seasons', [])) or 'random 20%'} |

<small>{MODEL_NOTE}</small>
"""


def dashboard():
    return header_md(), fig_models(), fig_confusion(METRICS["best_model"]), fig_importance(), fig_by_season(), fig_class_balance()


# ----------------------------------------------------------------------------- tools for API / MCP clients
NAMED_INPUTS = {  # tool argument -> dataset column
    "new_snow_24h_cm": "HN24",
    "new_snow_3d_cm": "HN72_24",
    "new_snow_7d_cm": "HN24_7d",
    "snow_depth_cm": "HS_mod",
    "wind_speed_ms": "VW",
    "air_temperature_c": "TA",
    "relative_humidity_pct": "RH",
    "skier_penetration_depth_cm": "Pen_depth",
}


def predict_danger_level(
    new_snow_24h_cm: float | None = None,
    new_snow_3d_cm: float | None = None,
    new_snow_7d_cm: float | None = None,
    snow_depth_cm: float | None = None,
    wind_speed_ms: float | None = None,
    air_temperature_c: float | None = None,
    relative_humidity_pct: float | None = None,
    skier_penetration_depth_cm: float | None = None,
) -> dict:
    """Predict the Swiss dry-snow avalanche danger level (1 Low, 2 Moderate, 3 Considerable, 4 High/Very high) at an automated weather station.

    The model was trained on 20+ winters of IMIS weather-station data and SNOWPACK simulations labelled with the
    Swiss avalanche bulletin (SLF, EnviDat doi:10.16904/envidat.330). Leave out anything you don't know; missing
    inputs are set to their typical (median) winter value. This is a research demo, not an avalanche forecast:
    always check the official bulletin at https://www.slf.ch before going into avalanche terrain.

    Args:
        new_snow_24h_cm: New snow in the last 24 hours, in cm.
        new_snow_3d_cm: New snow in the last 3 days, in cm.
        new_snow_7d_cm: New snow in the last 7 days, in cm.
        snow_depth_cm: Total snow depth, in cm.
        wind_speed_ms: Mean wind speed, in m/s.
        air_temperature_c: Mean air temperature, in °C.
        relative_humidity_pct: Mean relative humidity, in %.
        skier_penetration_depth_cm: Depth a skier sinks into the snowpack, in cm.

    Returns:
        The predicted danger level, its name, the probability of each level, and which inputs were used.
    """
    given = dict(new_snow_24h_cm=new_snow_24h_cm, new_snow_3d_cm=new_snow_3d_cm, new_snow_7d_cm=new_snow_7d_cm,
                 snow_depth_cm=snow_depth_cm, wind_speed_ms=wind_speed_ms, air_temperature_c=air_temperature_c,
                 relative_humidity_pct=relative_humidity_pct, skier_penetration_depth_cm=skier_penetration_depth_cm)
    row = {NAMED_INPUTS[k]: float(v) for k, v in given.items() if v is not None and NAMED_INPUTS[k] in FEATURES}
    result = predict_rows([row])[0]
    result["inputs_used"] = {k: v for k, v in given.items() if v is not None and NAMED_INPUTS[k] in FEATURES}
    result["model_run"] = METRICS["run_id"]
    return result


def get_model_info() -> dict:
    """Describe the avalanche danger model: data source, held-out test performance, the most important features and typical input values.

    Returns:
        Model name, training run, dataset citation, test accuracy / macro-F1, top features and median input values.
    """
    best = METRICS["models"][METRICS["best_model"]]
    return {
        "model": METRICS["best_model"], "run_id": METRICS["run_id"], "dataset": METRICS["dataset"]["citation"] if "citation" in METRICS["dataset"] else D.CITATION,
        "test_seasons": METRICS["dataset"].get("test_seasons"),
        "test_accuracy": round(best["test"]["accuracy"], 3), "test_macro_f1": round(best["test"]["macro_f1"], 3),
        "accuracy_within_one_level": round(best["test"]["within_one_level"], 3),
        "top_features": [{"feature": r["feature"], "description": D.FEATURE_LABELS.get(r["feature"], ""), "importance": round(r["importance"], 4)}
                         for r in METRICS["importance"][:10]],
        "typical_inputs": {k: round(float(MEDIANS[c]), 2) for k, c in NAMED_INPUTS.items() if c in MEDIANS},
    }

stations = sorted(PREDS[STATION].dropna().unique().tolist()) if PREDS is not None and STATION in PREDS else []
days = sorted(PREDS[DATE].dt.strftime("%Y-%m-%d").unique().tolist()) if PREDS is not None and DATE in PREDS else []
seasons = sorted(PREDS["season"].dropna().unique().tolist()) if PREDS is not None and "season" in PREDS else []
MAP_DAYS = days
MAP_DEFAULT_DAY = None
default_day = default_station = None
if days:
    # Open on the most dangerous day of the test winters, and the station with the most high-danger days.
    default_day = PREDS.groupby(PREDS[DATE].dt.strftime("%Y-%m-%d"))["actual"].mean().idxmax()
    MAP_DEFAULT_DAY = default_day
if stations:
    default_station = PREDS[PREDS["actual"] >= 3][STATION].value_counts().idxmax() if (PREDS["actual"] >= 3).any() else stations[0]

with gr.Blocks(title="Avalanche danger level — Renku showcase") as demo:
    header_box = gr.Markdown(header_md())
    with gr.Tabs():
        with gr.Tab("🗺️ Danger map"):
            gr.Markdown("Danger level per SLF warning region for a day of the held-out winters, from the model or from the published bulletin. "
                        "Circles are IMIS stations (size = new snow over 3 days); hover for measurements. Regions without a station take the level "
                        "of the nearest rated region and are drawn paler. Research demo, **not an avalanche forecast**: check [the SLF bulletin](https://www.slf.ch) / White Risk.")
            with gr.Row():
                prev_btn = gr.Button("◀ previous day", size="sm", scale=1)
                map_day = gr.Dropdown(MAP_DAYS, value=MAP_DEFAULT_DAY, label="Day", scale=3)
                next_btn = gr.Button("next day ▶", size="sm", scale=1)
                map_layer = gr.Radio(MAP_LAYERS, value=MAP_LAYERS[0], label="Show", scale=5)
                map_st = gr.Checkbox(True, label="Stations", scale=1)
            map_md = gr.Markdown()
            map_plot = gr.Plot()
            map_inputs = [map_day, map_layer, map_st]
            for comp in map_inputs:
                comp.change(danger_map, map_inputs, [map_plot, map_md], api_visibility="private")
            prev_btn.click(lambda d: step_day(d, -1), map_day, map_day, api_visibility="private")
            next_btn.click(lambda d: step_day(d, 1), map_day, map_day, api_visibility="private")
            demo.load(danger_map, map_inputs, [map_plot, map_md], api_visibility="private")
            gr.Markdown(f"<small>{G.ATTRIBUTION} · Map tiles © CARTO, © OpenStreetMap contributors</small>")
        with gr.Tab("📊 Model results"):
            with gr.Row():
                p_models, p_cm = gr.Plot(), gr.Plot()
            with gr.Row():
                p_imp = gr.Plot()
                with gr.Column():
                    p_season, p_balance = gr.Plot(), gr.Plot()
            with gr.Row():
                reload_btn = gr.Button("Check for a newer training run", size="sm")
                reload_msg = gr.Markdown()
            dash_outputs = [header_box, p_models, p_cm, p_imp, p_season, p_balance]
            demo.load(dashboard, None, dash_outputs, api_visibility="private")
            reload_btn.click(reload_if_newer, None, reload_msg, api_visibility="private").then(dashboard, None, dash_outputs, api_visibility="private")
        with gr.Tab("🗓️ Explore held-out winters"):
            gr.Markdown("Pick a weather station to compare the model with the published bulletin day by day, or pick a day to see the whole network.")
            with gr.Row():
                st_dd = gr.Dropdown(stations, value=default_station, label="Station")
                season_dd = gr.Dropdown(seasons, value=seasons[-1] if seasons else None, label="Winter")
                day_dd = gr.Dropdown(days, value=default_day, label="Day")
            st_md = gr.Markdown()
            st_plot = gr.Plot()
            day_plot = gr.Plot()
            for comp in (st_dd, season_dd):
                comp.change(station_timeline, [st_dd, season_dd], [st_plot, st_md], api_visibility="private")
            day_dd.change(day_overview, day_dd, day_plot, api_visibility="private")
            demo.load(station_timeline, [st_dd, season_dd], [st_plot, st_md], api_visibility="private")
            demo.load(day_overview, day_dd, day_plot, api_visibility="private")
        with gr.Tab("🎛️ What-if predictor"):
            gr.Markdown("Change the most influential inputs; everything else stays at its typical (median) value.")
            with gr.Row():
                with gr.Column():
                    sliders = []
                    for f in TOP:
                        lo, hi = RANGES[f]
                        if hi <= lo:
                            hi = lo + 1
                        step = float(f"{(hi - lo) / 100:.1g}")
                        lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
                        val = round(float(np.clip(MEDIANS[f], lo, hi)) / step) * step
                        sliders.append(gr.Slider(round(lo, 6), round(hi, 6), value=round(val, 6), label=D.feature_label(f), step=step))
                    btn = gr.Button("Predict", variant="primary")
                with gr.Column():
                    out_label = gr.HTML()
                    out_plot = gr.Plot()
            btn.click(predict, sliders, [out_label, out_plot], api_visibility="private")
            for s in sliders:
                s.release(predict, sliders, [out_label, out_plot], api_visibility="private")
            demo.load(predict, sliders, [out_label, out_plot], api_visibility="private")
        with gr.Tab("🔌 API & MCP"):
            app_url = os.environ.get("APP_URL", "<this app's URL>").rstrip("/")
            example = {f: round(float(MEDIANS[f]), 2) for f in TOP[:4]}
            gr.Markdown(f"""
### MCP (for AI assistants)
This app is also an MCP server. Its streamable-HTTP endpoint is **`{app_url}/gradio_api/mcp/`**, and it offers two tools:
`predict_danger_level` (named inputs such as `new_snow_3d_cm`, `wind_speed_ms`) and `get_model_info`.

```bash
claude mcp add --transport http avalanche {app_url}/gradio_api/mcp/
```

### REST API
* `GET /api/health`, `GET /api/model`, `POST /api/reload` (pick up a newer training run)
* `POST /api/predict` with `{{"instances": [{{feature: value, ...}}, ...]}}`. Missing features default to the training median. Interactive OpenAPI docs are at [`/docs`](/docs).

```bash
curl -s -X POST "{app_url}/api/predict" -H 'Content-Type: application/json' \\
     -d '{{"instances": [{json.dumps(example)}]}}'
```

### Python (gradio_client)
```python
from gradio_client import Client
client = Client("{app_url}")
client.predict(new_snow_3d_cm=60, wind_speed_ms=8, api_name="/predict_danger_level")
```

**All model features:** {', '.join(f'`{f}`' for f in FEATURES)}
""")
    # Plain functions exposed as API endpoints and, through Gradio's MCP server, as tools.
    gr.api(predict_danger_level, api_name="predict_danger_level")
    gr.api(get_model_info, api_name="get_model_info")


# ----------------------------------------------------------------------------- REST API
api = FastAPI(title="Avalanche danger level API", version="1.0",
              description=f"Predict the Swiss dry-snow avalanche danger level. Data: {D.CITATION}")


class PredictRequest(BaseModel):
    instances: list[dict[str, float | None]] = Field(..., description="Feature dicts; missing features use the training median.")


@api.get("/api/health")
def health():
    return {"status": "ok", "model": METRICS["best_model"], "run_id": METRICS["run_id"]}


@api.get("/api/model")
def model_info():
    best = METRICS["models"][METRICS["best_model"]]
    return {
        "model": METRICS["best_model"], "run_id": METRICS["run_id"], "note": MODEL_NOTE,
        "classes": {c: LEVEL_NAMES[c] for c in CLASSES}, "features": FEATURES, "top_features": TOP,
        "medians": MEDIANS, "dataset": METRICS["dataset"],
        "test_metrics": {k: v for k, v in best["test"].items() if k != "report"},
    }


@api.post("/api/reload")
def api_reload():
    return {"message": reload_if_newer(), "run_id": METRICS["run_id"]}


@api.post("/api/predict")
def api_predict(req: PredictRequest):
    best = METRICS["models"][METRICS["best_model"]]
    if not req.instances:
        raise HTTPException(400, "instances must not be empty")
    unknown = sorted({k for r in req.instances for k in r} - set(FEATURES))
    rows = [{k: (MEDIANS[k] if v is None else v) for k, v in r.items() if k in FEATURES} for r in req.instances]
    return {"predictions": predict_rows(rows), "ignored_fields": unknown}


app = gr.mount_gradio_app(api, demo, path="/", mcp_server=os.environ.get("ENABLE_MCP", "1") == "1",
                          footer_links=["api", "gradio"])

if __name__ == "__main__":
    port = int(os.environ.get("RENKU_SESSION_PORT", os.environ.get("PORT", 8000)))
    uvicorn.run(app, host="0.0.0.0", port=port, proxy_headers=True, forwarded_allow_ips="*")

"""Training, evaluation and persistence of the avalanche danger level classifiers."""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from . import data as D
from . import geo as G

# Kept in the per-day predictions so the app can map them (region) and show measurements on hover.
MAP_COLUMNS = ["sector_id", "elevation_station", "HN24", "HN72_24", "HN24_7d", "HS_mod", "VW", "TA", "RH"]

CLASSES = [1, 2, 3, 4]


def resolve(path: str | Path) -> Path:
    """Relative paths are taken relative to the Renku working directory, where data connectors are mounted."""
    path = Path(path)
    if path.is_absolute():
        return path
    return Path(os.environ.get("RENKU_WORKING_DIR") or os.getcwd()) / path


def default_output_dir() -> Path:
    return resolve(os.environ.get("OUTPUT_DIR") or "outputs")


def build_models(n_trees: int = 150, seed: int = 42, n_jobs: int = -1) -> dict:
    return {
        # The model family used in Pérez-Guillén et al. (2022).
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=n_trees, min_samples_leaf=30, max_depth=16, max_features="sqrt",
                class_weight="balanced", n_jobs=n_jobs, random_state=seed,
            ),
        ),
        # A fast, compact gradient-boosting alternative that handles missing values natively.
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=63, l2_regularization=1.0,
            class_weight="balanced", early_stopping=True, validation_fraction=0.1, random_state=seed,
        ),
    }


def split(df: pd.DataFrame, test_seasons: list[str] | None, seed: int = 42):
    """Hold out whole winters, as in the paper, so the test set is truly unseen weather."""
    if "season" in df and df["season"].nunique() > 2:
        seasons = sorted(df["season"].unique())
        test_seasons = [s for s in (test_seasons or seasons[-2:]) if s in seasons] or seasons[-2:]
        test_mask = df["season"].isin(test_seasons)
        return df[~test_mask], df[test_mask], test_seasons
    train, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["danger"])
    return train, test, []


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    pred = model.predict(X)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "within_one_level": float(np.mean(np.abs(pred - y.to_numpy()) <= 1)),
        "confusion_matrix": confusion_matrix(y, pred, labels=CLASSES).tolist(),
        "report": classification_report(y, pred, labels=CLASSES, output_dict=True, zero_division=0),
    }


def train(
    output_dir: Path | str | None = None,
    test_seasons: list[str] | None = None,
    models: list[str] | None = None,
    n_trees: int = 150,
    max_rows: int | None = None,
    seed: int = 42,
    df: pd.DataFrame | None = None,
    schema: D.Schema | None = None,
    tidy: pd.DataFrame | None = None,
    fetch_geo: bool = True,
    n_jobs: int = -1,
    log=print,
) -> dict:
    t0 = time.time()
    output_dir = resolve(output_dir) if output_dir else default_output_dir()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if df is None:
        files = D.find_data_files()
        log(f"Data files: { {k: str(v) for k, v in files.items()} }")
        df, schema = D.load(files["forecast"] or files["tidy"], which="forecast")
        if files["tidy"] is not None and files["forecast"] is not None:
            tidy, _ = D.load(files["tidy"], which="tidy")
    log(D.describe(df, schema))

    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
        log(f"Subsampled to {max_rows:,} rows")

    features = schema.features
    train_df, test_df, test_seasons = split(df, test_seasons, seed)
    log(f"Train rows: {len(train_df):,}  test rows: {len(test_df):,}  test seasons: {test_seasons}")
    X_train, y_train = train_df[features], train_df["danger"]
    X_test, y_test = test_df[features], test_df["danger"]

    candidates = build_models(n_trees, seed, n_jobs)
    if models:
        candidates = {k: v for k, v in candidates.items() if k in models}

    results, fitted = {}, {}
    for name, model in candidates.items():
        t = time.time()
        model.fit(X_train, y_train)
        res = {"train_seconds": round(time.time() - t, 1), "test": evaluate(model, X_test, y_test)}
        if tidy is not None and test_seasons:
            tidy_test = tidy[tidy["season"].isin(test_seasons)] if "season" in tidy else tidy
            if len(tidy_test):
                res["test_tidy"] = evaluate(model, tidy_test.reindex(columns=features), tidy_test["danger"])
        if "season" in test_df:
            pred = pd.Series(model.predict(X_test), index=test_df.index)
            res["accuracy_by_season"] = {
                s: float((pred[g.index] == g["danger"]).mean()) for s, g in test_df.groupby("season")
            }
        results[name], fitted[name] = res, model
        log(
            f"[{name}] {res['train_seconds']}s  accuracy={res['test']['accuracy']:.3f}  "
            f"macro-F1={res['test']['macro_f1']:.3f}  within±1={res['test']['within_one_level']:.3f}"
            + (f"  tidy-accuracy={res['test_tidy']['accuracy']:.3f}" if "test_tidy" in res else "")
        )

    best_name = max(results, key=lambda k: results[k]["test"]["macro_f1"])
    best = fitted[best_name]
    log(f"Best model: {best_name}")

    # Permutation importance on a subsample of the test set (model-agnostic, avoids impurity bias).
    sub = test_df.sample(min(len(test_df), 4000), random_state=seed)
    pi = permutation_importance(
        best, sub[features], sub["danger"], scoring="f1_macro", n_repeats=3, random_state=seed, n_jobs=1
    )
    importance = (
        pd.DataFrame({"feature": features, "importance": pi.importances_mean, "std": pi.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    log("Top features:\n" + importance.head(10).to_string(index=False))

    # Per-row predictions on the held-out winters, used by the app for exploration.
    proba = best.predict_proba(X_test)
    keep = [c for c in (schema.station, schema.date, "season") if c and c in test_df]
    preds = test_df[keep].copy()
    preds["actual"] = y_test.to_numpy()
    preds["predicted"] = best.classes_[proba.argmax(1)]
    for i, c in enumerate(best.classes_):
        preds[f"p{c}"] = proba[:, i].round(4)
    for f in list(importance["feature"].head(8)) + MAP_COLUMNS:
        if f in test_df and f not in preds:
            preds[f] = test_df[f].to_numpy()

    bundle = {
        "model": best,
        "model_name": best_name,
        "features": features,
        "medians": train_df[features].median().to_dict(),
        "ranges": {f: (float(train_df[f].quantile(0.01)), float(train_df[f].quantile(0.99))) for f in features},
        "classes": [int(c) for c in best.classes_],
        "schema": schema.__dict__,
        "trained_at": run_id,
    }
    metrics = {
        "run_id": run_id,
        "dataset": {"doi": D.DOI, "citation": D.CITATION, "source": df.attrs.get("source"),
                    "rows": int(len(df)), "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
                    "test_seasons": test_seasons, "class_counts": {int(k): int(v) for k, v in df["danger"].value_counts().sort_index().items()},
                    "tidy_rows": int(len(tidy)) if tidy is not None else 0},
        "features": features,
        "best_model": best_name,
        "models": results,
        "importance": importance.to_dict(orient="records"),
        "total_seconds": round(time.time() - t0, 1),
        "paper_reference": {"rf1_accuracy_on_tidy": 0.76, "rf1_macro_f1_on_tidy": 0.74,
                            "rf2_accuracy_on_tidy": 0.78, "rf2_macro_f1_on_tidy": 0.75},
    }
    save(output_dir, run_id, bundle, metrics, importance, preds, log=log, fetch_geo=fetch_geo)
    return metrics


def _figures(run_dir: Path, metrics: dict, importance: pd.DataFrame):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    cm = np.array(metrics["models"][metrics["best_model"]]["test"]["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(4), ["1", "2", "3", "4+"])
    ax.set_yticks(range(4), ["1", "2", "3", "4+"])
    ax.set_xlabel("Predicted danger level")
    ax.set_ylabel("Bulletin danger level")
    ax.set_title(f"{metrics['best_model']} — held-out winters")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    top = importance.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top["feature"], top["importance"], xerr=top["std"], color="#4c78a8")
    ax.set_xlabel("Drop in macro-F1 when permuted")
    ax.set_title("Permutation feature importance")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def save(output_dir: Path, run_id: str, bundle: dict, metrics: dict, importance: pd.DataFrame, preds: pd.DataFrame,
         log=print, fetch_geo: bool = True):
    run_dir = output_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if fetch_geo and G.fetch(run_dir / "geo", log=log) and "sector_id" in preds:
        gd = G.GeoData(run_dir / "geo")
        sectors = {G.region_id(s) for s in preds["sector_id"].dropna().unique()}
        st = set(gd.stations["code"])
        log(f"Map coverage: {len(sectors & set(gd.region_ids))}/{len(sectors)} sectors match a warning region; "
            f"{len(set(preds[bundle['schema']['station']].unique()) & st)}/{preds[bundle['schema']['station']].nunique()} stations have coordinates")
    joblib.dump(bundle, run_dir / "model.joblib", compress=3)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    importance.to_csv(run_dir / "feature_importance.csv", index=False)
    preds.to_csv(run_dir / "test_predictions.csv.gz", index=False)
    _figures(run_dir, metrics, importance)
    # Mirror into latest/ with plain copies (symlinks don't work on cloud-storage mounts). Files are
    # overwritten in place, never deleted first: on an rclone mount a delete followed by an upload of the
    # same name can race, and we lost model.joblib that way. metrics.json goes last, since readers use it
    # to detect a new run.
    latest = output_dir / "latest"
    files = sorted((p for p in run_dir.rglob("*") if p.is_file()), key=lambda p: p.name == "metrics.json")
    for src in files:
        dst = latest / src.relative_to(run_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    size = (run_dir / "model.joblib").stat().st_size / 1e6
    log(f"Saved run {run_id} to {run_dir} (model {size:.1f} MB) and {latest}")
    wait_for_upload(output_dir, log=log)


def _fuse_mount(path: Path) -> str | None:
    """The rclone/FUSE mount point containing ``path``, if any (data connectors are mounted with rclone)."""
    try:
        mounts = [line.split()[1:3] for line in Path("/proc/mounts").read_text().splitlines()]
    except OSError:
        return None
    path = str(Path(path).resolve())
    hits = [mp for mp, fstype in mounts if fstype.startswith("fuse") and (path == mp or path.startswith(mp.rstrip("/") + "/"))]
    return max(hits, key=len) if hits else None


def wait_for_upload(output_dir: Path, log=print, nbytes: int = 0):
    """Give rclone time to upload what we just wrote before the job's pod goes away.

    rclone mounts cache writes and upload them a few seconds after a file is closed. A job that exits
    right after writing can lose its last files (we lost the figures and latest/ this way). Waiting
    here keeps the pod, and with it the rclone mount, alive until the uploads are done.
    """
    mount = _fuse_mount(output_dir)
    if not mount:
        return
    # Fixed minimum, plus time for the data at a conservative upload rate (UPLOAD_MBPS, MB/s).
    wait = int(os.environ.get("UPLOAD_WAIT", 60)) + int(nbytes / (float(os.environ.get("UPLOAD_MBPS", 5)) * 1e6))
    log(f"Output is on a network mount ({mount}); waiting {wait}s for rclone to finish uploading "
        f"{nbytes / 1e6:.0f} MB.")
    os.sync()
    time.sleep(wait)


def find_model_dir() -> Path | None:
    """Where the app looks for a trained model.

    MODEL_DIR (relative paths are tried below every place data connectors may be mounted), then the
    default output location, then any ``*/latest/model.joblib`` a couple of levels below those places.
    """
    roots = D._search_roots()
    candidates = []
    if os.environ.get("MODEL_DIR"):
        md = Path(os.environ["MODEL_DIR"])
        candidates += [md] if md.is_absolute() else [r / md for r in roots]
    candidates.append(default_output_dir() / "latest")
    for root in roots:
        for pattern in ("*/latest/model.joblib", "*/*/latest/model.joblib"):
            candidates += [Path(p).parent for p in sorted(root.glob(pattern))]
    for c in candidates:
        if (c / "model.joblib").exists() and (c / "metrics.json").exists():
            return c
        if (c / "latest" / "model.joblib").exists():
            return c / "latest"
    return None


def load_artifacts(model_dir: Path | str):
    model_dir = Path(model_dir)
    bundle = joblib.load(model_dir / "model.joblib")
    metrics = json.loads((model_dir / "metrics.json").read_text())
    preds_path = model_dir / "test_predictions.csv.gz"
    preds = pd.read_csv(preds_path) if preds_path.exists() else None
    return bundle, metrics, preds

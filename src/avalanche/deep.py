"""A temporal deep-learning model of the avalanche danger level, trained on a GPU.

Each prediction looks at the last ``window`` days of weather and snowpack at the station (danger builds
up over several days of snowfall and wind), plus a learned embedding of the station. A small
Transformer encoder reads that sequence; a classification head predicts the danger level.

Training is sized by wall-clock time rather than epochs: with ``time_budget_h`` set, the learning-rate
schedule (warm-up, then cosine decay) follows elapsed time, so a run lasts as long as you ask and still
ends with a fully decayed learning rate. Checkpoints are written regularly and a restarted job resumes
from the last one, which matters on preemptible (Spot) GPU nodes.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from . import data as D

CLASSES = [1, 2, 3, 4]


@dataclass
class Config:
    window: int = 14            # days of history per prediction
    d_model: int = 256          # transformer width
    layers: int = 4             # transformer layers
    heads: int = 8
    dropout: float = 0.1
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    epochs: int = 30            # used when time_budget_h == 0
    time_budget_h: float = 0.0  # total wall-clock budget for training (all ensemble members)
    max_epochs: int = 0         # optional cap on epochs per member in a time-budgeted run (0 = none)
    ensemble: int = 1           # independently seeded members, trained one after the other
    warmup_frac: float = 0.03
    val_season: str = "2017-18"  # last training winter, used to pick the best checkpoint
    test_seasons: tuple = ("2018-19", "2019-20")
    checkpoint_minutes: float = 10.0
    seed: int = 42
    max_rows: int = 0           # subsample for quick tests

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        cfg = cls()
        for f in cfg.__dataclass_fields__:
            v = os.environ.get(f.upper())
            if v not in (None, ""):
                t = type(getattr(cfg, f))
                setattr(cfg, f, tuple(s.strip() for s in v.split(",")) if t is tuple else t(v))
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


HELP = {
    "window": "days of station history per prediction", "d_model": "transformer width", "layers": "transformer layers",
    "heads": "attention heads", "dropout": "dropout rate", "batch_size": "rows per optimisation step",
    "lr": "peak learning rate", "weight_decay": "AdamW weight decay", "label_smoothing": "label smoothing",
    "epochs": "epochs per member when there is no time budget",
    "time_budget_h": "hours of training in total (shared by ensemble members); 0 = use --epochs",
    "max_epochs": "cap on epochs per member in a time-budgeted run (0 = none)",
    "ensemble": "independently seeded members, averaged at test time", "warmup_frac": "share of training spent warming up the learning rate",
    "val_season": "winter used to pick the best checkpoint", "test_seasons": "held-out winters, comma-separated",
    "checkpoint_minutes": "minutes between checkpoints", "seed": "random seed", "max_rows": "subsample rows for quick tests (0 = all)",
}


def add_config_arguments(parser) -> None:
    """One --flag per Config field (e.g. --time-budget-h 6 --d-model 512). Unset flags fall back to the
    environment variable of the same name (TIME_BUDGET_H, D_MODEL, ...) and then to the default."""
    g = parser.add_argument_group("training configuration")
    for name, default in asdict(Config()).items():
        t = type(default)
        g.add_argument("--" + name.replace("_", "-"), dest=name, default=None, metavar=name.upper(),
                       type=(lambda v: tuple(x.strip() for x in v.split(","))) if t is tuple else t,
                       help=f"{HELP.get(name, '')} (default: {','.join(default) if t is tuple else default})")


def config_from_args(args) -> "Config":
    return Config.from_env(**{k: getattr(args, k) for k in asdict(Config()) if hasattr(args, k)})


# ----------------------------------------------------------------------------- data
def build_windows(df: pd.DataFrame, station: str, date: str, window: int) -> np.ndarray:
    """Row indices of the same station on the previous ``window`` days (column k = k days earlier, -1 if missing)."""
    st = df[station].astype("category").cat.codes.to_numpy().astype(np.int64)
    day = (df[date] - pd.Timestamp("1990-01-01")).dt.days.to_numpy().astype(np.int64)
    key = st * 100_000 + day
    lookup = pd.Series(np.arange(len(df)), index=key)
    lookup = lookup[~lookup.index.duplicated()]
    idx = pd.Index(lookup.index)
    pos = lookup.to_numpy()
    cols = []
    for k in range(window):
        hit = idx.get_indexer(key - k)
        cols.append(np.where(hit >= 0, pos[hit], -1))
    return np.stack(cols, axis=1)


class Prepared:
    """Standardised features, history windows, labels and splits, kept as tensors on the device."""

    def __init__(self, df: pd.DataFrame, schema: D.Schema, cfg: Config, device: torch.device, tidy: pd.DataFrame | None = None):
        df = df.sort_values([schema.station, schema.date]).reset_index(drop=True)
        self.features = schema.features
        self.stations = sorted(df[schema.station].astype(str).unique())
        train_mask = ~df["season"].isin(cfg.test_seasons)
        X = df[self.features].to_numpy(np.float32)
        med = np.nanmedian(X[train_mask.to_numpy()], axis=0)
        X = np.where(np.isnan(X), med, X)
        mu, sd = X[train_mask.to_numpy()].mean(0), X[train_mask.to_numpy()].std(0) + 1e-6
        X = np.clip((X - mu) / sd, -6, 6)
        self.stats = {"median": med.tolist(), "mean": mu.tolist(), "std": sd.tolist()}

        win = build_windows(df, schema.station, schema.date, cfg.window)
        win[win < 0] = len(df)  # points to an all-zero padding row
        self.X = torch.tensor(np.vstack([X, np.zeros((1, X.shape[1]), np.float32)]), device=device)
        self.win = torch.tensor(win, device=device)
        self.station_idx = torch.tensor(df[schema.station].astype(str).map({s: i for i, s in enumerate(self.stations)}).to_numpy(), device=device)
        self.y = torch.tensor(df["danger"].to_numpy() - 1, device=device)
        self.season = df["season"].to_numpy()
        is_test = df["season"].isin(cfg.test_seasons).to_numpy()
        is_val = (df["season"] == cfg.val_season).to_numpy() & ~is_test
        self.idx = {
            "train": torch.tensor(np.where(~is_test & ~is_val)[0], device=device),
            "val": torch.tensor(np.where(is_val)[0], device=device),
            "test": torch.tensor(np.where(is_test)[0], device=device),
        }
        # Rows of the quality-controlled (tidy) labels in the test winters, matched on station and date.
        self.tidy_rows = None
        if tidy is not None and len(tidy):
            key = df[schema.station].astype(str) + "|" + df[schema.date].dt.strftime("%Y-%m-%d")
            tkey = tidy[schema.station].astype(str) + "|" + tidy[schema.date].dt.strftime("%Y-%m-%d")
            pos = pd.Series(np.arange(len(df)), index=key)
            pos = pos[~pos.index.duplicated()]
            t = tidy[tidy["season"].isin(cfg.test_seasons)]
            hit = pos.reindex(tkey[t.index]).to_numpy()
            ok = ~np.isnan(hit)
            self.tidy_rows = torch.tensor(hit[ok].astype(np.int64), device=device)
            self.tidy_y = torch.tensor(t["danger"].to_numpy()[ok] - 1, device=device)
        self.meta = df[[schema.station, schema.date, "season", "danger"]]

    def batch(self, rows: torch.Tensor):
        w = self.win[rows]                       # [B, W]
        return self.X[w], w == self.X.shape[0] - 1, self.station_idx[rows]


# ----------------------------------------------------------------------------- model
class TemporalTransformer(nn.Module):
    def __init__(self, n_features: int, n_stations: int, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.inp = nn.Sequential(nn.Linear(n_features, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(1, cfg.window + 1, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.station = nn.Embedding(n_stations, d)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, cfg.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(cfg.dropout), nn.Linear(d, len(CLASSES)))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, x, pad, station):
        b = x.shape[0]
        h = self.inp(x)                                            # [B, W, d]
        cls = self.cls.expand(b, -1, -1) + self.station(station)[:, None, :]
        h = torch.cat([cls, h], dim=1) + self.pos
        mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), pad], dim=1)
        h = self.encoder(h, src_key_padding_mask=mask)
        return self.head(h[:, 0])


# ----------------------------------------------------------------------------- training
def _lr_factor(progress: float, warmup: float) -> float:
    if progress < warmup:
        return progress / max(warmup, 1e-9)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (progress - warmup) / max(1e-9, 1 - warmup))))


@torch.no_grad()
def predict_proba(model, prep: Prepared, rows: torch.Tensor, batch: int = 8192) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        r = rows[i:i + batch]
        with torch.autocast(device_type=prep.X.device.type, dtype=torch.bfloat16, enabled=prep.X.device.type == "cuda"):
            out.append(F.softmax(model(*prep.batch(r)).float(), dim=-1))
    return torch.cat(out) if out else torch.empty(0, len(CLASSES), device=prep.X.device)


def scores(y_true: np.ndarray, proba: np.ndarray) -> dict:
    pred = proba.argmax(1)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", labels=[0, 1, 2, 3])),
        "within_one_level": float(np.mean(np.abs(pred - y_true) <= 1)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def train_member(prep: Prepared, cfg: Config, member: int, budget_s: float | None, ckpt_dir: Path, log=print) -> dict:
    device = prep.X.device
    torch.manual_seed(cfg.seed + member)
    model = TemporalTransformer(len(prep.features), len(prep.stations), cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    counts = torch.bincount(prep.y[prep.idx["train"]], minlength=len(CLASSES)).float()
    class_w = (counts.sum() / (len(CLASSES) * counts.clamp(min=1))).to(device)
    n_train = len(prep.idx["train"])
    steps_per_epoch = math.ceil(n_train / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch

    state = {"epoch": 0, "step": 0, "elapsed": 0.0, "best_f1": -1.0, "best_state": None, "history": []}
    ckpt = ckpt_dir / f"member{member}.pt"
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        if saved.get("config") == asdict(cfg):
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
            state = saved["state"]
            log(f"[member {member}] resumed from {ckpt}: epoch {state['epoch']}, {state['elapsed'] / 60:.1f} min done")
        else:
            log(f"[member {member}] ignoring checkpoint with a different configuration")

    def save_ckpt():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state, "config": asdict(cfg)}, tmp)
        tmp.replace(ckpt)

    params = sum(p.numel() for p in model.parameters())
    log(f"[member {member}] {params / 1e6:.1f}M parameters, {n_train:,} training rows, {steps_per_epoch} steps/epoch, "
        f"budget {'%.2f h' % (budget_s / 3600) if budget_s else f'{cfg.epochs} epochs'}")

    t_start = time.time() - state["elapsed"]
    last_ckpt = time.time()
    done = False
    while not done:
        model.train()
        perm = prep.idx["train"][torch.randperm(n_train, device=device)]
        t_epoch, seen, loss_sum = time.time(), 0, 0.0
        for i in range(0, n_train, cfg.batch_size):
            elapsed = time.time() - t_start
            progress = elapsed / budget_s if budget_s else state["step"] / total_steps
            if progress >= 1.0:
                done = True
                break
            for g in opt.param_groups:
                g["lr"] = cfg.lr * _lr_factor(progress, cfg.warmup_frac)
            rows = perm[i:i + cfg.batch_size]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(*prep.batch(rows))
                loss = F.cross_entropy(logits.float(), prep.y[rows], weight=class_w, label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            state["step"] += 1
            seen += len(rows)
            loss_sum += loss.item() * len(rows)
            if time.time() - last_ckpt > cfg.checkpoint_minutes * 60:
                state["elapsed"] = time.time() - t_start
                save_ckpt()
                last_ckpt = time.time()
        if seen == 0:
            break
        state["epoch"] += 1
        state["elapsed"] = time.time() - t_start
        val = scores(prep.y[prep.idx["val"]].cpu().numpy(), predict_proba(model, prep, prep.idx["val"]).cpu().numpy())
        if val["macro_f1"] > state["best_f1"]:
            state["best_f1"] = val["macro_f1"]
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        dt = time.time() - t_epoch
        rec = {"epoch": state["epoch"], "loss": loss_sum / seen, "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"],
               "lr": opt.param_groups[0]["lr"], "epoch_s": dt, "rows_per_s": seen / dt, "elapsed_min": state["elapsed"] / 60}
        state["history"].append(rec)
        mem = f" gpu-mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device.type == "cuda" else ""
        eta = (budget_s - state["elapsed"]) / 60 if budget_s else (cfg.epochs - state["epoch"]) * dt / 60
        log(f"[member {member}] epoch {state['epoch']:4d}  loss {rec['loss']:.4f}  val acc {val['accuracy']:.3f}  "
            f"val F1 {val['macro_f1']:.3f}  lr {rec['lr']:.2e}  {dt:.1f}s ({rec['rows_per_s']:,.0f} rows/s){mem}  "
            f"elapsed {state['elapsed'] / 60:.1f} min  ETA {max(eta, 0):.1f} min")
        if not budget_s and state["epoch"] >= cfg.epochs:
            done = True
        if budget_s and cfg.max_epochs and state["epoch"] >= cfg.max_epochs:
            done = True
    state["elapsed"] = time.time() - t_start
    save_ckpt()
    if state["best_state"] is not None:
        model.load_state_dict(state["best_state"])
    return {"model": model, "history": state["history"], "best_val_macro_f1": state["best_f1"], "minutes": state["elapsed"] / 60}


def run(df: pd.DataFrame, schema: D.Schema, cfg: Config, output_dir: Path, ckpt_dir: Path, tidy=None, log=print) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log(f"Device: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB, "
            f"torch {torch.__version__} (CUDA {torch.version.cuda})")
    else:
        log(f"Device: CPU (no GPU visible), torch {torch.__version__}")
    if cfg.max_rows and len(df) > cfg.max_rows:
        df = df.sample(cfg.max_rows, random_state=cfg.seed)
    t0 = time.time()
    prep = Prepared(df, schema, cfg, device, tidy=tidy)
    log(f"Prepared {len(df):,} rows, window {cfg.window} days, {len(prep.features)} features in {time.time() - t0:.1f}s; "
        f"train {len(prep.idx['train']):,} · val ({cfg.val_season}) {len(prep.idx['val']):,} · test {len(prep.idx['test']):,}")

    budget_each = cfg.time_budget_h * 3600 / cfg.ensemble if cfg.time_budget_h else None
    members = [train_member(prep, cfg, m, budget_each, ckpt_dir, log=log) for m in range(cfg.ensemble)]

    def evaluate(rows, y):
        if rows is None or len(rows) == 0:
            return None, None
        probs = [predict_proba(m["model"], prep, rows).cpu().numpy() for m in members]
        return [scores(y.cpu().numpy(), p) for p in probs], scores(y.cpu().numpy(), np.mean(probs, axis=0))

    test_members, test_ens = evaluate(prep.idx["test"], prep.y[prep.idx["test"]])
    tidy_members, tidy_ens = evaluate(prep.tidy_rows, getattr(prep, "tidy_y", None))
    log(f"Test (bulletin labels): accuracy {test_ens['accuracy']:.3f}  macro-F1 {test_ens['macro_f1']:.3f}  "
        f"within ±1 {test_ens['within_one_level']:.3f}" + (f"  | quality-controlled labels: accuracy {tidy_ens['accuracy']:.3f}" if tidy_ens else ""))

    # The run name (the checkpoint folder: the job's submission id by default) keeps runs that finish
    # in the same second from writing to the same output folder.
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{Path(ckpt_dir).name}"
    # Write to the job's local work directory first (fast, reliable), then copy to the output directory,
    # which may be a cloud-storage mount that uploads in the background.
    local_dir = Path(os.environ.get("RENKU_WORKING_DIR") or ".") / "gpu-runs" / run_id
    local_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"members": [m["model"].state_dict() for m in members], "config": asdict(cfg), "features": prep.features,
                "stations": prep.stations, "stats": prep.stats}, local_dir / "model.pt")
    metrics = {
        "run_id": run_id, "model": "temporal_transformer", "config": asdict(cfg),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "parameters_per_member": sum(p.numel() for p in members[0]["model"].parameters()),
        "train_minutes": [m["minutes"] for m in members], "best_val_macro_f1": [m["best_val_macro_f1"] for m in members],
        "test": test_ens, "test_members": test_members, "test_tidy": tidy_ens, "test_tidy_members": tidy_members,
        "history": [m["history"] for m in members],
        "baseline": "gradient boosting (CPU): accuracy 0.712, macro-F1 0.667, quality-controlled accuracy 0.745",
    }
    (local_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    log(f"Saved {local_dir}")
    run_dir = Path(output_dir) / "gpu-runs" / run_id
    copied = 0
    if run_dir.resolve() != local_dir.resolve():
        run_dir.mkdir(parents=True, exist_ok=True)
        for name in ("model.pt", "metrics.json"):  # metrics.json last: readers use it to detect a finished run
            shutil.copyfile(local_dir / name, run_dir / name)
            copied += (local_dir / name).stat().st_size
        log(f"Copied {copied / 1e6:.0f} MB to {run_dir}")
    metrics["_bytes_copied"] = copied
    return metrics

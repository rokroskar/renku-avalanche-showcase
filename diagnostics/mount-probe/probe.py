"""Renku data connector mount probe.

Reports where data connectors are mounted versus what the RENKU_* environment variables say,
so the same image can be compared as an app, a job and a session.

    python probe.py          # print the report as JSON (jobs: read it in the job logs)
    python probe.py serve    # serve it on $RENKU_SESSION_PORT: / (HTML) and /report.json

Expected connectors are given as PROBE_EXPECT="target_path_1,target_path_2" (relative paths, as
configured on the data connectors). Standard library only.
"""

from __future__ import annotations

import html
import json
import os
import socket
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CANDIDATE_ROOTS = ["/home/renku/work", "/workspace", "/workspace/source", str(Path.home())]
BUILDPACK_DEFAULTS = Path("/layers/renku_renku-variables/renku-env/env.launch")


def _ls(path: Path, n: int = 15):
    try:
        entries = sorted(p.name for p in path.iterdir())
        return {"exists": True, "count": len(entries), "entries": entries[:n]}
    except FileNotFoundError:
        return {"exists": False}
    except OSError as e:
        return {"exists": True, "error": repr(e)}


def _read_first_file(path: Path):
    """Prove the mount is readable, not just listable: read 64 bytes of the first file found."""
    try:
        for p in sorted(path.rglob("*"))[:200]:
            if p.is_file():
                with open(p, "rb") as f:
                    return {"file": str(p.relative_to(path)), "bytes_read": len(f.read(64))}
        return {"file": None}
    except OSError as e:
        return {"error": repr(e)}


def _mounts():
    out = []
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            src, mp, fstype, opts = line.split()[:4]
            if fstype.startswith("fuse") or "rclone" in src or mp.startswith(("/home/renku", "/workspace")):
                out.append({"mountpoint": mp, "fstype": fstype, "source": src, "options": opts})
    except OSError as e:
        out.append({"error": repr(e)})
    return out


def _buildpack_defaults():
    if not BUILDPACK_DEFAULTS.is_dir():
        return {}
    return {p.name.removesuffix(".default"): p.read_text() for p in BUILDPACK_DEFAULTS.glob("*.default")}


def report() -> dict:
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("RENKU_", "PROBE_", "CNB_")) and "TOKEN" not in k}
    defaults = _buildpack_defaults()
    mounts = _mounts()
    fuse_mountpoints = [m["mountpoint"] for m in mounts if m.get("fstype", "").startswith("fuse")]
    mount_dir = os.environ.get("RENKU_MOUNT_DIR")
    expected = [t.strip() for t in os.environ.get("PROBE_EXPECT", "").split(",") if t.strip()]

    connectors = []
    for target in expected:
        via_env = Path(mount_dir) / target if mount_dir else None
        found = [str(Path(r) / target) for r in CANDIDATE_ROOTS if (Path(r) / target).exists()]
        found += [mp for mp in fuse_mountpoints if mp.endswith("/" + target) and mp not in found]
        connectors.append({
            "target_path": target,
            "under_RENKU_MOUNT_DIR": str(via_env) if via_env else None,
            "exists_under_RENKU_MOUNT_DIR": bool(via_env and via_env.exists()),
            "actually_found_at": found,
            "listing": _ls(Path(found[0])) if found else None,
            "read_test": _read_first_file(Path(found[0])) if found else None,
        })

    verdict = []
    for c in connectors:
        if c["exists_under_RENKU_MOUNT_DIR"]:
            verdict.append(f"OK  {c['target_path']}: mounted under RENKU_MOUNT_DIR ({mount_dir})")
        elif c["actually_found_at"]:
            verdict.append(f"MISMATCH  {c['target_path']}: RENKU_MOUNT_DIR={mount_dir} but mounted at {c['actually_found_at'][0]}")
        else:
            verdict.append(f"MISSING  {c['target_path']}: not found anywhere")
    for var in ("RENKU_MOUNT_DIR", "RENKU_WORKING_DIR"):
        if var in defaults and os.environ.get(var) == defaults[var]:
            verdict.append(f"NOTE  {var}={defaults[var]} equals the renku-variables buildpack default "
                           "(Renku may not have set it)")
        elif var not in os.environ:
            verdict.append(f"NOTE  {var} is not set at all")

    return {
        "verdict": verdict,
        "context": {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hostname": socket.gethostname(),
            "kind": "job" if os.environ.get("RENKU_JOB") else ("served (app/session)" if "serve" in sys.argv else "one-shot"),
            "cwd": os.getcwd(), "uid": os.getuid(), "gid": os.getgid(), "argv": sys.argv,
            "python": sys.executable,
        },
        "env": env,
        "buildpack_defaults": defaults,
        "connectors": connectors,
        "fuse_and_work_mounts": mounts,
        "roots": {r: _ls(Path(r)) for r in CANDIDATE_ROOTS + ([mount_dir] if mount_dir else [])},
    }


PAGE = """<!doctype html><meta charset="utf-8"><title>Renku mount probe</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em}}
pre{{background:#f5f5f5;padding:1em;overflow:auto}} li.MISMATCH,li.MISSING{{color:#b00020;font-weight:600}} li.OK{{color:#1b5e20}}</style>
<h1>Renku data connector mount probe</h1><p>{when} · {host} · <a href="report.json">report.json</a></p>
<h2>Verdict</h2><ul>{verdict}</ul><h2>Full report</h2><pre>{body}</pre>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        r = report()
        if self.path.rstrip("/").endswith("report.json"):
            body, ctype = json.dumps(r, indent=2).encode(), "application/json"
        else:
            items = "".join(f'<li class="{html.escape(v.split()[0])}">{html.escape(v)}</li>' for v in r["verdict"])
            body = PAGE.format(when=r["context"]["time"], host=html.escape(r["context"]["hostname"]), verdict=items,
                               body=html.escape(json.dumps(r, indent=2))).encode()
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


if __name__ == "__main__":
    r = report()
    print(json.dumps(r, indent=2), flush=True)  # always log the report (app logs / job logs)
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        port = int(os.environ.get("RENKU_SESSION_PORT", 8000))
        print(f"serving on 0.0.0.0:{port}", flush=True)
        ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()

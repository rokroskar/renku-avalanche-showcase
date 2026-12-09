"""Match thread pools to the CPUs the container may actually use.

OpenMP (used by scikit-learn's HistGradientBoosting) and BLAS start one thread per core of the
*node*, not of the container. On a large node with a small CPU quota, e.g. a GPU node with 7
allowed CPUs, that oversubscribes the quota and training slows down by an order of magnitude.

Import and call `limit_threads()` before anything imports numpy or scikit-learn.
"""

from __future__ import annotations

import math
import os
from pathlib import Path


def cpu_quota() -> int | None:
    """CPUs allowed by the container's cgroup (v2, then v1), or None if unlimited/unknown."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def cpu_request() -> int | None:
    """CPUs *requested* by the container, recovered from the cgroup v2 cpu.weight Kubernetes sets.

    Used when there is no CPU limit (the GPU classes set only a request). Kubernetes turns a request of
    r millicores into cgroup v1 shares = r * 1024 / 1000; runc >= 1.3 maps shares to cgroup v2 weight with
    weight = 10 ** (L**2 / 612 + 125 * L / 612 - 7 / 34), L = log2(shares). We invert that mapping
    (on renkulab.io a 7-CPU request gives weight 477). The default weight 100 means "not set" and is ignored.
    """
    try:
        weight = int(Path("/sys/fs/cgroup/cpu.weight").read_text())
    except (OSError, ValueError):
        return None
    if weight in (1, 100):
        return None
    c = math.log10(weight) + 7 / 34
    log2_shares = (-125 + math.sqrt(125 ** 2 + 4 * 612 * c)) / 2
    return max(1, round(2 ** log2_shares / 1024))


def available_cpus() -> int:
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = os.cpu_count() or 1
    limit = cpu_quota() or cpu_request()
    return min(affinity, limit) if limit else affinity


def limit_threads(log=print) -> int:
    """Set the thread-count variables (unless already set) to the usable CPUs; return that number."""
    n = int(os.environ.get("N_THREADS") or available_cpus())
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    log(f"CPUs: node has {os.cpu_count()}, container limit {cpu_quota() or 'none'}, request {cpu_request() or 'unknown'}, "
        f"affinity {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else '?'} "
        f"-> using {os.environ['OMP_NUM_THREADS']} threads")
    return n

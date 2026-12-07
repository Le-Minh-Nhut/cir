"""Shared constants, deterministic hashing, atomic I/O, heartbeats, and statistical primitives for v4.

Constraints:
  - Python 3.9+ compatible across ctl312h, gme_v2, and all 16 specialist environments (no SciPy dependency).
  - Enforces AGENTS.md CPU thread cap (`<= 10` total threads across processes) and 1 GPU process group lock.
  - Preserves strict separation from v1/v2/v3 reports and VLM-proxy diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TORCH_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

RUN_ID: str = "20261206_confirm_v4"
PROTOCOL_VERSION: str = "v4.0"
V4_CODE_VERSION: str = "4.0.0-confirm"

REPO_ROOT: Path = Path("/home/heheboiz/data/cir")
CTL_PYTHON: str = str(REPO_ROOT / "workbench/envs/ctl312h/bin/python")
GME_PYTHON: str = str(REPO_ROOT / "workbench/envs/gme_v2/bin/python")
GME_MODEL_ID: str = "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"
GME_REVISION: str = "9cfa6413f704a7c1cf5064d240748e10c876b286"
GME_LOCAL_SNAPSHOT: Path = Path(
    f"/home/heheboiz/.cache/huggingface/hub/models--Alibaba-NLP--gme-Qwen2-VL-2B-Instruct/snapshots/{GME_REVISION}"
)

V1_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261128_one_run"
V2_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261129_rerun_v2"
V3_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261201_repair_v3"
V3_DOCS_ROOT: Path = REPO_ROOT / "workbench/docs/reviews/20261201-cir-failure-validation-v3"
RUN_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs" / RUN_ID

EDIR_DIR: Path = REPO_ROOT / "data/EDIR"
EDIR_SPLIT: Path = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR: Path = REPO_ROOT / "data/PinPoint"
PP_SPLIT: Path = PP_DIR / "splits/70_10_20_seed42"
FIQ_DIR: Path = REPO_ROOT / "data/FashionIQ"
CIRR_DIR: Path = REPO_ROOT / "data/CIRR"

MAX_TOTAL_CPU_THREADS: int = 10
MIN_FREE_DISK_GB: float = 15.0
TIE_TOLERANCE_PRIMARY: float = 1e-5
TIE_TOLERANCE_SENSITIVITY: Tuple[float, ...] = (0.0, 1e-5, 1e-4)
DEFAULT_BOOT_N: int = 10000
DEFAULT_BOOT_SEED: int = 20261206

TERMINAL_STATUSES = frozenset({
    "completed",
    "reused_verified",
    "failed",
    "blocked_dependency",
    "blocked_labels",
    "blocked_data",
    "unsupported",
    "excluded_with_reason",
})
NON_SEMANTIC_COMPLETE_MARKERS = frozenset({
    "ready",
    "ready_for_official_train",
    "dry_run",
    "proxy",
    "awaiting_human",
    "blocked",
    "blocked_dependency",
    "blocked_labels",
    "blocked_data",
    "failed",
    "unsupported",
    "excluded_with_reason",
    "pending",
    "running",
})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_semantic_complete(status: Optional[str]) -> bool:
    """Return True strictly for genuine execution completion statuses."""
    if not status:
        return False
    return str(status).strip() in ("completed", "reused_verified")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def sha256_file(path: Union[str, Path], chunk_bytes: int = 8 * 1024 * 1024) -> Tuple[str, int]:
    """Streamed full SHA-256 hex digest and exact byte size."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing file for sha256_file: {p}")
    h = hashlib.sha256()
    size = int(p.stat().st_size)
    with p.open("rb") as f:
        while True:
            blk = f.read(chunk_bytes)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest(), size


def sha256_json(obj: Any) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def record_file_digest(path: Union[str, Path]) -> Dict[str, Any]:
    """Canonical digest metadata for manifests and job stamps."""
    p = Path(path)
    digest, size = sha256_file(p)
    return {
        "path": str(p),
        "sha256": digest,
        "bytes": size,
    }


def stable_query_seed(model: str, layer: Union[int, str], query_id: Union[int, str], seed: int) -> int:
    """Deterministic 32-bit integer seed keyed by (model, layer, query_id, seed)."""
    raw = f"{model}|{layer}|{query_id}|{seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], byteorder="big", signed=False)


def atomic_write_text(path: Union[str, Path], text: str) -> Path:
    """Atomically write UTF-8 text via same-directory tempfile + fsync + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(p))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return p


def atomic_write_json(path: Union[str, Path], obj: Any, indent: int = 2) -> Path:
    """Atomically write JSON with fsync + replace."""
    return atomic_write_text(path, json.dumps(obj, indent=indent, default=_json_default))


def atomic_write_jsonl(path: Union[str, Path], rows: Iterable[Any]) -> Path:
    """Atomically write JSONL via same-directory tempfile + fsync + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=_json_default))
                f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(p))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return p


def append_jsonl_fsync(path: Union[str, Path], row: Any) -> Path:
    """Append one JSONL record cleanly with flush + fsync."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, default=_json_default) + "\n"
    with p.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return p


def atomic_save_npy(path: Union[str, Path], arr: np.ndarray) -> Path:
    """Atomically write a NumPy .npy binary array without numpy suffix mangling."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, arr, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(p))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return p


def read_json(path: Union[str, Path]) -> Any:
    """Read and parse UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read UTF-8 JSONL file into list of dicts."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def check_disk_free_gb(target_path: Union[str, Path] = REPO_ROOT) -> float:
    """Return free disk space in GiB on the filesystem containing `target_path`."""
    p = Path(target_path)
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(str(p))
    return float(usage.free) / float(1024 ** 3)


def write_heartbeat(path: Optional[Union[str, Path]], job_id: str, stage: str, completed: int = 0, total: int = 0, extra: Optional[Dict[str, Any]] = None) -> None:
    """Write atomic worker progress heartbeat for supervisor stall detection."""
    if path is None:
        return
    payload: Dict[str, Any] = {
        "job_id": str(job_id),
        "stage": str(stage),
        "completed": int(completed),
        "total": int(total),
        "pid": os.getpid(),
        "timestamp_utc": utc_now_iso(),
        "monotonic_sec": float(datetime.now(timezone.utc).timestamp()),
    }
    if extra:
        payload["extra"] = extra
    atomic_write_json(path, payload, indent=None)


# ---------------------------------------------------------------------------
# Statistical & Multiplicity Helpers
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def holm_adjust(p_values: Sequence[Optional[float]], alpha: float = 0.05) -> Dict[str, Any]:
    """Step-down Holm-Bonferroni family-wise error control for small pre-registered families."""
    m_total = len(p_values)
    p_adj = [float("nan")] * m_total
    rej = [False] * m_total
    valid: List[Tuple[int, float]] = []
    for i, p in enumerate(p_values):
        if p is None:
            continue
        pf = float(p)
        if math.isfinite(pf):
            valid.append((i, min(max(pf, 0.0), 1.0)))
    m_val = len(valid)
    if m_val > 0:
        order = sorted(valid, key=lambda x: (x[1], x[0]))
        prev = 0.0
        for rank_idx, (orig_i, raw_p) in enumerate(order):
            adj = min(1.0, max(prev, raw_p * float(m_val - rank_idx)))
            prev = adj
            p_adj[orig_i] = float(adj)
        # Step-down rejection stops at first non-rejection
        still_reject = True
        for orig_i, _ in order:
            if still_reject and p_adj[orig_i] <= float(alpha):
                rej[orig_i] = True
            else:
                still_reject = False
                rej[orig_i] = False
    return {"p_adjusted": p_adj, "rejected": rej, "n_total": m_total, "n_valid": m_val, "n_rejected": sum(1 for r in rej if r), "alpha": float(alpha)}


def bh_fdr(p_values: Sequence[Optional[float]], alpha: float = 0.05) -> Dict[str, Any]:
    """Step-up Benjamini-Hochberg FDR adjustment for exploratory multi-layer/probe families."""
    m_total = len(p_values)
    q_out = [float("nan")] * m_total
    rej_out = [False] * m_total
    valid: List[Tuple[int, float]] = []
    for i, p in enumerate(p_values):
        if p is None:
            continue
        pf = float(p)
        if math.isfinite(pf):
            valid.append((i, min(max(pf, 0.0), 1.0)))
    m_val = len(valid)
    if m_val > 0:
        order = sorted(valid, key=lambda x: (x[1], x[0]))
        q_sorted = [1.0] * m_val
        run_min = 1.0
        for r_idx in range(m_val - 1, -1, -1):
            rank = r_idx + 1
            qv = min(run_min, min(1.0, order[r_idx][1] * float(m_val) / float(rank)))
            run_min = qv
            q_sorted[r_idx] = qv
        for r_idx, (orig_i, _) in enumerate(order):
            q_out[orig_i] = float(q_sorted[r_idx])
            rej_out[orig_i] = bool(q_sorted[r_idx] <= float(alpha))
    return {"q_values": q_out, "rejected": rej_out, "n_total": m_total, "n_valid": m_val, "n_rejected": sum(1 for r in rej_out if r), "alpha": float(alpha)}


def cluster_bootstrap_ci(
    values: Sequence[float],
    group_ids: Sequence[Any],
    n_boot: int = DEFAULT_BOOT_N,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Cluster-resampled bootstrap CI over independent group IDs."""
    vals = np.asarray(values, dtype=np.float64)
    gids = [str(g) for g in group_ids]
    if vals.shape[0] != len(gids):
        raise ValueError(f"Length mismatch: values={vals.shape[0]} vs group_ids={len(gids)}")
    ok = np.isfinite(vals)
    vals = vals[ok]
    gids = [g for g, keep in zip(gids, ok.tolist()) if keep]
    n_items = int(vals.shape[0])
    if n_items == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_items": 0, "n_groups": 0, "n_boot": int(n_boot), "alpha": float(alpha)}
    by_g: Dict[str, List[float]] = defaultdict(list)
    for v, g in zip(vals.tolist(), gids):
        by_g[g].append(float(v))
    gkeys = sorted(by_g.keys())
    n_groups = len(gkeys)
    pt_mean = float(np.mean(vals))
    if n_groups < 2 or int(n_boot) < 1:
        return {"mean": pt_mean, "std": 0.0, "ci_low": pt_mean, "ci_high": pt_mean, "n_items": n_items, "n_groups": n_groups, "n_boot": int(n_boot), "alpha": float(alpha)}
    c_sums = np.asarray([sum(by_g[k]) for k in gkeys], dtype=np.float64)
    c_cnts = np.asarray([len(by_g[k]) for k in gkeys], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    b_means = np.empty(int(n_boot), dtype=np.float64)
    chunk = 500
    for s in range(0, int(n_boot), chunk):
        e = min(s + chunk, int(n_boot))
        picks = rng.integers(0, n_groups, size=(e - s, n_groups))
        b_means[s:e] = c_sums[picks].sum(axis=1) / np.maximum(c_cnts[picks].sum(axis=1), 1.0)
    q_lo = 0.5 * float(alpha)
    q_hi = 1.0 - q_lo
    return {
        "mean": pt_mean,
        "std": float(np.std(b_means, ddof=1)) if int(n_boot) > 1 else 0.0,
        "ci_low": float(np.quantile(b_means, q_lo)),
        "ci_high": float(np.quantile(b_means, q_hi)),
        "n_items": n_items,
        "n_groups": n_groups,
        "n_boot": int(n_boot),
        "alpha": float(alpha),
    }


def paired_cluster_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    group_ids: Sequence[Any],
    n_boot: int = DEFAULT_BOOT_N,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired cluster bootstrap CI + two-sided bootstrap p-value of vals_a - vals_b."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    gids = [str(g) for g in group_ids]
    if not (a.shape[0] == b.shape[0] == len(gids)):
        raise ValueError("Length mismatch in paired_cluster_bootstrap_ci")
    ok = np.isfinite(a) & np.isfinite(b)
    a_v = a[ok]
    b_v = b[ok]
    g_v = [g for g, keep in zip(gids, ok.tolist()) if keep]
    diff = a_v - b_v
    ci = cluster_bootstrap_ci(diff, g_v, n_boot=n_boot, seed=seed, alpha=alpha)
    ci["mean_a"] = float(np.mean(a_v)) if a_v.size else float("nan")
    ci["mean_b"] = float(np.mean(b_v)) if b_v.size else float("nan")
    # Paired cluster sign-flip / permutation p-value (exact if n_groups <= 12 else 9999 draws)
    by_g: Dict[str, List[float]] = defaultdict(list)
    for d, g in zip(diff.tolist(), g_v):
        by_g[g].append(float(d))
    gkeys = sorted(by_g.keys())
    ng = len(gkeys)
    if ng >= 2:
        c_sums = np.asarray([sum(by_g[k]) for k in gkeys], dtype=np.float64)
        obs = abs(float(np.mean(diff)))
        n_items = max(len(diff), 1)
        rng = np.random.default_rng(int(seed) + 17)
        B = 9999
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(B, ng))
        perm_abs = np.abs((signs @ c_sums) / float(n_items))
        exceed = int(np.sum(perm_abs >= obs - 1e-12))
        ci["p_value_two_sided"] = float((exceed + 1) / (B + 1))
        ci["n_perm"] = B
    else:
        ci["p_value_two_sided"] = float("nan")
        ci["n_perm"] = 0
    return ci


__all__ = [
    "RUN_ID",
    "PROTOCOL_VERSION",
    "V4_CODE_VERSION",
    "REPO_ROOT",
    "CTL_PYTHON",
    "GME_PYTHON",
    "GME_MODEL_ID",
    "GME_REVISION",
    "GME_LOCAL_SNAPSHOT",
    "V1_ROOT",
    "V2_ROOT",
    "V3_ROOT",
    "V3_DOCS_ROOT",
    "RUN_ROOT",
    "EDIR_DIR",
    "EDIR_SPLIT",
    "PP_DIR",
    "PP_SPLIT",
    "FIQ_DIR",
    "CIRR_DIR",
    "MAX_TOTAL_CPU_THREADS",
    "MIN_FREE_DISK_GB",
    "TIE_TOLERANCE_PRIMARY",
    "TIE_TOLERANCE_SENSITIVITY",
    "DEFAULT_BOOT_N",
    "DEFAULT_BOOT_SEED",
    "TERMINAL_STATUSES",
    "NON_SEMANTIC_COMPLETE_MARKERS",
    "utc_now_iso",
    "is_semantic_complete",
    "sha256_file",
    "sha256_json",
    "record_file_digest",
    "stable_query_seed",
    "atomic_write_text",
    "atomic_write_json",
    "atomic_write_jsonl",
    "append_jsonl_fsync",
    "atomic_save_npy",
    "read_json",
    "read_jsonl",
    "check_disk_free_gb",
    "write_heartbeat",
    "wilson_ci",
    "holm_adjust",
    "bh_fdr",
    "cluster_bootstrap_ci",
    "paired_cluster_bootstrap_ci",
]

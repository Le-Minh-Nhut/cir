"""Shared constants, deterministic hashing, atomic I/O, and exact retrieval/stat primitives for v3.

Strict constraints:
  - Python 3.9+ compatible across all 16 model virtualenvs + ctl312h + gme_v2 (no scipy import!).
  - Exact deterministic tie-breaking by (-float64(score), str(candidate_id)).
  - Multi-positive evaluation uses ALL positives (never truncated to top-10) and handles ref==pos cleanly.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np

RUN_ID: str = "20261201_repair_v3"
PROTOCOL_VERSION: str = "v3.0"
V3_CODE_VERSION: str = "3.0.0-repair"

REPO_ROOT: Path = Path("/home/heheboiz/data/cir")
V1_ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261128_one_run"
V2_ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs/20261129_rerun_v2"
V3_ARTIFACT_ROOT: Path = REPO_ROOT / "workbench/artifacts/probe_runs" / RUN_ID
V3_DOCS_ROOT: Path = REPO_ROOT / "workbench/docs/reviews/20261201-cir-failure-validation-v3"

# Locked tie tolerance & practical effect thresholds carried forward from run_manifest_v2.json
TIE_TOLERANCE_PRIMARY: float = 1e-5
TIE_TOLERANCE_SENSITIVITY: Tuple[float, ...] = (0.0, 1e-5, 1e-4)

PRACTICAL_EFFECT_THRESHOLDS: Dict[str, float] = {
    "F29_net_gallery_gain_min": 0.01,
    "F04_cond_drop_min": 0.05,
    "F04_v04_min_over_mean_gain_min": 0.02,
    "F14_same_scene_vs_matched_other_min": 0.02,
    "V03_full_gallery_delta_min": 0.005,
}


# ---------------------------------------------------------------------------
# Hashing Helpers (full SHA-256 vs explicitly named 2 MiB fast fingerprint)
# ---------------------------------------------------------------------------

def full_sha256(path: Union[str, Path], chunk_bytes: int = 8 * 1024 * 1024) -> Tuple[str, int]:
    """Compute streamed full 64-hex SHA-256 digest and exact byte size of `path`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot compute full_sha256; file does not exist: {p}")
    h = hashlib.sha256()
    size = p.stat().st_size
    with p.open("rb") as f:
        while True:
            blk = f.read(chunk_bytes)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest(), int(size)


def fast_fingerprint_2mib_sha256(path: Union[str, Path], chunk_bytes: int = 2 * 1024 * 1024) -> Tuple[str, int]:
    """Explicit non-full fast fingerprint: size + 2 MiB head + 2 MiB tail. Never call this `sha256`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot compute fast_fingerprint_2mib_sha256; file does not exist: {p}")
    size = int(p.stat().st_size)
    h = hashlib.sha256()
    h.update(f"fast_2mib_v1:{size}\0".encode("utf-8"))
    with p.open("rb") as f:
        h.update(f.read(min(size, chunk_bytes)))
        if size > chunk_bytes:
            f.seek(max(0, size - chunk_bytes))
            h.update(f.read(chunk_bytes))
    return h.hexdigest(), size


def record_file_digest(path: Union[str, Path]) -> Dict[str, Any]:
    """Return canonical full SHA-256 + byte size record for artifact ledgers."""
    p = Path(path)
    digest, size = full_sha256(p)
    return {
        "path": str(p),
        "full_sha256": digest,
        "file_size_bytes": size,
        "size_bytes": size,
    }


# ---------------------------------------------------------------------------
# Atomic JSON / JSONL I/O
# ---------------------------------------------------------------------------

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


def write_json_atomic(path: Union[str, Path], obj: Any, indent: int = 2) -> Path:
    """Atomically write JSON via same-directory temp file + fsync + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=indent, default=_json_default)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(p))
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return p


def write_jsonl_atomic(path: Union[str, Path], rows: Iterable[Any]) -> Path:
    """Atomically write JSONL via same-directory temp file + fsync + os.replace."""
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


def read_json(path: Union[str, Path]) -> Any:
    """Read and parse a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of parsed records."""
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Deterministic Ranking & Multi-Positive Retrieval Metrics
# ---------------------------------------------------------------------------

def _as_float64_scores(scores: Sequence[float]) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D scores array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Expected non-empty scores array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Scores contain non-finite values (NaN or Inf)")
    return arr


def _order_descending_by_score_and_id(
    scores_arr: np.ndarray,
    ids_list: Sequence[str],
) -> np.ndarray:
    """Exact (-float64(score), str(candidate_id)) ordering via lexsort with Python fallback."""
    n = len(ids_list)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n <= 1024 or any("\x00" in x for x in ids_list):
        return np.asarray(sorted(range(n), key=lambda i: (-float(scores_arr[i]), ids_list[i])), dtype=np.int64)
    ids_np = np.asarray(ids_list, dtype=np.str_)
    return np.lexsort((ids_np, -scores_arr)).astype(np.int64)


def rank_candidates_deterministic(
    scores: Sequence[float],
    candidate_ids: Sequence[str],
    tie_tol: float = 0.0,
) -> Dict[str, Any]:
    """Rank candidates descending by float64 score, breaking ties by ascending global str(candidate_id)."""
    scores_arr = _as_float64_scores(scores)
    ids_list = [str(cid) for cid in candidate_ids]
    if len(ids_list) != scores_arr.shape[0]:
        raise ValueError(f"Length mismatch: scores={scores_arr.shape[0]} vs candidate_ids={len(ids_list)}")

    order = _order_descending_by_score_and_id(scores_arr, ids_list)
    ranked_scores = scores_arr[order]
    ranked_ids = [ids_list[int(i)] for i in order]

    top1_sc = float(ranked_scores[0])
    exact_top1_cnt = int(np.sum(ranked_scores == top1_sc))
    tol_top1_cnt = int(np.sum(np.abs(ranked_scores - top1_sc) <= float(tie_tol)))

    # Count exact-score tie groups across the full ranking
    n_exact_ties_total = 0
    if len(ranked_scores) > 1:
        eq_adj = ranked_scores[1:] == ranked_scores[:-1]
        n_exact_ties_total = int(np.sum(eq_adj))

    return {
        "ranked_indices": order,
        "ranked_ids": ranked_ids,
        "ranked_scores": ranked_scores,
        "top1_id": ranked_ids[0],
        "top1_score": top1_sc,
        "n_ties_at_top1": max(0, exact_top1_cnt - 1),
        "n_tol_ties_at_top1": max(0, tol_top1_cnt - 1),
        "top1_tie_group_size": exact_top1_cnt,
        "n_exact_adjacent_ties": n_exact_ties_total,
    }


def _topk_indices_det(scores_arr: np.ndarray, ids_list: Sequence[str], k: int) -> np.ndarray:
    """Exact top-k indices matching (-float64(score), str(id)) without full string sort on 109k galleries."""
    n = int(scores_arr.shape[0])
    k_use = min(int(k), n)
    if k_use <= 0:
        return np.empty(0, dtype=np.int64)
    if k_use == n:
        return _order_descending_by_score_and_id(scores_arr, ids_list)
    thr = float(np.partition(scores_arr, n - k_use)[n - k_use])
    cand_idx = np.flatnonzero(scores_arr >= thr)
    sub_scores = scores_arr[cand_idx]
    sub_ids = [ids_list[int(i)] for i in cand_idx]
    sub_ord = _order_descending_by_score_and_id(sub_scores, sub_ids)
    return cand_idx[sub_ord[:k_use]]


def _det_rank_of_index(scores_arr: np.ndarray, ids_list: Sequence[str], idx: int) -> int:
    """1-based exact rank of `idx` under (-float64(score), str(id)) without full array sort."""
    sc_target = float(scores_arr[idx])
    id_target = ids_list[idx]
    n_gt = int(np.sum(scores_arr > sc_target))
    eq_indices = np.flatnonzero(scores_arr == sc_target)
    if eq_indices.shape[0] <= 1:
        return n_gt + 1
    n_eq_before = sum(1 for j in eq_indices.tolist() if j != idx and ids_list[j] < id_target)
    return n_gt + n_eq_before + 1


def compute_query_retrieval_metrics(
    scores: Sequence[float],
    candidate_ids: Sequence[str],
    pos_ids: Sequence[str],
    ref_id: Optional[str] = None,
    exclude_ref: bool = False,
    k_list: Sequence[int] = (1, 5, 10, 50),
    map_k: int = 10,
    tie_tol: float = TIE_TOLERANCE_PRIMARY,
) -> Dict[str, Any]:
    """Compute exact per-query retrieval metrics over ALL positives with deterministic (-score, id) ties."""
    scores_raw = _as_float64_scores(scores)
    ids_raw = [str(c) for c in candidate_ids]
    n_raw = len(ids_raw)
    if scores_raw.shape[0] != n_raw:
        raise ValueError(f"Length mismatch: scores={scores_raw.shape[0]} vs candidate_ids={n_raw}")
    if len(set(ids_raw)) != n_raw:
        raise ValueError("candidate_ids must contain unique global candidate IDs")

    pos_unique_raw = {str(p) for p in pos_ids}
    ref_str = str(ref_id) if ref_id is not None else None
    id_to_raw_idx = {cid: i for i, cid in enumerate(ids_raw)}

    ref_in_gallery = (ref_str is not None) and (ref_str in id_to_raw_idx)
    ref_is_positive = (ref_str is not None) and (ref_str in pos_unique_raw)

    # Raw reference diagnostics before any NoRef filtering
    raw_top1_idx = int(_topk_indices_det(scores_raw, ids_raw, 1)[0])
    raw_top1_id = ids_raw[raw_top1_idx]
    ref_rank_raw: Optional[int] = None
    if ref_in_gallery and ref_str is not None:
        ref_rank_raw = _det_rank_of_index(scores_raw, ids_raw, id_to_raw_idx[ref_str])
    ref_copy_at1 = bool(ref_str is not None and raw_top1_id == ref_str)

    # Protocol filtering when exclude_ref=True: cleanly remove ref_id from BOTH gallery & protocol positive set!
    if exclude_ref and ref_in_gallery and ref_str is not None:
        ref_raw_i = id_to_raw_idx[ref_str]
        keep_mask = np.ones(n_raw, dtype=bool)
        keep_mask[ref_raw_i] = False
        scores_eff = scores_raw[keep_mask]
        ids_eff = [cid for i, cid in enumerate(ids_raw) if i != ref_raw_i]
        protocol_pos = pos_unique_raw - {ref_str}
        ref_rank_eff: Optional[int] = None
    else:
        scores_eff = scores_raw
        ids_eff = ids_raw
        protocol_pos = set(pos_unique_raw)
        ref_rank_eff = ref_rank_raw

    n_eff = len(ids_eff)
    if n_eff == 0:
        raise ValueError("No candidates remain after exclude_ref filtering")

    eff_id_to_idx = {cid: i for i, cid in enumerate(ids_eff)}
    valid_pos_ids = sorted(p for p in protocol_pos if p in eff_id_to_idx)
    missing_pos_ids = sorted(p for p in protocol_pos if p not in eff_id_to_idx)

    # Top-1 tie counts on the effective gallery
    top_eff_k = _topk_indices_det(scores_eff, ids_eff, max(1, int(map_k)))
    top1_eff_sc = float(scores_eff[int(top_eff_k[0])])
    n_ties_at_top1 = max(0, int(np.sum(scores_eff == top1_eff_sc)) - 1)
    n_tol_ties_at_top1 = max(0, int(np.sum(np.abs(scores_eff - top1_eff_sc) <= float(tie_tol))) - 1)

    ks = [int(k) for k in k_list]
    if not protocol_pos or not valid_pos_ids:
        return {
            "n_gallery_eff": n_eff,
            "n_protocol_pos": len(protocol_pos),
            "n_valid_pos_in_gallery": len(valid_pos_ids),
            "missing_pos_ids": missing_pos_ids,
            "ref_in_gallery": ref_in_gallery,
            "ref_is_positive": ref_is_positive,
            "exclude_ref": bool(exclude_ref),
            "ref_rank_raw": ref_rank_raw,
            "ref_rank": ref_rank_eff,
            "ref_copy_at1": ref_copy_at1,
            "n_ties_at_top1": n_ties_at_top1,
            "n_tol_ties_at_top1": n_tol_ties_at_top1,
            "positive_ranks": [],
            "best_pos_rank": None,
            "best_pos_rank_optimistic": None,
            "best_pos_rank_pessimistic": None,
            "r_at_k": {k: 0.0 for k in ks},
            "ap_at_k": 0.0,
            "ap_denom": int(min(len(protocol_pos), int(map_k))) if protocol_pos else 0,
            "top1_id": ids_eff[int(top_eff_k[0])],
            "top1_score": top1_eff_sc,
        }

    # Exact 1-based deterministic ranks for ALL valid positives (invariant to pos_ids input order!)
    valid_pos_indices = [eff_id_to_idx[p] for p in valid_pos_ids]
    positive_ranks = sorted(_det_rank_of_index(scores_eff, ids_eff, idx) for idx in valid_pos_indices)
    best_rk = int(positive_ranks[0])

    # Optimistic vs pessimistic bounds for best positive under exact-score ties
    best_pos_sc = max(float(scores_eff[idx]) for idx in valid_pos_indices)
    n_gt_best = int(np.sum(scores_eff > best_pos_sc))
    n_eq_best = int(np.sum(scores_eff == best_pos_sc))
    n_pos_at_best = sum(1 for idx in valid_pos_indices if float(scores_eff[idx]) == best_pos_sc)
    n_neg_at_best = max(0, n_eq_best - n_pos_at_best)
    best_rk_opt = n_gt_best + 1
    best_rk_pess = best_rk_opt + n_neg_at_best

    r_at_k = {k: (1.0 if best_rk <= k else 0.0) for k in ks}

    # Exact AP@map_k with protocol-consistent denominator `min(len(protocol_pos), map_k)`
    valid_pos_idx_set = set(valid_pos_indices)
    k_eval = min(int(map_k), n_eff)
    top_map = top_eff_k[:k_eval]
    hits = 0
    sum_prec = 0.0
    for rk_1based, ci in enumerate(top_map.tolist(), start=1):
        if ci in valid_pos_idx_set:
            hits += 1
            sum_prec += hits / rk_1based
    ap_denom = int(min(len(protocol_pos), int(map_k)))
    ap_at_k = float(sum_prec / ap_denom) if ap_denom > 0 else 0.0

    return {
        "n_gallery_eff": n_eff,
        "n_protocol_pos": len(protocol_pos),
        "n_valid_pos_in_gallery": len(valid_pos_ids),
        "missing_pos_ids": missing_pos_ids,
        "ref_in_gallery": ref_in_gallery,
        "ref_is_positive": ref_is_positive,
        "exclude_ref": bool(exclude_ref),
        "ref_rank_raw": ref_rank_raw,
        "ref_rank": ref_rank_eff,
        "ref_copy_at1": ref_copy_at1,
        "n_ties_at_top1": n_ties_at_top1,
        "n_tol_ties_at_top1": n_tol_ties_at_top1,
        "positive_ranks": positive_ranks,
        "best_pos_rank": best_rk,
        "best_pos_rank_optimistic": best_rk_opt,
        "best_pos_rank_pessimistic": best_rk_pess,
        "r_at_k": r_at_k,
        "ap_at_k": ap_at_k,
        "ap_denom": ap_denom,
        "top1_id": ids_eff[int(top_eff_k[0])],
        "top1_score": top1_eff_sc,
    }


# ---------------------------------------------------------------------------
# Cluster Bootstrap CIs, Numerically Stable Soft-Min, and BH-FDR
# ---------------------------------------------------------------------------

def cluster_bootstrap_ci(
    values: Sequence[float],
    group_ids: Sequence[Any],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Resample independent clusters (`group_ids`) with replacement to estimate mean, std, and CI."""
    vals = np.asarray(values, dtype=np.float64)
    gids = [str(g) for g in group_ids]
    if vals.shape[0] != len(gids):
        raise ValueError(f"Length mismatch: values={vals.shape[0]} vs group_ids={len(gids)}")
    valid_mask = np.isfinite(vals)
    vals = vals[valid_mask]
    gids = [g for g, ok in zip(gids, valid_mask.tolist()) if ok]

    n_items = int(vals.shape[0])
    if n_items == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_items": 0,
            "n_groups": 0,
            "n_boot": int(n_boot),
            "alpha": float(alpha),
        }

    by_g: Dict[str, List[float]] = defaultdict(list)
    for v, g in zip(vals.tolist(), gids):
        by_g[g].append(float(v))
    gkeys = sorted(by_g.keys())
    n_groups = len(gkeys)
    pt_mean = float(np.mean(vals))

    if n_groups < 2 or int(n_boot) < 1:
        return {
            "mean": pt_mean,
            "std": 0.0,
            "ci_low": pt_mean,
            "ci_high": pt_mean,
            "n_items": n_items,
            "n_groups": n_groups,
            "n_boot": int(n_boot),
            "alpha": float(alpha),
        }

    c_sums = np.asarray([sum(by_g[k]) for k in gkeys], dtype=np.float64)
    c_cnts = np.asarray([len(by_g[k]) for k in gkeys], dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Chunk draws so very large (n_boot, n_groups) never spikes memory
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
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired cluster bootstrap CI of `vals_a - vals_b` clustered on `group_ids`."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    gids = [str(g) for g in group_ids]
    if not (a.shape[0] == b.shape[0] == len(gids)):
        raise ValueError(f"Length mismatch: vals_a={a.shape[0]}, vals_b={b.shape[0]}, group_ids={len(gids)}")
    ok = np.isfinite(a) & np.isfinite(b)
    a_v = a[ok]
    b_v = b[ok]
    g_v = [g for g, flag in zip(gids, ok.tolist()) if flag]
    diff = a_v - b_v
    ci = cluster_bootstrap_ci(diff, g_v, n_boot=n_boot, seed=seed, alpha=alpha)
    ci["mean_a"] = float(np.mean(a_v)) if a_v.size else float("nan")
    ci["mean_b"] = float(np.mean(b_v)) if b_v.size else float("nan")
    return ci


def soft_min_stable(scores_matrix: Sequence[Sequence[float]], tau: float) -> np.ndarray:
    """Numerically stable soft-min `-tau * (logsumexp(-s / tau) - log(m))` along axis=-1."""
    arr = np.asarray(scores_matrix, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] == 0:
        raise ValueError(f"scores_matrix must have non-zero last dimension, got shape {arr.shape}")
    tau_f = float(tau)
    if not math.isfinite(tau_f) or tau_f < 0.0:
        raise ValueError(f"tau must be finite and >= 0, got {tau}")
    if tau_f == 0.0:
        return np.min(arr, axis=-1)
    scaled = -arr / tau_f
    m_max = np.max(scaled, axis=-1, keepdims=True)
    # Every exponent in `scaled - m_max` is <= 0.0, preventing overflow; mean >= 1/m prevents log(0).
    exp_shifted = np.exp(scaled - m_max)
    log_mean_exp = np.log(np.mean(exp_shifted, axis=-1))
    return -tau_f * (m_max.squeeze(-1) + log_mean_exp)


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> Dict[str, Any]:
    """Exact sorted step-up Benjamini-Hochberg FDR controlling NaNs safely outside the valid test family."""
    m_total = len(p_values)
    q_out: List[float] = [float("nan")] * m_total
    rej_out: List[bool] = [False] * m_total

    valid_pairs: List[Tuple[int, float]] = []
    for idx, p in enumerate(p_values):
        if p is None:
            continue
        try:
            pf = float(p)
        except (TypeError, ValueError):
            continue
        if math.isfinite(pf):
            valid_pairs.append((idx, min(max(pf, 0.0), 1.0)))

    m_valid = len(valid_pairs)
    if m_valid > 0:
        sorted_valid = sorted(valid_pairs, key=lambda x: (x[1], x[0]))
        q_sorted = [1.0] * m_valid
        running_min = 1.0
        for rank_idx in range(m_valid - 1, -1, -1):
            rank = rank_idx + 1
            raw_p = sorted_valid[rank_idx][1]
            q_val = min(running_min, min(1.0, raw_p * float(m_valid) / float(rank)))
            running_min = q_val
            q_sorted[rank_idx] = q_val
        for rank_idx, (orig_i, _) in enumerate(sorted_valid):
            qv = float(q_sorted[rank_idx])
            q_out[orig_i] = qv
            rej_out[orig_i] = bool(qv <= float(alpha))

    return {
        "q_values": q_out,
        "rejected": rej_out,
        "n_total": m_total,
        "n_valid": m_valid,
        "n_rejected": sum(1 for r in rej_out if r),
        "alpha": float(alpha),
    }


__all__ = [
    "RUN_ID",
    "PROTOCOL_VERSION",
    "V3_CODE_VERSION",
    "REPO_ROOT",
    "V1_ARTIFACT_ROOT",
    "V2_ARTIFACT_ROOT",
    "V3_ARTIFACT_ROOT",
    "V3_DOCS_ROOT",
    "TIE_TOLERANCE_PRIMARY",
    "TIE_TOLERANCE_SENSITIVITY",
    "PRACTICAL_EFFECT_THRESHOLDS",
    "full_sha256",
    "fast_fingerprint_2mib_sha256",
    "record_file_digest",
    "write_json_atomic",
    "write_jsonl_atomic",
    "read_json",
    "read_jsonl",
    "rank_candidates_deterministic",
    "compute_query_retrieval_metrics",
    "cluster_bootstrap_ci",
    "paired_cluster_bootstrap_ci",
    "soft_min_stable",
    "benjamini_hochberg",
]

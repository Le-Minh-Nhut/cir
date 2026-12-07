"""Strict fingerprint, output-digest, schema, row-count, and GME config cache validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from workbench.probes_v4 import (
    PROTOCOL_VERSION,
    is_semantic_complete,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
)
from workbench.probes_v4.specs import JobSpec


def _has_nonfinite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_nonfinite(v) for v in obj)
    return False


class CacheValidator:
    """Computes full job fingerprints and validates cached artifacts + GME caches."""

    @staticmethod
    def compute_code_digest(code_paths: Sequence[str]) -> Dict[str, str]:
        digests: Dict[str, str] = {}
        for cp in sorted(set(str(x) for x in code_paths)):
            p = Path(cp)
            if p.is_file():
                digests[str(p)], _ = sha256_file(p)
            else:
                digests[str(p)] = "MISSING"
        return digests

    @classmethod
    def compute_job_fingerprint(
        cls,
        spec: JobSpec,
        active_label_hash: str = "none",
    ) -> str:
        """Compute full deterministic fingerprint; label hash only enters if label_gate != 'none'."""
        payload = {
            "job_id": spec.job_id,
            "protocol": spec.protocol or PROTOCOL_VERSION,
            "model": spec.model,
            "checkpoint": spec.checkpoint,
            "config": spec.config,
            "cohort": spec.cohort,
            "seed": spec.seed,
            "input_hashes": spec.input_hashes,
            "code_digests": cls.compute_code_digest(spec.code_paths),
            "label_gate": spec.label_gate,
            "label_hash": active_label_hash if spec.label_gate != "none" else "label_independent",
        }
        return sha256_json(payload)

    @staticmethod
    def validate_output_artifact(
        path_str: str,
        required_keys: Sequence[str],
        min_rows: Optional[int] = None,
        exact_rows: Optional[int] = None,
        check_finiteness: bool = True,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Validate schema, row counts, and numeric finiteness for one JSON/JSONL/CSV/NPY output."""
        p = Path(path_str)
        if not p.is_file():
            return False, f"missing_output:{p}", {}
        if p.stat().st_size == 0:
            return False, f"empty_output:{p}", {}
        try:
            if p.suffix == ".json":
                data = read_json(p)
                if isinstance(data, dict):
                    missing_k = [k for k in required_keys if k not in data]
                    if missing_k:
                        return False, f"missing_json_keys:{p}:{missing_k}", {}
                    if check_finiteness and _has_nonfinite(data):
                        return False, f"nonfinite_json:{p}", {}
                    rows = len(data)
                elif isinstance(data, list):
                    rows = len(data)
                    if exact_rows is not None and rows != int(exact_rows):
                        return False, f"exact_rows_mismatch:{p}:{rows}!={exact_rows}", {}
                    if min_rows is not None and rows < int(min_rows):
                        return False, f"min_rows_mismatch:{p}:{rows}<{min_rows}", {}
                    if check_finiteness and _has_nonfinite(data):
                        return False, f"nonfinite_json_list:{p}", {}
                else:
                    return False, f"unexpected_json_type:{p}", {}
            elif p.suffix == ".jsonl":
                recs = read_jsonl(p)
                rows = len(recs)
                if exact_rows is not None and rows != int(exact_rows):
                    return False, f"exact_rows_mismatch:{p}:{rows}!={exact_rows}", {}
                if min_rows is not None and rows < int(min_rows):
                    return False, f"min_rows_mismatch:{p}:{rows}<{min_rows}", {}
                for i, r in enumerate(recs):
                    if not isinstance(r, dict):
                        return False, f"jsonl_row_not_dict:{p}:row={i}", {}
                    miss = [k for k in required_keys if k not in r]
                    if miss:
                        return False, f"missing_jsonl_keys:{p}:row={i}:{miss}", {}
                    if check_finiteness and _has_nonfinite(r):
                        return False, f"nonfinite_jsonl:{p}:row={i}", {}
            elif p.suffix == ".csv":
                lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not lines:
                    return False, f"empty_csv:{p}", {}
                header = [c.strip() for c in lines[0].split(",")]
                miss = [k for k in required_keys if k not in header]
                if miss:
                    return False, f"missing_csv_cols:{p}:{miss}", {}
                rows = len(lines) - 1
                if exact_rows is not None and rows != int(exact_rows):
                    return False, f"exact_rows_mismatch:{p}:{rows}!={exact_rows}", {}
                if min_rows is not None and rows < int(min_rows):
                    return False, f"min_rows_mismatch:{p}:{rows}<{min_rows}", {}
            elif p.suffix == ".npy":
                arr = np.load(p, mmap_mode="r")
                if arr.ndim < 1:
                    return False, f"bad_npy_ndim:{p}:{arr.ndim}", {}
                rows = int(arr.shape[0])
                if exact_rows is not None and rows != int(exact_rows):
                    return False, f"exact_rows_mismatch:{p}:{rows}!={exact_rows}", {}
                if min_rows is not None and rows < int(min_rows):
                    return False, f"min_rows_mismatch:{p}:{rows}<{min_rows}", {}
                if check_finiteness:
                    for off in range(0, rows, 4096):
                        if not bool(np.all(np.isfinite(arr[off : min(off + 4096, rows)]))):
                            return False, f"nonfinite_npy:{p}", {}
            else:
                # Markdown / text / pt artifacts
                rows = 1
        except Exception as exc:
            return False, f"parse_error:{p}:{type(exc).__name__}:{exc}", {}

        digest, size = sha256_file(p)
        return True, "ok", {"path": str(p), "sha256": digest, "bytes": size, "rows": rows}

    @classmethod
    def validate_all_outputs(cls, spec: JobSpec) -> Tuple[bool, str, List[Dict[str, Any]]]:
        """Validate every declared output path of `spec`."""
        digests: List[Dict[str, Any]] = []
        row_spec = spec.expected_rows or {}
        exact_map = row_spec.get("exact", {}) if isinstance(row_spec, dict) else {}
        min_map = row_spec.get("min", {}) if isinstance(row_spec, dict) else {}
        check_fin = "no_finiteness" not in (spec.validators or [])
        for out_p in spec.output_paths:
            name = Path(out_p).name
            req_keys = spec.output_schema.get(name, spec.output_schema.get(out_p, []))
            ok, reason, meta = cls.validate_output_artifact(
                out_p,
                required_keys=req_keys,
                min_rows=min_map.get(name, min_map.get(out_p)),
                exact_rows=exact_map.get(name, exact_map.get(out_p)),
                check_finiteness=check_fin,
            )
            if not ok:
                return False, reason, []
            digests.append(meta)
        return True, "ok", digests

    @classmethod
    def verify_cached_job(
        cls,
        spec: JobSpec,
        stamp_path: Path,
        active_label_hash: str = "none",
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Return (can_reuse, reason, verified_stamp) ONLY after verifying hashes + schema + rows."""
        if not stamp_path.is_file():
            return False, "no_stamp", None
        try:
            stamp = read_json(stamp_path)
        except Exception as exc:
            return False, f"corrupt_stamp:{exc}", None

        status = stamp.get("status")
        if not is_semantic_complete(status):
            return False, f"non_complete_stamp:{status}", None

        expected_fp = cls.compute_job_fingerprint(spec, active_label_hash=active_label_hash)
        if stamp.get("fingerprint") != expected_fp:
            return False, "fingerprint_mismatch", None

        recorded = {o.get("path"): o for o in stamp.get("outputs", []) if isinstance(o, dict)}
        if not recorded:
            return False, "empty_stamp_outputs", None

        ok, reason, current_digests = cls.validate_all_outputs(spec)
        if not ok:
            return False, reason, None

        for cur in current_digests:
            rec = recorded.get(cur["path"])
            if rec is None:
                return False, f"unrecorded_output:{cur['path']}", None
            if rec.get("sha256") != cur["sha256"] or int(rec.get("bytes", -1)) != int(cur["bytes"]):
                return False, f"digest_mismatch:{cur['path']}", None

        return True, "verified_digest_match", stamp


class GmeCacheKey:
    """Strict encoder-config + ID-order + dtype cache validator for GME embeddings."""

    REQUIRED_CONFIG_KEYS = (
        "model_id",
        "hf_revision",
        "code_sha256",
        "min_image_tokens",
        "max_image_tokens",
        "preprocess_policy",
        "actual_compute_dtype",
        "storage_dtype",
        "normalization",
        "scorer",
        "instructions",
    )

    @classmethod
    def validate_manifest(
        cls,
        manifest_path: Path,
        expected_config: Dict[str, Any],
        expected_ids: Optional[Sequence[str]] = None,
        emb_npy_path: Optional[Path] = None,
    ) -> Tuple[bool, str]:
        if not manifest_path.is_file():
            return False, "missing_gme_manifest"
        try:
            m = read_json(manifest_path)
        except Exception as exc:
            return False, f"corrupt_gme_manifest:{exc}"

        enc = m.get("encoder_config")
        if not isinstance(enc, dict):
            return False, "missing_encoder_config"
        for k in cls.REQUIRED_CONFIG_KEYS:
            if k not in expected_config:
                continue
            if enc.get(k) != expected_config.get(k):
                return False, f"encoder_config_mismatch:{k}:{enc.get(k)}!={expected_config.get(k)}"

        if expected_ids is not None:
            exp_sha = sha256_json(list(expected_ids))
            if m.get("ids_sha256") != exp_sha or int(m.get("n_items", -1)) != len(expected_ids):
                return False, "ids_order_mismatch"

        if emb_npy_path is not None:
            if not emb_npy_path.is_file():
                return False, "missing_emb_npy"
            cur_sha, cur_bytes = sha256_file(emb_npy_path)
            if m.get("emb_sha256") != cur_sha or int(m.get("emb_bytes", -1)) != cur_bytes:
                return False, "emb_digest_mismatch"
            arr = np.load(emb_npy_path, mmap_mode="r")
            if expected_ids is not None and arr.shape[0] != len(expected_ids):
                return False, "emb_shape_mismatch"

        return True, "ok"


__all__ = [
    "CacheValidator",
    "GmeCacheKey",
]

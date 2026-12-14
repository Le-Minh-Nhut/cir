"""Codex 6.1-sol-high blind visual judge runner, validator, cache, and reconciler."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image

from workbench.failure_impact_ranking import (
    ARTIFACT_ROOT,
    CODEX_MODEL_SLUG,
    CODEX_REASONING_EFFORT,
    EDIR_DIR,
    JUDGE_OBSERVABLE_FIDS,
    JUDGE_REQUESTED,
    LABEL_SOURCE_CODEX,
)

PROMPT_VERSION = "codex_judge_v1.0"

INSTRUCTION_STATUSES = ("clear", "ambiguous", "contradictory", "underspecified")
RELEVANCE_ENUM = ("relevant", "irrelevant", "ambiguous", "insufficient_visual_evidence")
OBS_STATUS_ENUM = ("present", "absent", "uncertain", "not_applicable")

JUDGE_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "query_id_blind",
        "pass_id",
        "instruction_status",
        "instruction_evidence",
        "candidates",
        "pool_notes",
        "limitations",
    ],
    "properties": {
        "query_id_blind": {"type": "string"},
        "pass_id": {"type": "string", "enum": ["A", "B", "C"]},
        "instruction_status": {"type": "string", "enum": list(INSTRUCTION_STATUSES)},
        "instruction_evidence": {"type": "string"},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "candidate_id_blind",
                    "relevance",
                    "satisfied_constraints",
                    "violated_constraints",
                    "uncertain_constraints",
                    "observations",
                ],
                "properties": {
                    "candidate_id_blind": {"type": "string"},
                    "relevance": {"type": "string", "enum": list(RELEVANCE_ENUM)},
                    "satisfied_constraints": {"type": "array", "items": {"type": "string"}},
                    "violated_constraints": {"type": "array", "items": {"type": "string"}},
                    "uncertain_constraints": {"type": "array", "items": {"type": "string"}},
                    "observations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["failure_id", "status", "evidence"],
                            "properties": {
                                "failure_id": {"type": "string", "enum": list(JUDGE_OBSERVABLE_FIDS)},
                                "status": {"type": "string", "enum": list(OBS_STATUS_ENUM)},
                                "evidence": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
        "pool_notes": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "possible_multiple_valid_candidates",
                "possible_annotation_ambiguity",
                "summary",
            ],
            "properties": {
                "possible_multiple_valid_candidates": {"type": "boolean"},
                "possible_annotation_ambiguity": {"type": "boolean"},
                "summary": {"type": "string"},
            },
        },
        "limitations": {"type": "array", "items": {"type": "string"}},
    },
}

TAXONOMY_BRIEF_FOR_PROMPT = """Observable Failure Taxonomy (report ONLY what is directly observable in the attached images + edit instruction; do NOT guess internal model mechanisms; empty observations does NOT imply absent):
- F01: Negation Inversion — candidate matches forbidden/negated/removed element instead of omitting/changing it.
- F02: Reference-Copy — candidate is near-identical to the reference image without applying the requested edit.
- F03: Modality Imbalance — candidate follows only visual similarity to ref OR only literal text keywords while ignoring the other modality.
- F04: Multi-Constraint Interference — instruction has >=2 constraints and candidate satisfies some while dropping at least one constraint.
- F05: Attribute Misbinding — requested attribute appears on the wrong object/part or two attributes are swapped across objects.
- F06: Caption Primacy Bias — in multi-clause instructions, earlier clause is satisfied while later clause is dropped.
- F07: Pseudo-Relative Reasoning — instruction asks for a relative change (e.g. darker, shorter, more/less) and candidate shows an absolute keyword mismatch or wrong direction relative to reference.
- F08: Geometric Blindness — candidate fails requested 3D geometry, shape, viewpoint, perspective, or spatial orientation change.
- F09: Cardinality Blindness — candidate fails requested object count / quantity change.
- F10: Fine-Grained Blindness — candidate fails fine visual detail, small text/OCR, logo, pattern, or watermark change.
- F12: Cross-Category Lock — instruction asks to change product/scene category or complementary item, but candidate stays locked in reference category.
- F13: Pragmatic Intent Blindness — instruction requires pragmatic/functional/context-fit inference beyond literal pixel edits, and candidate misses the pragmatic intent.
- F19: Annotation Noise & False Negative — multiple plausible candidates exist, target seems ambiguous/noisy, or an unjudged-looking candidate clearly satisfies the instruction.
- F20: Open-Ended Difference — instruction specifies an open-ended difference ('another color', 'different X') and candidate keeps the original state.
- F21: Photo-Presentation Gravity — candidate matches presentation format (mannequin/flat-lay/folded/model) of ref rather than requested item/edit, or fails cross-presentation match.
- F22: Co-Occurring Object Leakage — secondary/co-occurring object or outfit piece in ref hijacks candidate selection.
- F23: Gaze Direction Blindness — candidate fails requested eye-gaze or head-facing direction.
- F24: Limb Pose Blindness — candidate fails requested limb/hand/arm/leg pose or gesture.
- F25: Homophone Hijack — instruction contains apparent homophone/typo/literal-word trap reflected visually in candidate.
- F26: Gender-Identity Drop — candidate alters or drops apparent gender/demographic category inconsistently with instruction/reference."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _file_sha256_cached(path: Path, cache: Dict[str, str]) -> str:
    key = str(path)
    if key not in cache:
        cache[key] = sha256_file(path)
    return cache[key]


def _staged_sha256_cached(src_path: Path, staged_cache: Dict[str, str], scratch_dir: Path) -> str:
    key = str(src_path)
    if key not in staged_cache:
        dst = scratch_dir / f"v_{len(staged_cache)}.jpg"
        meta = stage_blind_image(src_path, dst)
        staged_cache[key] = str(meta["sha256"])
        try:
            dst.unlink(missing_ok=True)
        except Exception:
            pass
    return staged_cache[key]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stage_blind_image(src_path: Path, dst_path: Path, max_side: int = 768) -> Dict[str, Any]:
    """Copy/resize image preserving aspect ratio, strip EXIF/metadata, write blind JPEG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        if max(orig_w, orig_h) > max_side:
            scale = max_side / float(max(orig_w, orig_h))
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            im_rgb = im_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        # Save fresh RGB JPEG with no EXIF/info to avoid any metadata leakage
        im_rgb.save(dst_path, format="JPEG", quality=92, optimize=True)
        staged_w, staged_h = im_rgb.size
    return {
        "staged_path": str(dst_path),
        "sha256": sha256_file(dst_path),
        "orig_size": [orig_w, orig_h],
        "staged_size": [staged_w, staged_h],
        "bytes": dst_path.stat().st_size,
    }


def build_judge_prompt(
    query_id_blind: str,
    pass_id: str,
    instruction_text: str,
    candidate_ids_blind: Sequence[str],
    image_mapping_desc: str,
    is_adjudication: bool = False,
) -> str:
    adj_note = (
        "\nThis is an independent verification pass. Judge strictly from the attached images and rubric without assuming any prior conclusion.\n"
        if is_adjudication
        else ""
    )
    return f"""You are a visual evaluator for Composed Image Retrieval (CIR).
You have attached images in order:
{image_mapping_desc}

Query ID: {query_id_blind}
Pass ID: {pass_id}
Edit Instruction (verbatim): "{instruction_text}"
{adj_note}
Task:
1. Evaluate whether the Edit Instruction is clear, ambiguous, contradictory, or underspecified given the reference image, with short visual/textual evidence.
2. For EACH candidate ({", ".join(candidate_ids_blind)}) in order, compare it against the reference image + edit instruction and assign:
   - relevance: one of "relevant", "irrelevant", "ambiguous", "insufficient_visual_evidence".
   - satisfied_constraints, violated_constraints, uncertain_constraints: concise concrete visual/textual phrases.
   - observations: list ONLY failure codes from the allowed 20-code taxonomy below that are directly relevant/observable for that candidate (use status "present", "absent", "uncertain", or "not_applicable", with short concrete visual evidence). Do NOT speculate about internal model architecture/weights. If an image detail is too blurry/small/occluded to verify, mark "uncertain" or "insufficient_visual_evidence" rather than guessing.
3. In pool_notes, indicate whether multiple candidates look valid or whether the query/pool shows annotation ambiguity.
4. Keep evidence concise and factual. Do NOT include chain-of-thought. Output ONLY JSON matching the required schema.

{TAXONOMY_BRIEF_FOR_PROMPT}
"""


def validate_judge_output(
    payload: Any,
    expected_query_id_blind: str,
    expected_pass_id: str,
    expected_candidate_ids: Sequence[str],
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(payload, dict):
        return False, ["output_not_dict"]
    if payload.get("query_id_blind") != expected_query_id_blind:
        errors.append(f"query_id_blind mismatch: got {payload.get('query_id_blind')!r}, expected {expected_query_id_blind!r}")
    if payload.get("pass_id") != expected_pass_id:
        errors.append(f"pass_id mismatch: got {payload.get('pass_id')!r}, expected {expected_pass_id!r}")
    if payload.get("instruction_status") not in INSTRUCTION_STATUSES:
        errors.append(f"invalid instruction_status: {payload.get('instruction_status')!r}")
    if not isinstance(payload.get("instruction_evidence"), str) or not payload["instruction_evidence"].strip():
        errors.append("empty instruction_evidence")

    cands = payload.get("candidates")
    if not isinstance(cands, list):
        errors.append("candidates not a list")
        return False, errors

    seen_cids: List[str] = []
    obs_fids_allowed = set(JUDGE_OBSERVABLE_FIDS)
    for c in cands:
        if not isinstance(c, dict):
            errors.append("candidate entry not dict")
            continue
        cid = c.get("candidate_id_blind")
        seen_cids.append(cid)
        if c.get("relevance") not in RELEVANCE_ENUM:
            errors.append(f"invalid relevance for {cid}: {c.get('relevance')!r}")
        for k in ("satisfied_constraints", "violated_constraints", "uncertain_constraints"):
            if not isinstance(c.get(k), list):
                errors.append(f"{cid}.{k} not list")
        obs_list = c.get("observations")
        if not isinstance(obs_list, list):
            errors.append(f"{cid}.observations not list")
            continue
        for o in obs_list:
            if not isinstance(o, dict):
                errors.append(f"{cid} observation not dict")
                continue
            if o.get("failure_id") not in obs_fids_allowed:
                errors.append(f"{cid} invalid failure_id: {o.get('failure_id')!r}")
            if o.get("status") not in OBS_STATUS_ENUM:
                errors.append(f"{cid} invalid obs status: {o.get('status')!r}")
            if not isinstance(o.get("evidence"), str) or not o["evidence"].strip():
                errors.append(f"{cid} empty observation evidence")

    if sorted(str(x) for x in seen_cids) != sorted(expected_candidate_ids):
        errors.append(f"candidate_id_blind set mismatch: got {seen_cids}, expected {list(expected_candidate_ids)}")
    if len(seen_cids) != len(set(seen_cids)):
        errors.append("duplicate candidate_id_blind in response")

    pn = payload.get("pool_notes")
    if not isinstance(pn, dict):
        errors.append("pool_notes not dict")
    else:
        for bk in ("possible_multiple_valid_candidates", "possible_annotation_ambiguity"):
            if not isinstance(pn.get(bk), bool):
                errors.append(f"pool_notes.{bk} not bool")
        if not isinstance(pn.get("summary"), str):
            errors.append("pool_notes.summary not str")

    if not isinstance(payload.get("limitations"), list):
        errors.append("limitations not list")

    return len(errors) == 0, errors


def parse_codex_jsonl_events(raw_stdout: str) -> Dict[str, Any]:
    """Extract sanitized metadata (thread_id, actual_model_id if present, usage) from codex --json events."""
    events_count = 0
    event_types: List[str] = []
    observed_models: Set[str] = set()
    thread_id: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    errors_in_stream: List[str] = []

    def _scan_model(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("model", "model_id", "actual_model_id", "served_model") and isinstance(v, str) and v.strip():
                    observed_models.add(v.strip())
                else:
                    _scan_model(v)
        elif isinstance(obj, list):
            for item in obj:
                _scan_model(item)

    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        events_count += 1
        etype = ev.get("type")
        if etype:
            event_types.append(str(etype))
        if etype == "thread.started" and isinstance(ev.get("thread_id"), str):
            thread_id = ev["thread_id"]
        if etype == "turn.completed" and isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        if etype in ("error", "turn.failed"):
            errors_in_stream.append(str(ev.get("message") or ev.get("error") or ev)[:300])
        _scan_model(ev)

    return {
        "events_count": events_count,
        "event_types": event_types,
        "thread_id": thread_id,
        "actual_model_id_observed": sorted(observed_models)[0] if len(observed_models) == 1 else (sorted(observed_models) if observed_models else None),
        "usage": usage,
        "stream_errors": errors_in_stream,
    }


def get_codex_version() -> str:
    try:
        res = subprocess.run(["codex", "--version"], capture_output=True, text=True, timeout=10)
        return (res.stdout or res.stderr or "").strip()
    except Exception as exc:
        return f"unknown ({exc})"


QUOTA_ERROR_PHRASES = (
    "usage limit",
    "quota",
    "try again at",
    "rate limit",
    "too many requests",
    "429",
)


def is_quota_error_message(msg: str) -> bool:
    """Return True if a CLI error/stdout message indicates quota or rate-limit exhaustion."""
    low = (msg or "").lower()
    return any(phrase in low for phrase in QUOTA_ERROR_PHRASES)


def invoke_codex_call(
    *,
    query_id_blind: str,
    pass_id: str,
    instruction_text: str,
    ref_image_path: Path,
    candidate_items: Sequence[Tuple[str, Path]],  # [(candidate_id_blind, real_path), ...]
    schema_file: Path,
    timeout_sec: int = 180,
    max_retries: int = 2,
    is_adjudication: bool = False,
) -> Dict[str, Any]:
    """Execute one isolated, blind, ephemeral codex exec call with EXIF-stripped images."""
    sandbox_dir = Path(tempfile.mkdtemp(prefix=f"codex_blind_{query_id_blind}_{pass_id}_"))
    t0 = time.monotonic()
    try:
        staged_dir = sandbox_dir / "images"
        ref_meta = stage_blind_image(ref_image_path, staged_dir / "ref.jpg")
        img_args: List[str] = ["-i", ref_meta["staged_path"]]
        mapping_lines = [f"- Image 1 ({Path(ref_meta['staged_path']).name}): REFERENCE IMAGE (original image before edit)."]
        cand_metas: List[Dict[str, Any]] = []
        cids_blind: List[str] = []

        for idx, (cid_blind, c_src) in enumerate(candidate_items, start=2):
            c_meta = stage_blind_image(c_src, staged_dir / f"{cid_blind}.jpg")
            img_args.extend(["-i", c_meta["staged_path"]])
            mapping_lines.append(f"- Image {idx} ({cid_blind}.jpg): CANDIDATE {cid_blind}.")
            cand_metas.append({"candidate_id_blind": cid_blind, **c_meta})
            cids_blind.append(cid_blind)

        prompt_text = build_judge_prompt(
            query_id_blind=query_id_blind,
            pass_id=pass_id,
            instruction_text=instruction_text,
            candidate_ids_blind=cids_blind,
            image_mapping_desc="\n".join(mapping_lines),
            is_adjudication=is_adjudication,
        )
        prompt_hash = sha256_bytes(prompt_text.encode("utf-8"))
        schema_hash = sha256_file(schema_file)
        out_msg_file = sandbox_dir / "last_msg.json"

        cmd = [
            "codex",
            "exec",
            "-m",
            CODEX_MODEL_SLUG,
            "-c",
            f'model_reasoning_effort="{CODEX_REASONING_EFFORT}"',
            "-s",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-C",
            str(sandbox_dir),
            "--output-schema",
            str(schema_file),
            "--json",
            "-o",
            str(out_msg_file),
            *img_args,
            "-",
        ]

        last_err: Optional[str] = None
        quota_exhausted = False
        for attempt in range(max_retries + 1):
            if attempt > 0:
                time.sleep(min(20, 3 * (2 ** (attempt - 1))))
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt_text,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
            except subprocess.TimeoutExpired:
                last_err = f"timeout_after_{timeout_sec}s"
                continue
            except Exception as exc:
                last_err = f"subprocess_exception: {exc}"
                continue

            events_meta = parse_codex_jsonl_events(proc.stdout or "")
            if proc.returncode != 0:
                stderr_snip = (proc.stderr or "")[-400:].strip()
                stream_errs = events_meta.get("stream_errors") or []
                stdout_snip = (proc.stdout or "").strip()[-400:] if not stream_errs else ""
                err_parts = [p for p in (f"stream={stream_errs}" if stream_errs else "", stdout_snip, f"stderr={stderr_snip}" if stderr_snip else "") if p]
                last_err = f"exit_{proc.returncode}: {' | '.join(err_parts)}"
                if is_quota_error_message(last_err):
                    quota_exhausted = True
                    break
                continue

            if not out_msg_file.is_file():
                last_err = "missing_output_last_message_file"
                continue

            try:
                parsed = json.loads(out_msg_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                last_err = f"invalid_json_response: {exc}"
                continue

            ok, val_errs = validate_judge_output(parsed, query_id_blind, pass_id, cids_blind)
            if not ok:
                last_err = f"schema_validation_failed: {val_errs}"
                continue

            return {
                "ok": True,
                "attempts": attempt + 1,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "judge_requested": JUDGE_REQUESTED,
                "model_slug_requested": CODEX_MODEL_SLUG,
                "reasoning_effort_requested": CODEX_REASONING_EFFORT,
                "actual_model_id_observed": events_meta["actual_model_id_observed"],
                "label_source": LABEL_SOURCE_CODEX,
                "human_verified": False,
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": prompt_hash,
                "schema_sha256": schema_hash,
                "ref_sha256": ref_meta["sha256"],
                "candidate_sha256s": {m["candidate_id_blind"]: m["sha256"] for m in cand_metas},
                "events_meta": events_meta,
                "output": parsed,
                "timestamp_utc": utc_now_iso(),
            }

        return {
            "ok": False,
            "attempts": max_retries + 1,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "judge_requested": JUDGE_REQUESTED,
            "model_slug_requested": CODEX_MODEL_SLUG,
            "reasoning_effort_requested": CODEX_REASONING_EFFORT,
            "label_source": LABEL_SOURCE_CODEX,
            "human_verified": False,
            "quota_exhausted": quota_exhausted,
            "error": last_err or "unknown_error",
            "timestamp_utc": utc_now_iso(),
        }
    finally:
        shutil.rmtree(sandbox_dir, ignore_errors=True)


def run_visual_probe() -> Dict[str, Any]:
    """Run a quick 1-call 2-image visual verification probe on EDIR images."""
    test_jsonl = EDIR_DIR / "splits/70_10_20_seed42/test.jsonl"
    rows = [json.loads(l) for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    r0 = rows[0]
    ref_p = EDIR_DIR / r0["ref_image_rel"]
    pos_id = r0["positive_ids"][0]
    neg_id = r0["negative_ids"][0]
    corpus_map = {
        str(x["image_id"]): EDIR_DIR / x["image_rel"]
        for x in (json.loads(l) for l in (EDIR_DIR / "splits/70_10_20_seed42/corpus_full.jsonl").read_text().splitlines() if l.strip())
    }
    pos_p = corpus_map[pos_id]
    neg_p = corpus_map[neg_id]

    probe_dir = ARTIFACT_ROOT / "codex_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    schema_file = probe_dir / "judge_output_schema.json"
    schema_file.write_text(json.dumps(JUDGE_OUTPUT_SCHEMA, indent=2), encoding="utf-8")

    res = invoke_codex_call(
        query_id_blind="q_smoke_probe",
        pass_id="A",
        instruction_text=r0["text"],
        ref_image_path=ref_p,
        candidate_items=[("c_1", pos_p), ("c_2", neg_p)],
        schema_file=schema_file,
        timeout_sec=180,
        max_retries=1,
    )
    report = {
        "codex_cli_version": get_codex_version(),
        "probe_query_id": r0["query_id"],
        "probe_instruction": r0["text"],
        "c_1_is_official_pos": True,
        "c_2_is_official_neg": True,
        "command_template_redacted": (
            f'codex exec -m {CODEX_MODEL_SLUG} -c model_reasoning_effort="{CODEX_REASONING_EFFORT}" '
            '-s read-only --ephemeral --skip-git-repo-check -C <empty_sandbox> '
            '--output-schema <schema.json> --json -o <out.json> -i <ref.jpg> -i <c_1.jpg> -i <c_2.jpg> -'
        ),
        "result": res,
    }
    out_path = probe_dir / "visual_probe_result.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Probe ok={res.get('ok')}, elapsed={res.get('elapsed_sec')}s, saved to {out_path}")
    return report


def run_batch_judging(
    pools_jsonl: Path,
    out_calls_jsonl: Path,
    max_workers: int = 2,
    passes: Sequence[str] = ("A", "B"),
    limit_queries: Optional[int] = None,
    filter_qkeys: Optional[Set[str]] = None,
    filter_qkey_batches: Optional[Set[Tuple[str, int]]] = None,
    seed: int = 20261209,
    timeout_sec: int = 180,
    progress_log: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute cached, resumable, content-verified Codex visual judging over query pools."""
    out_calls_jsonl.parent.mkdir(parents=True, exist_ok=True)
    schema_file = out_calls_jsonl.parent / "judge_output_schema.json"
    schema_file.write_text(json.dumps(JUDGE_OUTPUT_SCHEMA, indent=2), encoding="utf-8")
    schema_hash = sha256_file(schema_file)

    pools = [json.loads(l) for l in pools_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if filter_qkeys is not None:
        pools = [q for q in pools if q["canonical_query_key"] in filter_qkeys]
    if filter_qkey_batches is not None:
        allowed_q = {qk for qk, _ in filter_qkey_batches}
        pools = [q for q in pools if q["canonical_query_key"] in allowed_q]
    if limit_queries is not None:
        pools = pools[:limit_queries]

    # Load existing valid cached records indexed by v2 key, cache_key, and legacy v1 key
    cached_by_v2: Dict[str, Dict[str, Any]] = {}
    cached_by_v1: Dict[str, Dict[str, Any]] = {}
    if out_calls_jsonl.is_file():
        for line in out_calls_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok"):
                if rec.get("cache_key_v2"):
                    cached_by_v2[rec["cache_key_v2"]] = rec
                if rec.get("cache_key"):
                    cached_by_v2.setdefault(rec["cache_key"], rec)
                    cached_by_v1[rec["cache_key"]] = rec
                if rec.get("legacy_cache_key_v1"):
                    cached_by_v1[rec["legacy_cache_key_v1"]] = rec

    src_hash_cache: Dict[str, str] = {}
    staged_hash_cache: Dict[str, str] = {}
    cached_reused_n = 0
    tasks: List[Dict[str, Any]] = []

    def _order_subpool(sub_cands: List[Dict[str, Any]], qkey: str, p_id: str, salt: str, ref_ord: Optional[List[str]]) -> List[Dict[str, Any]]:
        if not sub_cands:
            return []
        rng_p = random.Random(f"{seed}|{qkey}|{p_id}{salt}")
        ord_list = list(sub_cands)
        rng_p.shuffle(ord_list)
        if p_id != "A" and ref_ord is not None and len(ord_list) >= 2 and [x["image_id"] for x in ord_list] == ref_ord:
            ord_list = list(reversed(ord_list))
        return ord_list

    with tempfile.TemporaryDirectory(prefix="codex_hash_verify_") as verify_tmp:
        verify_tmp_p = Path(verify_tmp)
        for q in pools:
            q_blind = q["query_id_blind"]
            cands = list(q["candidates"])
            ref_path = Path(q["ref_image_path"])
            inst_text = q["instruction_text"]
            inst_hash = sha256_bytes(inst_text.encode("utf-8"))
            ref_src_hash = _file_sha256_cached(ref_path, src_hash_cache)

            # Use explicit candidate_batches when present (preserves existing batch 0 & 1 exact partitions
            # while placing newly added noref candidates cleanly into overflow batch 1/2).
            cand_by_id = {c["image_id"]: c for c in cands}
            if q.get("candidate_batches"):
                raw_batches: List[List[Dict[str, Any]]] = [
                    [cand_by_id[str(cid)] for cid in b_ids if str(cid) in cand_by_id]
                    for b_ids in q["candidate_batches"]
                    if b_ids
                ]
            else:
                raw_batches = [cands[i : i + 5] for i in range(0, len(cands), 5)]
            if not raw_batches:
                raw_batches = [[]]
            n_batches_total = len(raw_batches)

            ord_a_by_b: List[Tuple[List[Dict[str, Any]], List[str]]] = []
            for b_num, sub_list in enumerate(raw_batches):
                salt = "" if b_num == 0 else f"|b{b_num}"
                oa = _order_subpool(sub_list, q["canonical_query_key"], "A", salt, None)
                ord_a_by_b.append((oa, [x["image_id"] for x in oa]))

            for p_id in passes:
                batches_for_pass: List[Tuple[int, List[Dict[str, Any]]]] = []
                for b_num, sub_list in enumerate(raw_batches):
                    salt = "" if b_num == 0 else f"|b{b_num}"
                    oa, oa_ids = ord_a_by_b[b_num]
                    chunk = oa if p_id == "A" else _order_subpool(sub_list, q["canonical_query_key"], p_id, salt, oa_ids)
                    batches_for_pass.append((b_num, chunk))

                for batch_num, chunk in batches_for_pass:
                    if filter_qkey_batches is not None and (q["canonical_query_key"], batch_num) not in filter_qkey_batches:
                        continue
                    blind_pairs: List[Tuple[str, Path]] = []
                    blind_to_real: Dict[str, str] = {}
                    cids_blind_list: List[str] = []
                    mapping_lines = ["- Image 1 (ref.jpg): REFERENCE IMAGE (original image before edit)."]
                    for k_idx, c_item in enumerate(chunk, start=1):
                        cid_blind = f"c_{k_idx}"
                        blind_pairs.append((cid_blind, Path(c_item["image_path"])))
                        blind_to_real[cid_blind] = str(c_item["image_id"])
                        cids_blind_list.append(cid_blind)
                        mapping_lines.append(f"- Image {k_idx + 1} ({cid_blind}.jpg): CANDIDATE {cid_blind}.")

                    cand_src_hashes = [
                        _file_sha256_cached(Path(c_item["image_path"]), src_hash_cache)
                        for c_item in chunk
                    ]
                    ckey_v2_payload = {
                        "cache_version": 2,
                        "canonical_query_key": q["canonical_query_key"],
                        "pass_id": p_id,
                        "batch_idx": batch_num,
                        "ref_image_id": q["ref_id"],
                        "ref_src_sha256": ref_src_hash,
                        "instruction_sha256": inst_hash,
                        "ordered_candidate_ids": [c["image_id"] for c in chunk],
                        "ordered_candidate_src_sha256s": cand_src_hashes,
                        "prompt_version": PROMPT_VERSION,
                        "schema_sha256": schema_hash,
                        "model_slug": CODEX_MODEL_SLUG,
                        "reasoning_effort": CODEX_REASONING_EFFORT,
                    }
                    cache_key_v2 = sha256_json(ckey_v2_payload)
                    legacy_v1_payload = {
                        "canonical_query_key": q["canonical_query_key"],
                        "pass_id": p_id,
                        "batch_idx": batch_num,
                        "ref_image_id": q["ref_id"],
                        "ordered_candidate_ids": [c["image_id"] for c in chunk],
                        "prompt_version": PROMPT_VERSION,
                        "schema_sha256": schema_hash,
                        "model_slug": CODEX_MODEL_SLUG,
                        "reasoning_effort": CODEX_REASONING_EFFORT,
                    }
                    legacy_v1_key = sha256_json(legacy_v1_payload)

                    if cache_key_v2 in cached_by_v2:
                        cached_reused_n += 1
                        continue

                    if legacy_v1_key in cached_by_v1:
                        rec_v1 = cached_by_v1[legacy_v1_key]
                        expected_prompt = build_judge_prompt(
                            query_id_blind=q_blind,
                            pass_id=p_id,
                            instruction_text=inst_text,
                            candidate_ids_blind=cids_blind_list,
                            image_mapping_desc="\n".join(mapping_lines),
                            is_adjudication=(p_id == "C"),
                        )
                        exp_prompt_hash = sha256_bytes(expected_prompt.encode("utf-8"))
                        exp_ref_staged = _staged_sha256_cached(ref_path, staged_hash_cache, verify_tmp_p)
                        stored_ch = rec_v1.get("candidate_sha256s") or {}
                        cands_match = (len(stored_ch) == len(chunk)) and all(
                            stored_ch.get(cb) == _staged_sha256_cached(Path(c_item["image_path"]), staged_hash_cache, verify_tmp_p)
                            for cb, c_item in zip(cids_blind_list, chunk)
                        )
                        if (
                            rec_v1.get("prompt_sha256") == exp_prompt_hash
                            and rec_v1.get("ref_sha256") == exp_ref_staged
                            and cands_match
                        ):
                            cached_reused_n += 1
                            continue

                    tasks.append(
                        {
                            "cache_key": cache_key_v2,
                            "cache_key_v2": cache_key_v2,
                            "legacy_cache_key_v1": legacy_v1_key,
                            "instruction_sha256": inst_hash,
                            "ref_src_sha256": ref_src_hash,
                            "candidate_src_sha256s": cand_src_hashes,
                            "canonical_query_key": q["canonical_query_key"],
                            "dataset": q["dataset"],
                            "query_id": q["query_id"],
                            "query_id_blind": q_blind,
                            "pass_id": p_id,
                            "batch_idx": batch_num,
                            "n_batches_total": n_batches_total,
                            "instruction_text": inst_text,
                            "ref_image_path": ref_path,
                            "blind_pairs": blind_pairs,
                            "blind_to_real": blind_to_real,
                            "is_adjudication": (p_id == "C"),
                        }
                    )

    write_lock = threading.Lock()
    quota_stop = threading.Event()
    quota_err_holder: List[str] = []
    completed_ok = 0
    completed_err = 0
    skipped_quota = 0
    consec_err = 0
    t_batch_start = time.monotonic()

    def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
        if quota_stop.is_set():
            return {"skipped_due_to_quota": True, "ok": False}
        res = invoke_codex_call(
            query_id_blind=task["query_id_blind"],
            pass_id=task["pass_id"],
            instruction_text=task["instruction_text"],
            ref_image_path=task["ref_image_path"],
            candidate_items=task["blind_pairs"],
            schema_file=schema_file,
            timeout_sec=timeout_sec,
            max_retries=2,
            is_adjudication=task["is_adjudication"],
        )
        record = {
            "cache_key": task["cache_key"],
            "cache_key_v2": task["cache_key_v2"],
            "legacy_cache_key_v1": task["legacy_cache_key_v1"],
            "instruction_sha256": task["instruction_sha256"],
            "ref_src_sha256": task["ref_src_sha256"],
            "candidate_src_sha256s": task["candidate_src_sha256s"],
            "canonical_query_key": task["canonical_query_key"],
            "dataset": task["dataset"],
            "query_id": task["query_id"],
            "query_id_blind": task["query_id_blind"],
            "pass_id": task["pass_id"],
            "batch_idx": task["batch_idx"],
            "n_batches_total": task["n_batches_total"],
            "blind_to_real": task["blind_to_real"],
            **res,
        }
        with write_lock:
            if res.get("quota_exhausted"):
                if not quota_stop.is_set():
                    quota_stop.set()
                    err_msg = str(res.get("error") or "quota_exhausted")
                    quota_err_holder.append(err_msg)
                    if progress_log is not None:
                        with progress_log.open("a", encoding="utf-8") as plf:
                            plf.write(f"[{utc_now_iso()}] QUOTA_STOP: {err_msg}\n")
                return record
            with out_calls_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return record

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_run_one, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if rec.get("skipped_due_to_quota"):
                    skipped_quota += 1
                    continue
                if rec.get("ok"):
                    completed_ok += 1
                    consec_err = 0
                else:
                    completed_err += 1
                    consec_err += 1
                    if consec_err >= 5 and not quota_stop.is_set():
                        quota_stop.set()
                        err_msg = f"circuit_breaker_5_consecutive_errors: {rec.get('error')}"
                        quota_err_holder.append(err_msg)
                        if progress_log is not None:
                            with progress_log.open("a", encoding="utf-8") as plf:
                                plf.write(f"[{utc_now_iso()}] CIRCUIT_BREAKER_STOP: {err_msg}\n")
                done_n = completed_ok + completed_err
                if progress_log is not None and (done_n % 10 == 0 or done_n == len(tasks) or quota_stop.is_set()):
                    elapsed = round(time.monotonic() - t_batch_start, 1)
                    msg = f"[{utc_now_iso()}] progress {done_n}/{len(tasks)} ok={completed_ok} err={completed_err} elapsed={elapsed}s\n"
                    with progress_log.open("a", encoding="utf-8") as plf:
                        plf.write(msg)

    return {
        "n_pools": len(pools),
        "cached_reused": cached_reused_n,
        "new_tasks_executed": len(tasks) - skipped_quota,
        "skipped_due_to_quota": skipped_quota,
        "new_ok": completed_ok,
        "new_err": completed_err,
        "stopped_due_to_quota": quota_stop.is_set(),
        "quota_error": quota_err_holder[0] if quota_err_holder else None,
        "elapsed_sec": round(time.monotonic() - t_batch_start, 2),
    }


def _majority_label(vals: Sequence[str], uncertain_label: str = "uncertain") -> Tuple[str, str]:
    """Reconcile 2 or 3 pass labels without forcing a choice when ambiguous."""
    clean = [v for v in vals if v is not None]
    if len(clean) == 2:
        if clean[0] == clean[1]:
            return clean[0], "stable_agree"
        return uncertain_label, "disagree_2pass"
    if len(clean) >= 3:
        cnt = Counter(clean)
        top_val, top_n = cnt.most_common(1)[0]
        if top_n == len(clean):
            return top_val, "stable_agree"
        if top_n >= 2 and sum(1 for _, n in cnt.items() if n == top_n) == 1:
            return top_val, "adjudicated_2of3"
        return uncertain_label, "unresolved_3pass"
    return (clean[0], "single_pass") if clean else (uncertain_label, "missing")


def _order_subpool_deterministic(
    sub_cands: List[Dict[str, Any]],
    qkey: str,
    p_id: str,
    salt: str,
    ref_ord: Optional[List[str]],
    seed: int = 20261209,
) -> List[Dict[str, Any]]:
    if not sub_cands:
        return []
    rng_p = random.Random(f"{seed}|{qkey}|{p_id}{salt}")
    ord_list = list(sub_cands)
    rng_p.shuffle(ord_list)
    if p_id != "A" and ref_ord is not None and len(ord_list) >= 2 and [x["image_id"] for x in ord_list] == ref_ord:
        ord_list = list(reversed(ord_list))
    return ord_list


def build_expected_pass_specs(
    pool_row: Dict[str, Any],
    *,
    seed: int = 20261209,
    passes: Sequence[str] = ("A", "B", "C"),
    max_batch_size: int = 5,
    prompt_builder: Optional[Any] = None,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Build exact deterministic expected (pass_id, batch_idx) partitions, blind_to_real mappings, and prompts."""
    qkey = str(pool_row["canonical_query_key"])
    q_blind = str(pool_row.get("query_id_blind", ""))
    inst_text = str(pool_row.get("instruction_text", ""))
    cands = list(pool_row.get("candidates", []))
    cand_by_id = {str(c["image_id"]): c for c in cands}

    if pool_row.get("candidate_batches"):
        raw_batches: List[List[Dict[str, Any]]] = [
            [cand_by_id[str(cid)] for cid in b_ids if str(cid) in cand_by_id]
            for b_ids in pool_row["candidate_batches"]
            if b_ids
        ]
    else:
        raw_batches = [cands[i : i + max_batch_size] for i in range(0, len(cands), max_batch_size)]
    if not raw_batches:
        raw_batches = [[]]

    ord_a_by_b: List[Tuple[List[Dict[str, Any]], List[str]]] = []
    for b_num, sub_list in enumerate(raw_batches):
        salt = "" if b_num == 0 else f"|b{b_num}"
        oa = _order_subpool_deterministic(sub_list, qkey, "A", salt, None, seed=seed)
        ord_a_by_b.append((oa, [str(x["image_id"]) for x in oa]))

    p_builder = prompt_builder or build_judge_prompt
    inst_sha = sha256_bytes(inst_text.encode("utf-8"))
    specs: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for p_id in passes:
        for b_num, sub_list in enumerate(raw_batches):
            salt = "" if b_num == 0 else f"|b{b_num}"
            oa, oa_ids = ord_a_by_b[b_num]
            chunk = oa if p_id == "A" else _order_subpool_deterministic(sub_list, qkey, p_id, salt, oa_ids, seed=seed)
            blind_to_real: Dict[str, str] = {}
            cids_blind_list: List[str] = []
            mapping_lines = ["- Image 1 (ref.jpg): REFERENCE IMAGE (original image before edit)."]
            for k_idx, c_item in enumerate(chunk, start=1):
                cid_blind = f"c_{k_idx}"
                blind_to_real[cid_blind] = str(c_item["image_id"])
                cids_blind_list.append(cid_blind)
                mapping_lines.append(f"- Image {k_idx + 1} ({cid_blind}.jpg): CANDIDATE {cid_blind}.")
            exp_prompt = p_builder(
                query_id_blind=q_blind,
                pass_id=str(p_id),
                instruction_text=inst_text,
                candidate_ids_blind=cids_blind_list,
                image_mapping_desc="\n".join(mapping_lines),
                is_adjudication=(p_id == "C"),
            )
            specs[(str(p_id), int(b_num))] = {
                "canonical_query_key": qkey,
                "query_id_blind": q_blind,
                "pass_id": str(p_id),
                "batch_idx": int(b_num),
                "ordered_candidates": chunk,
                "ordered_candidate_ids": [str(c["image_id"]) for c in chunk],
                "candidate_ids_blind": cids_blind_list,
                "blind_to_real": blind_to_real,
                "expected_prompt": exp_prompt,
                "expected_prompt_sha256": sha256_bytes(exp_prompt.encode("utf-8")),
                "expected_instruction_sha256": inst_sha,
            }
    return specs


def verify_call_record_against_pool_detailed(
    rec: Dict[str, Any],
    pool_row: Dict[str, Any],
    src_hash_cache: Dict[str, str],
    staged_hash_cache: Dict[str, str],
    verify_tmp_p: Path,
    *,
    require_fingerprints: bool = False,
    enforce_expected_batch_order: Optional[bool] = None,
    seed: int = 20261209,
    expected_prompt_version: str = PROMPT_VERSION,
    expected_schema_sha256: Optional[str] = None,
    prompt_builder: Optional[Any] = None,
    output_validator: Optional[Any] = None,
    max_batch_size: int = 5,
) -> Tuple[bool, str, str]:
    """Strictly verify a raw Codex call record against expected batch, order, schema, prompt, and per-file hashes.

    Returns (is_valid, reason, verification_tier).
    """
    if not rec.get("ok"):
        return False, "record_not_ok", "invalid"
    if rec.get("canonical_query_key") != pool_row.get("canonical_query_key"):
        return False, "canonical_query_key_mismatch", "invalid"
    pass_id = rec.get("pass_id")
    if pass_id not in ("A", "B", "C"):
        return False, f"invalid_pass_id:{pass_id}", "invalid"

    # Config & prompt version guard
    if rec.get("model_slug_requested") is not None and rec.get("model_slug_requested") != CODEX_MODEL_SLUG:
        return False, f"model_slug_mismatch:{rec.get('model_slug_requested')}", "invalid"
    if rec.get("reasoning_effort_requested") is not None and rec.get("reasoning_effort_requested") != CODEX_REASONING_EFFORT:
        return False, f"reasoning_effort_mismatch:{rec.get('reasoning_effort_requested')}", "invalid"
    if rec.get("prompt_version") is not None and rec.get("prompt_version") != expected_prompt_version:
        return False, f"prompt_version_mismatch:{rec.get('prompt_version')}", "invalid"
    if expected_schema_sha256 is not None and rec.get("schema_sha256") is not None:
        if rec.get("schema_sha256") != expected_schema_sha256:
            return False, "schema_sha256_mismatch", "invalid"

    b2r = rec.get("blind_to_real") or {}
    out = rec.get("output") or {}
    cand_by_id = {str(c["image_id"]): c for c in pool_row.get("candidates", [])}
    if not isinstance(b2r, dict) or not b2r or not isinstance(out, dict) or not isinstance(out.get("candidates"), list):
        return False, "missing_b2r_or_output_candidates", "invalid"

    # Reject duplicate real IDs or unknown candidate IDs in blind_to_real
    real_vals = [str(v) for v in b2r.values()]
    if len(real_vals) != len(set(real_vals)):
        return False, "duplicate_real_id_in_b2r", "invalid"
    if any(rid not in cand_by_id for rid in real_vals):
        return False, "unknown_candidate_id_in_b2r", "invalid"

    # Deterministic expected batch partition & candidate ordering check
    check_order = require_fingerprints if enforce_expected_batch_order is None else enforce_expected_batch_order
    batch_idx = int(rec.get("batch_idx", 0))
    specs = build_expected_pass_specs(
        pool_row,
        seed=seed,
        passes=("A", "B", "C"),
        max_batch_size=max_batch_size,
        prompt_builder=prompt_builder,
    )
    exp_spec = specs.get((str(pass_id), batch_idx))
    if check_order:
        if exp_spec is None:
            return False, f"unexpected_batch_idx:{pass_id}:{batch_idx}", "invalid"
        if {str(k): str(v) for k, v in b2r.items()} != exp_spec["blind_to_real"]:
            return False, f"batch_partition_or_order_mismatch:{pass_id}:{batch_idx}", "invalid"

    # Sort c_1..c_k deterministically
    ordered_pairs = sorted(
        ((str(cb), str(rid)) for cb, rid in b2r.items()),
        key=lambda kv: (int(kv[0].split("_")[1]) if "_" in kv[0] and kv[0].split("_")[1].isdigit() else 0, kv[0]),
    )
    cids_blind_list = [cb for cb, _ in ordered_pairs]
    ordered_rids = [rid for _, rid in ordered_pairs]

    # Exact two-way bijection & full schema validation on output["candidates"]
    out_cands = out.get("candidates", [])
    out_cids = [c.get("candidate_id_blind") for c in out_cands if isinstance(c, dict)]
    if len(out_cands) != len(cids_blind_list) or len(out_cids) != len(set(out_cids)) or set(out_cids) != set(cids_blind_list):
        return False, "output_candidates_bijection_mismatch", "invalid"

    validator = output_validator or validate_judge_output
    ok_schema, schema_errs = validator(
        out,
        expected_query_id_blind=str(pool_row.get("query_id_blind", "")),
        expected_pass_id=str(pass_id),
        expected_candidate_ids=cids_blind_list,
    )
    if not ok_schema:
        return False, f"output_schema_invalid:{';'.join(schema_errs[:3])}", "invalid"

    inst_text = str(pool_row.get("instruction_text", ""))
    exp_inst_hash = sha256_bytes(inst_text.encode("utf-8"))
    ref_path = Path(str(pool_row.get("ref_image_path", "")))
    ref_exists = ref_path.is_file()
    cand_paths = [Path(str(cand_by_id[rid].get("image_path", ""))) for rid in ordered_rids]
    missing_files = []
    if not ref_exists:
        missing_files.append(f"ref:{ref_path}")
    for rid, cp in zip(ordered_rids, cand_paths):
        if not cp.is_file():
            missing_files.append(f"{rid}:{cp}")

    # Build expected prompt hash independently for actual c_1..c_k mapping
    mapping_lines = ["- Image 1 (ref.jpg): REFERENCE IMAGE (original image before edit)."]
    for idx, cb in enumerate(cids_blind_list, start=2):
        mapping_lines.append(f"- Image {idx} ({cb}.jpg): CANDIDATE {cb}.")
    p_builder = prompt_builder or build_judge_prompt
    exp_prompt = p_builder(
        query_id_blind=str(pool_row.get("query_id_blind", "")),
        pass_id=str(pass_id),
        instruction_text=inst_text,
        candidate_ids_blind=cids_blind_list,
        image_mapping_desc="\n".join(mapping_lines),
        is_adjudication=(pass_id == "C"),
    )
    exp_prompt_hash = sha256_bytes(exp_prompt.encode("utf-8"))

    # ALWAYS verify prompt_sha256 and instruction_sha256 whenever present (even on v2 records!)
    if rec.get("instruction_sha256") is not None and rec.get("instruction_sha256") != exp_inst_hash:
        return False, "instruction_sha256_mismatch", "invalid"
    if rec.get("prompt_sha256") is not None and rec.get("prompt_sha256") != exp_prompt_hash:
        return False, "prompt_sha256_mismatch", "invalid"

    # Independently check every existing image file hash (NEVER skip ref hash because a candidate file is missing!)
    if rec.get("ref_src_sha256") is not None and ref_exists:
        if rec["ref_src_sha256"] != _file_sha256_cached(ref_path, src_hash_cache):
            return False, "ref_src_sha256_mismatch", "invalid"
    if rec.get("candidate_src_sha256s") is not None:
        stored_csrc = list(rec["candidate_src_sha256s"])
        if len(stored_csrc) != len(ordered_rids):
            return False, "candidate_src_sha256s_len_mismatch", "invalid"
        for idx_c, (rid, cp) in enumerate(zip(ordered_rids, cand_paths)):
            if cp.is_file() and stored_csrc[idx_c] != _file_sha256_cached(cp, src_hash_cache):
                return False, f"candidate_src_sha256_mismatch:{rid}", "invalid"

    if rec.get("ref_sha256") is not None and ref_exists:
        if rec["ref_sha256"] != _staged_sha256_cached(ref_path, staged_hash_cache, verify_tmp_p):
            return False, "ref_staged_sha256_mismatch", "invalid"
    if rec.get("candidate_sha256s") is not None:
        stored_ch = rec["candidate_sha256s"]
        if not isinstance(stored_ch, dict) or len(stored_ch) != len(ordered_pairs):
            return False, "candidate_staged_sha256s_len_mismatch", "invalid"
        for (cb, rid), cp in zip(ordered_pairs, cand_paths):
            if cp.is_file() and stored_ch.get(cb) != _staged_sha256_cached(cp, staged_hash_cache, verify_tmp_p):
                return False, f"candidate_staged_sha256_mismatch:{rid}", "invalid"

    # Missing image files on disk make full fingerprint verification impossible -> block full PASS!
    if require_fingerprints and missing_files:
        return False, f"missing_source_image_files:{','.join(missing_files[:3])}", "unverifiable_missing_files"

    has_v2_hashes = all(rec.get(k) is not None for k in ("instruction_sha256", "ref_src_sha256", "candidate_src_sha256s"))
    has_v1_hashes = all(rec.get(k) is not None for k in ("prompt_sha256", "ref_sha256", "candidate_sha256s"))

    if has_v2_hashes:
        tier = "v2_source_verified"
    elif has_v1_hashes:
        tier = "legacy_v1_verified"
    else:
        tier = "unverified_missing_fingerprints"
        if require_fingerprints or (not missing_files):
            return False, "missing_complete_fingerprints", tier

    return True, "ok", tier


def verify_call_record_against_pool(
    rec: Dict[str, Any],
    pool_row: Dict[str, Any],
    src_hash_cache: Dict[str, str],
    staged_hash_cache: Dict[str, str],
    verify_tmp_p: Path,
    *,
    require_fingerprints: bool = False,
    enforce_expected_batch_order: Optional[bool] = None,
) -> bool:
    """Boolean wrapper around verify_call_record_against_pool_detailed."""
    ok, _, _ = verify_call_record_against_pool_detailed(
        rec,
        pool_row,
        src_hash_cache,
        staged_hash_cache,
        verify_tmp_p,
        require_fingerprints=require_fingerprints,
        enforce_expected_batch_order=enforce_expected_batch_order,
    )
    return ok


def find_ab_disagreed_batches(
    pools: Dict[str, Dict[str, Any]],
    calls_by_q: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    *,
    include_already_adjudicated: bool = False,
) -> List[Tuple[str, int]]:
    """Return every (canonical_query_key, batch_idx) where Pass A and Pass B disagree on instruction/relevance/any failure."""
    disagreed_pairs: List[Tuple[str, int]] = []
    for qkey in sorted(pools.keys()):
        batches_a = calls_by_q.get(qkey, {}).get("A", {})
        batches_b = calls_by_q.get(qkey, {}).get("B", {})
        batches_c = calls_by_q.get(qkey, {}).get("C", {})
        for b_idx in sorted(set(batches_a.keys()) & set(batches_b.keys())):
            if not include_already_adjudicated and b_idx in batches_c:
                continue
            rec_a = batches_a[b_idx]
            rec_b = batches_b[b_idx]
            out_a = rec_a["output"]
            out_b = rec_b["output"]
            needs_c = (out_a["instruction_status"] != out_b["instruction_status"])
            if not needs_c:
                ca_by_real = {
                    rec_a["blind_to_real"][c["candidate_id_blind"]]: c for c in out_a["candidates"]
                }
                cb_by_real = {
                    rec_b["blind_to_real"][c["candidate_id_blind"]]: c for c in out_b["candidates"]
                }
                for cid in set(ca_by_real.keys()) & set(cb_by_real.keys()):
                    ca = ca_by_real[cid]
                    cb = cb_by_real[cid]
                    if ca["relevance"] != cb["relevance"]:
                        needs_c = True
                        break
                    obs_a = {ob["failure_id"]: ob["status"] for ob in ca["observations"]}
                    obs_b = {ob["failure_id"]: ob["status"] for ob in cb["observations"]}
                    for fid in set(obs_a.keys()) | set(obs_b.keys()):
                        sa = obs_a.get(fid)
                        sb = obs_b.get(fid)
                        if sa != sb and ("present" in (sa, sb) or "absent" in (sa, sb)):
                            needs_c = True
                            break
                    if needs_c:
                        break
            if needs_c:
                disagreed_pairs.append((qkey, b_idx))
    return disagreed_pairs


def reconcile_codex_judgments(
    pools_jsonl: Path,
    calls_jsonl: Path,
    out_reconciled_jsonl: Path,
    run_pass_c_fn: Optional[Any] = None,
    require_fingerprints: bool = False,
) -> Dict[str, Any]:
    """Unblind and reconcile ONLY revision-compatible Pass A, B, and Pass C calls per pool."""
    pools = {
        r["canonical_query_key"]: r
        for r in (json.loads(l) for l in pools_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    calls_by_q: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    raw_calls: List[Dict[str, Any]] = []
    rejected_stale_or_mismatch = 0
    tier_counts: Counter = Counter()

    def _load_compatible_calls(tmp_dir: Path) -> None:
        nonlocal rejected_stale_or_mismatch
        calls_by_q.clear()
        raw_calls.clear()
        tier_counts.clear()
        rejected_stale_or_mismatch = 0
        if not calls_jsonl.is_file():
            return
        src_hc: Dict[str, str] = {}
        stg_hc: Dict[str, str] = {}
        for line in calls_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            raw_calls.append(rec)
            if not rec.get("ok"):
                continue
            qkey = rec.get("canonical_query_key")
            p_row = pools.get(qkey)
            if p_row is None:
                rejected_stale_or_mismatch += 1
                continue
            ok_v, _, tier = verify_call_record_against_pool_detailed(
                rec, p_row, src_hc, stg_hc, tmp_dir, require_fingerprints=require_fingerprints
            )
            if not ok_v:
                rejected_stale_or_mismatch += 1
                continue
            tier_counts[tier] += 1
            calls_by_q[qkey][rec["pass_id"]][int(rec.get("batch_idx", 0))] = rec

    with tempfile.TemporaryDirectory(prefix="codex_reconcile_verify_") as rec_tmp:
        rec_tmp_p = Path(rec_tmp)
        _load_compatible_calls(rec_tmp_p)

        disagreed_pairs = find_ab_disagreed_batches(pools, calls_by_q, include_already_adjudicated=False)
        if disagreed_pairs and run_pass_c_fn is not None:
            run_pass_c_fn(disagreed_pairs)
            _load_compatible_calls(rec_tmp_p)

        missing_required_pass_c = find_ab_disagreed_batches(pools, calls_by_q, include_already_adjudicated=False)

    def _collect_pass_map(qkey: str, pid: str) -> Optional[Dict[str, Any]]:
        batches = calls_by_q.get(qkey, {}).get(pid, {})
        if not batches:
            return None
        cand_map: Dict[str, Dict[str, Any]] = {}
        inst_statuses: List[str] = []
        inst_evidences: List[str] = []
        pool_multi: List[bool] = []
        pool_ambig: List[bool] = []
        for b_idx in sorted(batches):
            rec = batches[b_idx]
            b2r = rec["blind_to_real"]
            out = rec["output"]
            inst_statuses.append(out["instruction_status"])
            inst_evidences.append(out["instruction_evidence"])
            pool_multi.append(bool(out["pool_notes"]["possible_multiple_valid_candidates"]))
            pool_ambig.append(bool(out["pool_notes"]["possible_annotation_ambiguity"]))
            for c_out in out["candidates"]:
                real_id = b2r[c_out["candidate_id_blind"]]
                obs_by_fid: Dict[str, Dict[str, str]] = {}
                for ob in c_out["observations"]:
                    obs_by_fid[ob["failure_id"]] = {"status": ob["status"], "evidence": ob["evidence"]}
                cand_map[real_id] = {
                    "relevance": c_out["relevance"],
                    "satisfied_constraints": c_out["satisfied_constraints"],
                    "violated_constraints": c_out["violated_constraints"],
                    "uncertain_constraints": c_out["uncertain_constraints"],
                    "observations": obs_by_fid,
                }
        return {
            "instruction_status": inst_statuses[0] if len(set(inst_statuses)) == 1 else "ambiguous",
            "instruction_evidence": inst_evidences[0],
            "possible_multiple_valid_candidates": any(pool_multi),
            "possible_annotation_ambiguity": any(pool_ambig),
            "candidates": cand_map,
        }

    # Reconcile all queries
    reconciled_rows: List[Dict[str, Any]] = []
    n_agree_rel = 0
    n_total_rel_pairs = 0
    n_order_sensitive_queries = 0
    n_pass_c_used = 0
    actual_models_observed: Set[str] = set()
    rel_confusion: Counter = Counter()

    for rec in raw_calls:
        if rec.get("actual_model_id_observed"):
            actual_models_observed.add(str(rec["actual_model_id_observed"]))

    for qkey, qinfo in sorted(pools.items()):
        pa = _collect_pass_map(qkey, "A")
        pb = _collect_pass_map(qkey, "B")
        pc = _collect_pass_map(qkey, "C")
        if pc is not None:
            n_pass_c_used += 1

        pass_maps = [p for p in (pa, pb, pc) if p is not None]
        if not pass_maps:
            reconciled_rows.append({
                "canonical_query_key": qkey,
                "dataset": qinfo["dataset"],
                "query_id": qinfo["query_id"],
                "label_source": LABEL_SOURCE_CODEX,
                "human_verified": False,
                "judge_status": "missing_judge_output",
                "candidates": {},
                "query_failure_status": {},
            })
            continue

        inst_stat, inst_reconcile = _majority_label([p["instruction_status"] for p in pass_maps], "ambiguous")
        q_order_sensitive = False
        cand_out: Dict[str, Any] = {}
        # Aggregate per-failure across candidates in pool (query-level present if >=1 candidate has present, etc.)
        cand_ids = [c["image_id"] for c in qinfo["candidates"]]
        for cid in cand_ids:
            cand_pass_maps = [p for p in pass_maps if cid in p["candidates"]]
            rels = [p["candidates"][cid]["relevance"] for p in cand_pass_maps]
            if pa and pb and cid in pa["candidates"] and cid in pb["candidates"]:
                ra, rb = pa["candidates"][cid]["relevance"], pb["candidates"][cid]["relevance"]
                n_total_rel_pairs += 1
                rel_confusion[f"{ra}||{rb}"] += 1
                if ra == rb:
                    n_agree_rel += 1
                else:
                    q_order_sensitive = True

            final_rel, rel_status = _majority_label(rels, "ambiguous")
            fid_out: Dict[str, Any] = {}
            for fid in JUDGE_OBSERVABLE_FIDS:
                f_statuses = []
                f_evidences = []
                for p in cand_pass_maps:
                    if fid in p["candidates"][cid]["observations"]:
                        st = p["candidates"][cid]["observations"][fid]["status"]
                        ev = p["candidates"][cid]["observations"][fid]["evidence"]
                        f_statuses.append(st)
                        f_evidences.append(ev)
                if not f_statuses:
                    continue
                n_passes_q = len(cand_pass_maps)
                n_pres = sum(1 for s in f_statuses if s == "present")
                n_abs = sum(1 for s in f_statuses if s == "absent")
                n_na = sum(1 for s in f_statuses if s == "not_applicable")
                if n_passes_q >= 2:
                    if n_pres == n_passes_q:
                        f_final, f_rec = "present", "stable_agree"
                    elif n_pres >= 2:
                        q_order_sensitive = True
                        f_final, f_rec = "present", "adjudicated_2of3"
                    elif n_pres == 1:
                        q_order_sensitive = True
                        f_final = "uncertain"
                        f_rec = "single_pass_of_3_unconfirmed" if n_passes_q >= 3 else "single_pass_reported"
                    elif n_abs == n_passes_q:
                        f_final, f_rec = "absent", "stable_agree"
                    elif n_abs >= 2 and n_pres == 0:
                        f_final, f_rec = "absent", "adjudicated_2of3"
                    elif n_na == n_passes_q:
                        f_final, f_rec = "not_applicable", "stable_agree"
                    elif n_na >= 2 and n_pres == 0:
                        f_final, f_rec = "not_applicable", "adjudicated_2of3"
                    else:
                        if len(f_statuses) < n_passes_q:
                            q_order_sensitive = True
                        f_final, f_rec = "uncertain", "unresolved_or_single_pass"
                else:
                    f_final, f_rec = f_statuses[0], "single_pass"
                f_inc = "present" if (f_final == "present" or (f_final == "uncertain" and (n_pres >= 1 or "uncertain" in f_statuses))) else f_final
                fid_out[fid] = {
                    "status": f_final,
                    "inclusive_status": f_inc,
                    "reconciliation": f_rec,
                    "pass_statuses": f_statuses,
                    "evidence": f_evidences[0] if f_evidences else "",
                }

            cand_out[cid] = {
                "relevance": final_rel,
                "relevance_reconciliation": rel_status,
                "pass_relevances": rels,
                "observations": fid_out,
            }

        if q_order_sensitive:
            n_order_sensitive_queries += 1

        # Roll up query-level failure observations for each of the 20 observable F_ids
        q_f_status: Dict[str, Any] = {}
        for fid in JUDGE_OBSERVABLE_FIDS:
            cand_sts = [cand_out[cid]["observations"][fid]["status"] for cid in cand_ids if fid in cand_out[cid]["observations"]]
            if not cand_sts:
                # Judge looked at the query; did not flag this failure explicitly
                # Distinguish: if instruction/pool assessed cleanly, record "not_flagged_by_judge" (kept separate from confirmed absent!)
                q_f_status[fid] = {
                    "strict_status": "not_flagged",
                    "inclusive_status": "not_flagged",
                    "cand_statuses": [],
                }
            else:
                if "present" in cand_sts:
                    st_strict = "present"
                    st_inc = "present"
                elif "uncertain" in cand_sts:
                    st_strict = "uncertain"
                    st_inc = "present"
                elif all(s == "not_applicable" for s in cand_sts):
                    st_strict = "not_applicable"
                    st_inc = "not_applicable"
                else:
                    st_strict = "absent"
                    st_inc = "absent"
                q_f_status[fid] = {
                    "strict_status": st_strict,
                    "inclusive_status": st_inc,
                    "cand_statuses": cand_sts,
                }

        reconciled_rows.append({
            "canonical_query_key": qkey,
            "dataset": qinfo["dataset"],
            "query_id": qinfo["query_id"],
            "label_source": LABEL_SOURCE_CODEX,
            "human_verified": False,
            "judge_status": "assessed",
            "n_passes": len(pass_maps),
            "order_sensitive": q_order_sensitive,
            "instruction_status": inst_stat,
            "instruction_reconciliation": inst_reconcile,
            "possible_multiple_valid_candidates": any(p["possible_multiple_valid_candidates"] for p in pass_maps),
            "possible_annotation_ambiguity": any(p["possible_annotation_ambiguity"] for p in pass_maps),
            "candidates": cand_out,
            "query_failure_status": q_f_status,
        })

    out_reconciled_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_reconciled_jsonl.open("w", encoding="utf-8") as fh:
        for row in reconciled_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Compute Cohen's kappa on Pass A vs Pass B relevance + per-failure agreement across all 20 observable F_ids
    def _cohens_kappa_from_pairs(pairs: List[Tuple[str, str]]) -> Optional[float]:
        n_p = len(pairs)
        if n_p == 0:
            return None
        po = sum(1 for a, b in pairs if a == b) / n_p
        ma: Counter = Counter(a for a, _ in pairs)
        mb: Counter = Counter(b for _, b in pairs)
        pe = sum((ma[k] / n_p) * (mb[k] / n_p) for k in set(ma) | set(mb))
        if (1.0 - pe) <= 1e-12:
            return None  # undefined when marginals are degenerate
        return round((po - pe) / (1.0 - pe), 4)

    kappa = None
    if n_total_rel_pairs > 0:
        po = n_agree_rel / n_total_rel_pairs
        marginal_a: Counter = Counter()
        marginal_b: Counter = Counter()
        for pair_key, cnt in rel_confusion.items():
            ra, rb = pair_key.split("||", 1)
            marginal_a[ra] += cnt
            marginal_b[rb] += cnt
        pe = sum((marginal_a[k] / n_total_rel_pairs) * (marginal_b[k] / n_total_rel_pairs) for k in set(marginal_a) | set(marginal_b))
        kappa = round((po - pe) / (1.0 - pe), 4) if (1.0 - pe) > 1e-12 else None

    per_failure_ab: Dict[str, Any] = {}
    for fid in JUDGE_OBSERVABLE_FIDS:
        f_pairs: List[Tuple[str, str]] = []
        n_pos_union = 0
        n_pos_both = 0
        n_unc_either = 0
        n_trig_c = 0
        for qkey, qinfo in sorted(pools.items()):
            pa = _collect_pass_map(qkey, "A")
            pb = _collect_pass_map(qkey, "B")
            if not pa or not pb:
                continue
            for c_item in qinfo["candidates"]:
                cid = str(c_item["image_id"])
                if cid not in pa["candidates"] or cid not in pb["candidates"]:
                    continue
                sa = pa["candidates"][cid]["observations"].get(fid, {}).get("status", "not_flagged")
                sb = pb["candidates"][cid]["observations"].get(fid, {}).get("status", "not_flagged")
                f_pairs.append((sa, sb))
                if sa == "present" or sb == "present":
                    n_pos_union += 1
                    if sa == "present" and sb == "present":
                        n_pos_both += 1
                if sa == "uncertain" or sb == "uncertain":
                    n_unc_either += 1
                if sa != sb and ("present" in (sa, sb) or "absent" in (sa, sb)):
                    n_trig_c += 1
        n_fp = len(f_pairs)
        per_failure_ab[fid] = {
            "n_pairs": n_fp,
            "exact_agreement_rate": round(sum(1 for a, b in f_pairs if a == b) / n_fp, 4) if n_fp else None,
            "positive_agreement_rate": round(n_pos_both / n_pos_union, 4) if n_pos_union else None,
            "n_positive_both": n_pos_both,
            "n_positive_union": n_pos_union,
            "uncertain_either_rate": round(n_unc_either / n_fp, 4) if n_fp else None,
            "pass_c_trigger_rate": round(n_trig_c / n_fp, 4) if n_fp else None,
            "cohens_kappa": _cohens_kappa_from_pairs(f_pairs),
        }

    summary = {
        "n_queries_total": len(pools),
        "n_queries_assessed": sum(1 for r in reconciled_rows if r["judge_status"] == "assessed"),
        "n_pass_c_adjudicated": n_pass_c_used,
        "n_order_sensitive_queries": n_order_sensitive_queries,
        "pass_ab_relevance_pairs": n_total_rel_pairs,
        "pass_ab_relevance_agree": n_agree_rel,
        "pass_ab_relevance_agreement_rate": round(n_agree_rel / n_total_rel_pairs, 4) if n_total_rel_pairs else None,
        "pass_ab_relevance_cohens_kappa": kappa,
        "actual_models_observed": sorted(actual_models_observed) if actual_models_observed else None,
        "raw_calls_total": len(raw_calls),
        "raw_calls_ok": sum(1 for r in raw_calls if r.get("ok")),
        "raw_calls_err": sum(1 for r in raw_calls if not r.get("ok")),
        "rejected_stale_or_mismatch_calls": rejected_stale_or_mismatch,
        "missing_required_pass_c_count": len(missing_required_pass_c),
        "missing_required_pass_c_pairs": [f"{q}:{b}" for q, b in missing_required_pass_c[:20]],
        "verification_tiers": dict(tier_counts),
        "per_failure_ab_agreement": per_failure_ab,
    }
    return summary


def run_smoke_6_queries() -> Dict[str, Any]:
    """Run 6-query (2 EDIR, 2 PP, 2 FIQ) Pass A+B smoke test + cache hit verification."""
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    all_pools = [json.loads(l) for l in pools_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    smoke_keys: Set[str] = set()
    for ds in ("edir", "pinpoint", "fashioniq"):
        ds_picks = [q["canonical_query_key"] for q in all_pools if q["dataset"] == ds][:2]
        smoke_keys.update(ds_picks)

    smoke_dir = ARTIFACT_ROOT / "codex_judge"
    smoke_calls = smoke_dir / "codex_smoke_calls.jsonl"
    smoke_rec = smoke_dir / "codex_smoke_reconciled.jsonl"
    prog_log = smoke_dir / "codex_smoke_progress.log"

    res1 = run_batch_judging(
        pools_jsonl=pools_p,
        out_calls_jsonl=smoke_calls,
        max_workers=2,
        passes=("A", "B"),
        filter_qkeys=smoke_keys,
        progress_log=prog_log,
    )
    # 2nd invocation must be 100% cache hit
    res2 = run_batch_judging(
        pools_jsonl=pools_p,
        out_calls_jsonl=smoke_calls,
        max_workers=2,
        passes=("A", "B"),
        filter_qkeys=smoke_keys,
    )
    assert res2["new_tasks_executed"] == 0, f"Cache hit test failed: {res2}"

    # Reconcile smoke subset using filtered temp pools
    smoke_pools_tmp = smoke_dir / "smoke_pools.jsonl"
    smoke_pools_tmp.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in all_pools if q["canonical_query_key"] in smoke_keys) + "\n",
        encoding="utf-8",
    )
    rec_sum = reconcile_codex_judgments(smoke_pools_tmp, smoke_calls, smoke_rec)
    out = {"pass1": res1, "cache_recheck": res2, "reconcile_summary": rec_sum}
    (smoke_dir / "smoke_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_ab_all_queries(max_workers: int = 2) -> Dict[str, Any]:
    """Run Pass A+B across all 300 blind pools, reusing valid smoke calls if matching cache key."""
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    judge_dir = ARTIFACT_ROOT / "codex_judge"
    calls_p = judge_dir / "codex_calls.jsonl"
    prog_log = judge_dir / "codex_progress.log"

    # Seed codex_calls.jsonl with any valid smoke calls so we don't re-call those 6 queries
    smoke_calls = judge_dir / "codex_smoke_calls.jsonl"
    if not calls_p.is_file() and smoke_calls.is_file():
        valid_lines = [l for l in smoke_calls.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("ok")]
        if valid_lines:
            calls_p.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

    return run_batch_judging(
        pools_jsonl=pools_p,
        out_calls_jsonl=calls_p,
        max_workers=max_workers,
        passes=("A", "B"),
        progress_log=prog_log,
    )


def run_c_and_finalize_reconciliation(max_workers: int = 2) -> Dict[str, Any]:
    """Run Pass C for Pass A vs B disagreements and write codex_reconciled.jsonl + codex_provenance.json."""
    from workbench.failure_impact_ranking import DOCS_ROOT

    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    judge_dir = ARTIFACT_ROOT / "codex_judge"
    calls_p = judge_dir / "codex_calls.jsonl"
    rec_p = judge_dir / "codex_reconciled.jsonl"
    prog_log = judge_dir / "codex_progress.log"

    def _run_c(qkey_batches: List[Any]) -> None:
        if qkey_batches and isinstance(qkey_batches[0], tuple):
            res = run_batch_judging(
                pools_jsonl=pools_p,
                out_calls_jsonl=calls_p,
                max_workers=max_workers,
                passes=("C",),
                filter_qkey_batches=set(qkey_batches),
                progress_log=prog_log,
            )
        else:
            res = run_batch_judging(
                pools_jsonl=pools_p,
                out_calls_jsonl=calls_p,
                max_workers=max_workers,
                passes=("C",),
                filter_qkeys=set(qkey_batches),
                progress_log=prog_log,
            )
        if res.get("stopped_due_to_quota"):
            raise RuntimeError(f"Pass C stopped due to quota: {res.get('quota_error')}")

    rec_summary = reconcile_codex_judgments(pools_p, calls_p, rec_p, run_pass_c_fn=_run_c, require_fingerprints=True)
    schema_p = judge_dir / "judge_output_schema.json"

    prov = {
        "schema_version": "1.0.0",
        "generated_utc": utc_now_iso(),
        "codex_cli_version": get_codex_version(),
        "judge_requested": JUDGE_REQUESTED,
        "model_slug_requested": CODEX_MODEL_SLUG,
        "reasoning_effort_requested": CODEX_REASONING_EFFORT,
        "actual_model_id_observed": rec_summary.get("actual_models_observed"),
        "model_verification_note": (
            "actual_model_id observed directly from CLI JSONL events."
            if rec_summary.get("actual_models_observed")
            else "requested_config_verified_only_served_model_not_reported_by_cli"
        ),
        "label_source": LABEL_SOURCE_CODEX,
        "human_verified": False,
        "prompt_version": PROMPT_VERSION,
        "schema_sha256": sha256_file(schema_p) if schema_p.is_file() else None,
        "command_template_redacted": (
            f'codex exec -m {CODEX_MODEL_SLUG} -c model_reasoning_effort="{CODEX_REASONING_EFFORT}" '
            '-s read-only --ephemeral --skip-git-repo-check -C <empty_sandbox> '
            '--output-schema <schema.json> --json -o <out.json> -i <ref.jpg> [-i <c_k.jpg> ...] -'
        ),
        "max_workers": max_workers,
        "summary": rec_summary,
    }
    for out_dir in (judge_dir, DOCS_ROOT):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "codex_provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    return prov


def replay_and_compare_reconciled(
    pools_jsonl: Path,
    calls_jsonl: Path,
    reconciled_jsonl: Path,
    *,
    require_fingerprints: bool = True,
) -> Dict[str, Any]:
    """Independently replay raw valid calls and compare every reconciled record against reconciled_jsonl."""
    mismatches: List[str] = []
    with tempfile.TemporaryDirectory(prefix="codex_replay_") as tmpd:
        tmp_rec = Path(tmpd) / "replayed.jsonl"
        summary = reconcile_codex_judgments(
            pools_jsonl, calls_jsonl, tmp_rec, run_pass_c_fn=None, require_fingerprints=require_fingerprints
        )
        replayed = {
            r["canonical_query_key"]: r
            for r in (json.loads(l) for l in tmp_rec.read_text(encoding="utf-8").splitlines() if l.strip())
        }
    if not reconciled_jsonl.is_file():
        return {"ok": False, "mismatches": [f"Missing {reconciled_jsonl}"], "summary": summary}
    stored_lines = [l for l in reconciled_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    stored: Dict[str, Any] = {}
    for line in stored_lines:
        row = json.loads(line)
        ck = row.get("canonical_query_key")
        if ck in stored:
            mismatches.append(f"Duplicate stored reconciled key: {ck}")
        stored[ck] = row

    if set(stored.keys()) != set(replayed.keys()):
        mismatches.append(
            f"Reconciled key set mismatch vs replay: missing={len(set(replayed) - set(stored))} extra={len(set(stored) - set(replayed))}"
        )
    for ck in sorted(set(stored.keys()) & set(replayed.keys())):
        if stored[ck] != replayed[ck]:
            mismatches.append(f"Reconciled content mismatch vs raw replay for {ck}")
            if len(mismatches) >= 20:
                break
    return {
        "ok": len(mismatches) == 0 and summary.get("missing_required_pass_c_count", 0) == 0,
        "mismatches": mismatches,
        "summary": summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="Run 1-call 2-image visual sanity probe")
    ap.add_argument("--smoke", action="store_true", help="Run 6-query (12-call) Pass A+B smoke test + cache verify")
    ap.add_argument("--run-ab", action="store_true", help="Run Pass A+B across all 300 queries")
    ap.add_argument("--run-c-and-reconcile", action="store_true", help="Run Pass C adjudication + reconcile + provenance")
    ap.add_argument("--replay", action="store_true", help="Independently replay raw calls and compare vs codex_reconciled.jsonl")
    ap.add_argument("--max-workers", type=int, default=2)
    args = ap.parse_args()
    if args.probe:
        run_visual_probe()
    elif args.smoke:
        print(json.dumps(run_smoke_6_queries(), indent=2))
    elif args.run_ab:
        print(json.dumps(run_ab_all_queries(max_workers=args.max_workers), indent=2))
    elif args.run_c_and_reconcile:
        print(json.dumps(run_c_and_finalize_reconciliation(max_workers=args.max_workers), indent=2))
    elif args.replay:
        pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
        judge_dir = ARTIFACT_ROOT / "codex_judge"
        res = replay_and_compare_reconciled(
            pools_p, judge_dir / "codex_calls.jsonl", judge_dir / "codex_reconciled.jsonl", require_fingerprints=True
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

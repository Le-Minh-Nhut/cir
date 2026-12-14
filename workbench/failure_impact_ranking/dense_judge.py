"""Codex 6.1-sol-high Dense AI Visual Judge (19-code per-candidate, 4-state, blind Pass A/B/C).

Separate namespace (`codex_judge_dense_v2/`) from legacy sparse (`codex_judge/`).
Never mutates or overwrites original sparse call logs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from workbench.failure_impact_ranking import (
    ARTIFACT_ROOT,
    CODEX_MODEL_SLUG,
    CODEX_REASONING_EFFORT,
    DOCS_ROOT,
    JUDGE_OBSERVABLE_FIDS,
    JUDGE_REQUESTED,
    LABEL_SOURCE_CODEX,
)
from workbench.failure_impact_ranking.codex_judge import (
    INSTRUCTION_STATUSES,
    OBS_STATUS_ENUM,
    RELEVANCE_ENUM,
    _file_sha256_cached,
    _staged_sha256_cached,
    get_codex_version,
    is_quota_error_message,
    parse_codex_jsonl_events,
    sha256_bytes,
    sha256_file,
    sha256_json,
    stage_blind_image,
    utc_now_iso,
)

DENSE_DIR = ARTIFACT_ROOT / "codex_judge_dense_v2"
DENSE_PROMPT_VERSION = "codex_judge_dense_v2.0"
DENSE_ANNOTATION_MODE = "dense_v2"
DENSE_DEFAULT_MAX_BATCH_SIZE = 5
DENSE_DEFAULT_SEED = 20261213

# Exact 19 model-retrieval observable failure codes (F19 is computed strictly post-unblinding vs qrels)
DENSE_19_FIDS: Tuple[str, ...] = (
    "F01",
    "F02",
    "F03",
    "F04",
    "F05",
    "F06",
    "F07",
    "F08",
    "F09",
    "F10",
    "F12",
    "F13",
    "F20",
    "F21",
    "F22",
    "F23",
    "F24",
    "F25",
    "F26",
)
assert len(DENSE_19_FIDS) == 19 and set(DENSE_19_FIDS) == (set(JUDGE_OBSERVABLE_FIDS) - {"F19"})

DENSE_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "query_id_blind",
        "pass_id",
        "instruction_status",
        "instruction_evidence",
        "instruction_applicability_basis",
        "candidates",
        "pool_notes",
        "limitations",
    ],
    "properties": {
        "query_id_blind": {"type": "string"},
        "pass_id": {"type": "string", "enum": ["A", "B", "C"]},
        "instruction_status": {"type": "string", "enum": list(INSTRUCTION_STATUSES)},
        "instruction_evidence": {"type": "string"},
        "instruction_applicability_basis": {"type": "string"},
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
                    "statuses",
                    "evidences",
                ],
                "properties": {
                    "candidate_id_blind": {"type": "string"},
                    "relevance": {"type": "string", "enum": list(RELEVANCE_ENUM)},
                    "satisfied_constraints": {"type": "array", "items": {"type": "string"}},
                    "violated_constraints": {"type": "array", "items": {"type": "string"}},
                    "uncertain_constraints": {"type": "array", "items": {"type": "string"}},
                    "statuses": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(DENSE_19_FIDS),
                        "properties": {
                            fid: {"type": "string", "enum": list(OBS_STATUS_ENUM)}
                            for fid in DENSE_19_FIDS
                        },
                    },
                    "evidences": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["failure_id", "evidence"],
                            "properties": {
                                "failure_id": {"type": "string", "enum": list(DENSE_19_FIDS)},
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

DENSE_RUBRIC_FOR_PROMPT = """Dense 19-Code Surface-Observable Rubric (score EVERY ONE of the 19 codes for EVERY candidate):

4-State Status Definitions (strict):
- "present": Direct visual/textual evidence that this failure condition manifests on this candidate.
- "absent": The failure's precondition APPLIES to this query/reference/candidate AND visible evidence suffices to rule it out on this candidate.
- "uncertain": The precondition may apply, OR image resolution/occlusion/instruction ambiguity prevents deciding "present" vs "absent".
- "not_applicable": The failure's precondition DOES NOT HOLD for this query/reference (e.g., no negation in instruction -> F01="not_applicable"; single-constraint edit -> F04/F06="not_applicable"; no count change -> F09="not_applicable"; no gaze request -> F23="not_applicable"; no limb-pose request -> F24="not_applicable").

Important Separation Rules:
- Evaluate `relevance` independently of the 19 failure codes. A `relevant` candidate CAN still exhibit an observable phenomenon (e.g., F02/F04/F21) if directly visible; an `irrelevant` candidate still receives `absent` or `not_applicable` for codes that do not apply or did not occur.
- Judge ONLY surface-observable visual/textual evidence from the attached images and instruction. NEVER guess model logits, internal representations, or counterfactual interventions. Where a code is a surface proxy (e.g., F05, F06, F07, F12, F13, F21, F25), stick strictly to what is visibly supported and note any visual uncertainty.

19 Failure Codes & Applicability Preconditions:
- F01 (Negation Inversion): Precondition = instruction contains negation/removal/exclusion ("no", "without", "not", "remove", "instead of", "less X"). Present if candidate keeps/matches the forbidden/negated element; absent if properly omitted/avoided.
- F02 (Reference-Copy): Precondition = instruction requests a visible change from reference. Present if candidate is near-identical to reference (same item/scene without applying the edit); absent if candidate visibly differs as edited or shows a distinct non-copy image.
- F03 (Modality Imbalance): Precondition = instruction requires combining visual identity/context from reference with textual edit. Present if candidate follows ONLY visual similarity to ref (ignoring text) OR ONLY literal text keywords (ignoring ref visual context); absent if candidate balances both modalities or mismatch is not one-modality collapse.
- F04 (Multi-Constraint Interference): Precondition = instruction specifies >=2 distinct constraints/clauses. Present if candidate satisfies at least one constraint while violating/dropping at least one other constraint; absent if all constraints are satisfied or none are partially traded off.
- F05 (Attribute Misbinding): Precondition = instruction assigns attributes to specific objects/parts or multiple objects/parts exist where swapping is possible. Present if a requested attribute appears on the WRONG object/part or two attributes are swapped across objects; absent if binding is correct or attribute simply absent.
- F06 (Caption Primacy Bias — surface proxy): Precondition = multi-clause instruction with an ordered earlier clause and later clause. Present if earlier clause is satisfied while later clause is dropped; absent if later clause is satisfied (or earlier is dropped while later is satisfied).
- F07 (Pseudo-Relative Reasoning — surface proxy): Precondition = instruction requests a relative/comparative change (e.g., darker/lighter, longer/shorter, bigger/smaller, more/less). Present if candidate moves in the wrong direction or matches an absolute keyword without valid relative change vs reference; absent if relative direction matches reference properly.
- F08 (Geometric Blindness): Precondition = instruction requests 3D geometry, shape, viewpoint, camera angle, perspective, or spatial layout/orientation change. Present if candidate fails requested geometry/viewpoint/spatial change; absent if satisfied.
- F09 (Cardinality Blindness): Precondition = instruction specifies object count/quantity change or explicit number (e.g., two, three, single, fewer, add another). Present if candidate has wrong object count; absent if count matches.
- F10 (Fine-Grained Blindness): Precondition = instruction targets fine visual detail, small text/OCR, logo, print/pattern, texture, trim, or watermark. Present if candidate misses the fine detail/text/logo/pattern; absent if fine detail matches.
- F12 (Cross-Category Lock): Precondition = instruction requests changing product/object/scene category or retrieving a complementary different-category item. Present if candidate stays locked in the reference category instead of switching; absent if candidate switches category appropriately.
- F13 (Pragmatic Intent Blindness — surface proxy): Precondition = instruction requires pragmatic, functional, or situational inference beyond literal pixel substitution. Present if candidate misses the pragmatic/functional intent; absent if pragmatic intent is satisfied.
- F20 (Open-Ended Difference): Precondition = instruction asks for an open-ended difference ("another color", "different style", "something else") without naming the exact replacement. Present if candidate keeps the original unchanged state; absent if candidate provides a valid different state.
- F21 (Photo-Presentation Gravity — surface proxy): Precondition = reference/candidate exhibit distinct presentation styles (e.g., mannequin, flat-lay, folded, on-model, studio cutout, lifestyle) relevant to matching. Present if candidate appears anchored to reference presentation format while failing the requested edit, or fails cross-presentation retrieval; absent if presentation gravity is not observed.
- F22 (Co-Occurring Object Leakage): Precondition = reference image contains secondary/co-occurring objects, background items, or outfit pieces besides the primary target. Present if a secondary/co-occurring object from reference hijacks candidate match over the requested edit; absent if secondary objects do not hijack selection.
- F23 (Gaze Direction Blindness): Precondition = instruction specifies eye-gaze or head-facing direction of a person/animal. Present if candidate fails requested gaze/facing direction; absent if gaze direction matches.
- F24 (Limb Pose Blindness): Precondition = instruction specifies limb/hand/arm/leg pose, posture, or gesture. Present if candidate fails requested limb pose/gesture; absent if limb pose matches.
- F25 (Homophone Hijack — surface proxy): Precondition = instruction contains an apparent homophone, typo, or literal-word ambiguity trap. Present if candidate visibly reflects the unintended homophone/literal-word meaning; absent if intended meaning is followed.
- F26 (Gender-Identity Drop): Precondition = reference/instruction involves gendered apparel/person/demographic presentation. Present if candidate alters or drops apparent gender/demographic category inconsistently with instruction/reference; absent if consistent."""


def batch_policy_name(max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE) -> str:
    return f"balanced_max{max_batch_size}_v2"


def build_dense_batches(
    cands: Sequence[Dict[str, Any]],
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
) -> List[List[Dict[str, Any]]]:
    """Deterministically split candidates into balanced batches (eliminating single-candidate trailing batches)."""
    items = list(cands)
    n = len(items)
    if n == 0:
        return [[]]
    k = (n + max_batch_size - 1) // max_batch_size
    base, rem = divmod(n, k)
    batches: List[List[Dict[str, Any]]] = []
    pos = 0
    for i in range(k):
        sz = base + (1 if i < rem else 0)
        batches.append(items[pos : pos + sz])
        pos += sz
    return batches


def build_dense_prompt(
    query_id_blind: str,
    pass_id: str,
    instruction_text: str,
    candidate_ids_blind: Sequence[str],
    image_mapping_desc: str,
    is_adjudication: bool = False,
) -> str:
    adj_note = (
        "\nThis is an independent adjudication pass (Pass C). Judge strictly from the attached images and rubric without assuming any prior conclusion.\n"
        if is_adjudication
        else ""
    )
    return f"""You are a blind visual evaluator performing DENSE 19-code diagnostic annotation for Composed Image Retrieval (CIR).
Attached images in order:
{image_mapping_desc}

Query ID: {query_id_blind}
Pass ID: {pass_id}
Edit Instruction (verbatim): "{instruction_text}"
{adj_note}
Task:
1. Classify `instruction_status` ("clear", "ambiguous", "contradictory", "underspecified") with short factual `instruction_evidence`.
2. In `instruction_applicability_basis`, concisely state which query-level preconditions apply (e.g., negation, multi-constraint, relative attribute, geometry, count, fine detail, cross-category, pragmatic, open-ended difference, gaze, limb pose, homophone, gender).
3. For EACH candidate ({", ".join(candidate_ids_blind)}) in order:
   - Assign `relevance` ("relevant", "irrelevant", "ambiguous", "insufficient_visual_evidence").
   - List concise `satisfied_constraints`, `violated_constraints`, `uncertain_constraints`.
   - Assign `statuses`: an object containing ALL 19 codes ({", ".join(DENSE_19_FIDS)}), each strictly one of "present", "absent", "uncertain", "not_applicable".
   - Provide `evidences`: concise visual/textual evidence for EVERY code marked "present" or "uncertain" (no duplicate failure_ids; non-empty text).
4. Fill `pool_notes` and `limitations` factually. Do NOT include chain-of-thought. Output ONLY JSON matching the schema.

{DENSE_RUBRIC_FOR_PROMPT}
"""


def validate_dense_output(
    payload: Any,
    expected_query_id_blind: str,
    expected_pass_id: str,
    expected_candidate_ids: Sequence[str],
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not isinstance(payload, dict):
        return False, ["output_not_dict"]
    if payload.get("query_id_blind") != expected_query_id_blind:
        errors.append(
            f"query_id_blind mismatch: got {payload.get('query_id_blind')!r}, expected {expected_query_id_blind!r}"
        )
    if payload.get("pass_id") != expected_pass_id:
        errors.append(f"pass_id mismatch: got {payload.get('pass_id')!r}, expected {expected_pass_id!r}")
    if payload.get("instruction_status") not in INSTRUCTION_STATUSES:
        errors.append(f"invalid instruction_status: {payload.get('instruction_status')!r}")
    if not isinstance(payload.get("instruction_evidence"), str) or not payload["instruction_evidence"].strip():
        errors.append("empty instruction_evidence")
    if (
        not isinstance(payload.get("instruction_applicability_basis"), str)
        or not payload["instruction_applicability_basis"].strip()
    ):
        errors.append("empty instruction_applicability_basis")

    cands = payload.get("candidates")
    if not isinstance(cands, list):
        errors.append("candidates not a list")
        return False, errors

    seen_cids: List[str] = []
    allowed_19 = set(DENSE_19_FIDS)
    allowed_st = set(OBS_STATUS_ENUM)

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

        statuses = c.get("statuses")
        if not isinstance(statuses, dict):
            errors.append(f"{cid}.statuses not dict")
            continue
        if set(statuses.keys()) != allowed_19:
            missing_k = sorted(allowed_19 - set(statuses.keys()))
            extra_k = sorted(set(statuses.keys()) - allowed_19)
            errors.append(f"{cid}.statuses key mismatch missing={missing_k[:5]} extra={extra_k[:5]}")
        else:
            for fid in DENSE_19_FIDS:
                if statuses[fid] not in allowed_st:
                    errors.append(f"{cid}.statuses[{fid}] invalid: {statuses[fid]!r}")

        ev_list = c.get("evidences")
        if not isinstance(ev_list, list):
            errors.append(f"{cid}.evidences not list")
            continue
        ev_map: Dict[str, str] = {}
        for ev in ev_list:
            if not isinstance(ev, dict):
                errors.append(f"{cid}.evidences item not dict")
                continue
            efid = ev.get("failure_id")
            etext = ev.get("evidence")
            if efid not in allowed_19:
                errors.append(f"{cid}.evidences invalid failure_id: {efid!r}")
                continue
            if efid in ev_map:
                errors.append(f"{cid}.evidences duplicate failure_id: {efid}")
            if not isinstance(etext, str) or not etext.strip():
                errors.append(f"{cid}.evidences empty text for {efid}")
                continue
            ev_map[efid] = etext.strip()

        if isinstance(statuses, dict):
            for fid in DENSE_19_FIDS:
                if statuses.get(fid) in ("present", "uncertain") and fid not in ev_map:
                    errors.append(f"{cid} missing required evidence for {fid}={statuses.get(fid)}")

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


def build_dense_expected_pass_specs(
    pool_row: Dict[str, Any],
    *,
    seed: int = DENSE_DEFAULT_SEED,
    passes: Sequence[str] = ("A", "B", "C"),
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Build exact deterministic dense (pass_id, batch_idx) specs.

    Pass A: deterministic shuffle.
    Pass B: exact reverse of Pass A (guaranteed reversed order for all batches of size >= 2).
    Pass C: deterministic independent shuffle distinct from A and B whenever size >= 3.
    """
    qkey = str(pool_row["canonical_query_key"])
    q_blind = str(pool_row.get("query_id_blind", ""))
    inst_text = str(pool_row.get("instruction_text", ""))
    cands = list(pool_row.get("candidates", []))
    raw_batches = build_dense_batches(cands, max_batch_size=max_batch_size)
    inst_sha = sha256_bytes(inst_text.encode("utf-8"))
    pol = batch_policy_name(max_batch_size)

    ord_a_by_b: List[List[Dict[str, Any]]] = []
    for b_num, sub in enumerate(raw_batches):
        rng_a = random.Random(f"dense_v2|{seed}|{pol}|{qkey}|A|b{b_num}")
        oa = list(sub)
        rng_a.shuffle(oa)
        ord_a_by_b.append(oa)

    specs: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for p_id in passes:
        for b_num, sub in enumerate(raw_batches):
            oa = ord_a_by_b[b_num]
            oa_ids = [str(x["image_id"]) for x in oa]
            ob = list(reversed(oa))
            ob_ids = [str(x["image_id"]) for x in ob]
            if p_id == "A":
                chunk = oa
            elif p_id == "B":
                chunk = ob
            else:
                rng_c = random.Random(f"dense_v2|{seed}|{pol}|{qkey}|C|b{b_num}")
                oc = list(sub)
                rng_c.shuffle(oc)
                oc_ids = [str(x["image_id"]) for x in oc]
                if len(oc) >= 3 and (oc_ids == oa_ids or oc_ids == ob_ids):
                    oc = oc[1:] + oc[:1]
                    oc_ids = [str(x["image_id"]) for x in oc]
                    if oc_ids == oa_ids or oc_ids == ob_ids:
                        oc = oc[1:] + oc[:1]
                chunk = oc

            blind_to_real: Dict[str, str] = {}
            cids_blind_list: List[str] = []
            mapping_lines = ["- Image 1 (ref.jpg): REFERENCE IMAGE (original image before edit)."]
            for k_idx, c_item in enumerate(chunk, start=1):
                cid_blind = f"c_{k_idx}"
                blind_to_real[cid_blind] = str(c_item["image_id"])
                cids_blind_list.append(cid_blind)
                mapping_lines.append(f"- Image {k_idx + 1} ({cid_blind}.jpg): CANDIDATE {cid_blind}.")

            exp_prompt = build_dense_prompt(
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
                "n_batches_total": len(raw_batches),
                "batch_policy": pol,
                "max_batch_size": max_batch_size,
                "ordered_candidates": chunk,
                "ordered_candidate_ids": [str(c["image_id"]) for c in chunk],
                "candidate_ids_blind": cids_blind_list,
                "blind_to_real": blind_to_real,
                "expected_prompt": exp_prompt,
                "expected_prompt_sha256": sha256_bytes(exp_prompt.encode("utf-8")),
                "expected_instruction_sha256": inst_sha,
            }
    return specs


def invoke_dense_codex_call(
    *,
    query_id_blind: str,
    pass_id: str,
    instruction_text: str,
    ref_image_path: Path,
    candidate_items: Sequence[Tuple[str, Path]],
    schema_file: Path,
    timeout_sec: int = 240,
    max_retries: int = 2,
    is_adjudication: bool = False,
) -> Dict[str, Any]:
    """Execute one isolated blind ephemeral codex exec call for Dense 19-code judging."""
    sandbox_dir = Path(tempfile.mkdtemp(prefix=f"codex_dense_{query_id_blind}_{pass_id}_"))
    t0 = time.monotonic()
    try:
        staged_dir = sandbox_dir / "images"
        ref_meta = stage_blind_image(ref_image_path, staged_dir / "ref.jpg")
        img_args: List[str] = ["-i", ref_meta["staged_path"]]
        mapping_lines = ["- Image 1 (ref.jpg): REFERENCE IMAGE (original image before edit)."]
        cand_metas: List[Dict[str, Any]] = []
        cids_blind: List[str] = []

        for idx, (cid_blind, c_src) in enumerate(candidate_items, start=2):
            c_meta = stage_blind_image(c_src, staged_dir / f"{cid_blind}.jpg")
            img_args.extend(["-i", c_meta["staged_path"]])
            mapping_lines.append(f"- Image {idx} ({cid_blind}.jpg): CANDIDATE {cid_blind}.")
            cand_metas.append({"candidate_id_blind": cid_blind, **c_meta})
            cids_blind.append(cid_blind)

        prompt_text = build_dense_prompt(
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
                time.sleep(min(25, 4 * (2 ** (attempt - 1))))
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
                err_parts = [
                    p
                    for p in (
                        f"stream={stream_errs}" if stream_errs else "",
                        stdout_snip,
                        f"stderr={stderr_snip}" if stderr_snip else "",
                    )
                    if p
                ]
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

            ok, val_errs = validate_dense_output(parsed, query_id_blind, pass_id, cids_blind)
            if not ok:
                last_err = f"dense_schema_validation_failed: {val_errs[:4]}"
                continue

            return {
                "ok": True,
                "annotation_mode": DENSE_ANNOTATION_MODE,
                "attempts": attempt + 1,
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "judge_requested": JUDGE_REQUESTED,
                "model_slug_requested": CODEX_MODEL_SLUG,
                "reasoning_effort_requested": CODEX_REASONING_EFFORT,
                "actual_model_id_observed": events_meta["actual_model_id_observed"],
                "label_source": LABEL_SOURCE_CODEX,
                "human_verified": False,
                "prompt_version": DENSE_PROMPT_VERSION,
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
            "annotation_mode": DENSE_ANNOTATION_MODE,
            "attempts": max_retries + 1,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "judge_requested": JUDGE_REQUESTED,
            "model_slug_requested": CODEX_MODEL_SLUG,
            "reasoning_effort_requested": CODEX_REASONING_EFFORT,
            "label_source": LABEL_SOURCE_CODEX,
            "human_verified": False,
            "prompt_version": DENSE_PROMPT_VERSION,
            "quota_exhausted": quota_exhausted,
            "error": last_err or "unknown_error",
            "timestamp_utc": utc_now_iso(),
        }
    finally:
        shutil.rmtree(sandbox_dir, ignore_errors=True)


def verify_dense_call_record_against_pool(
    rec: Dict[str, Any],
    pool_row: Dict[str, Any],
    src_hash_cache: Dict[str, str],
    staged_hash_cache: Dict[str, str],
    verify_tmp_p: Path,
    *,
    expected_schema_sha256: str,
    seed: int = DENSE_DEFAULT_SEED,
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
    require_fingerprints: bool = True,
) -> Tuple[bool, str, str]:
    """Strictly verify a dense raw call record against exact batch, order, schema, prompt, and per-file hashes."""
    if not rec.get("ok"):
        return False, "record_not_ok", "invalid"
    if rec.get("annotation_mode") != DENSE_ANNOTATION_MODE:
        return False, f"annotation_mode_mismatch:{rec.get('annotation_mode')}", "invalid"
    if rec.get("canonical_query_key") != pool_row.get("canonical_query_key"):
        return False, "canonical_query_key_mismatch", "invalid"
    pass_id = rec.get("pass_id")
    if pass_id not in ("A", "B", "C"):
        return False, f"invalid_pass_id:{pass_id}", "invalid"
    if rec.get("model_slug_requested") != CODEX_MODEL_SLUG:
        return False, f"model_slug_mismatch:{rec.get('model_slug_requested')}", "invalid"
    if rec.get("reasoning_effort_requested") != CODEX_REASONING_EFFORT:
        return False, f"reasoning_effort_mismatch:{rec.get('reasoning_effort_requested')}", "invalid"
    if rec.get("prompt_version") != DENSE_PROMPT_VERSION:
        return False, f"prompt_version_mismatch:{rec.get('prompt_version')}", "invalid"
    if rec.get("schema_sha256") != expected_schema_sha256:
        return False, "schema_sha256_mismatch", "invalid"
    if rec.get("batch_policy") != batch_policy_name(max_batch_size):
        return False, f"batch_policy_mismatch:{rec.get('batch_policy')}", "invalid"

    b2r = rec.get("blind_to_real") or {}
    out = rec.get("output") or {}
    if not isinstance(b2r, dict) or not b2r or not isinstance(out, dict) or not isinstance(out.get("candidates"), list):
        return False, "missing_b2r_or_output_candidates", "invalid"

    batch_idx = int(rec.get("batch_idx", -1))
    specs = build_dense_expected_pass_specs(
        pool_row, seed=seed, passes=("A", "B", "C"), max_batch_size=max_batch_size
    )
    exp_spec = specs.get((str(pass_id), batch_idx))
    if exp_spec is None:
        return False, f"unexpected_batch_idx:{pass_id}:{batch_idx}", "invalid"
    if {str(k): str(v) for k, v in b2r.items()} != exp_spec["blind_to_real"]:
        return False, f"batch_partition_or_order_mismatch:{pass_id}:{batch_idx}", "invalid"

    cids_blind_list = exp_spec["candidate_ids_blind"]
    ordered_rids = exp_spec["ordered_candidate_ids"]
    ok_schema, schema_errs = validate_dense_output(
        out,
        expected_query_id_blind=str(pool_row.get("query_id_blind", "")),
        expected_pass_id=str(pass_id),
        expected_candidate_ids=cids_blind_list,
    )
    if not ok_schema:
        return False, f"dense_output_schema_invalid:{';'.join(schema_errs[:3])}", "invalid"

    if rec.get("instruction_sha256") != exp_spec["expected_instruction_sha256"]:
        return False, "instruction_sha256_mismatch", "invalid"
    if rec.get("prompt_sha256") != exp_spec["expected_prompt_sha256"]:
        return False, "prompt_sha256_mismatch", "invalid"

    cand_by_id = {str(c["image_id"]): c for c in pool_row.get("candidates", [])}
    ref_path = Path(str(pool_row.get("ref_image_path", "")))
    cand_paths = [Path(str(cand_by_id[rid].get("image_path", ""))) for rid in ordered_rids]

    missing_files = []
    if not ref_path.is_file():
        missing_files.append(f"ref:{ref_path}")
    for rid, cp in zip(ordered_rids, cand_paths):
        if not cp.is_file():
            missing_files.append(f"{rid}:{cp}")

    # Independently check every existing image file hash
    if rec.get("ref_src_sha256") is None or rec.get("candidate_src_sha256s") is None:
        return False, "missing_v3_src_hashes", "invalid"
    if ref_path.is_file() and rec["ref_src_sha256"] != _file_sha256_cached(ref_path, src_hash_cache):
        return False, "ref_src_sha256_mismatch", "invalid"
    stored_csrc = list(rec["candidate_src_sha256s"])
    if len(stored_csrc) != len(ordered_rids):
        return False, "candidate_src_sha256s_len_mismatch", "invalid"
    for idx_c, (rid, cp) in enumerate(zip(ordered_rids, cand_paths)):
        if cp.is_file() and stored_csrc[idx_c] != _file_sha256_cached(cp, src_hash_cache):
            return False, f"candidate_src_sha256_mismatch:{rid}", "invalid"

    if rec.get("ref_sha256") is not None and ref_path.is_file():
        if rec["ref_sha256"] != _staged_sha256_cached(ref_path, staged_hash_cache, verify_tmp_p):
            return False, "ref_staged_sha256_mismatch", "invalid"
    if rec.get("candidate_sha256s") is not None:
        stored_ch = rec["candidate_sha256s"]
        if not isinstance(stored_ch, dict) or len(stored_ch) != len(cids_blind_list):
            return False, "candidate_staged_sha256s_len_mismatch", "invalid"
        for cb, rid, cp in zip(cids_blind_list, ordered_rids, cand_paths):
            if cp.is_file() and stored_ch.get(cb) != _staged_sha256_cached(cp, staged_hash_cache, verify_tmp_p):
                return False, f"candidate_staged_sha256_mismatch:{rid}", "invalid"

    if require_fingerprints and missing_files:
        return False, f"missing_source_image_files:{','.join(missing_files[:3])}", "unverifiable_missing_files"

    return True, "ok", "dense_v3_source_verified"


def _load_rep_pools(pools_jsonl: Path) -> List[Dict[str, Any]]:
    rows = [json.loads(l) for l in pools_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("sample_design") == "representative_prob"]


def compute_dense_plan_stats(
    pools_jsonl: Path = ARTIFACT_ROOT / "blind_query_pools.jsonl",
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
) -> Dict[str, Any]:
    """Compute exact locked representative pool counts before launching any AI calls."""
    rep = _load_rep_pools(pools_jsonl)
    ds_counts = Counter(q["dataset"] for q in rep)
    total_unique_cands = sum(len(q["candidates"]) for q in rep)
    batch_sizes = Counter()
    n_batches = 0
    single_cand_batches = 0
    for q in rep:
        for b in build_dense_batches(q["candidates"], max_batch_size=max_batch_size):
            batch_sizes[len(b)] += 1
            n_batches += 1
            if len(b) <= 1:
                single_cand_batches += 1
    return {
        "n_representative_queries": len(rep),
        "by_dataset": dict(sorted(ds_counts.items())),
        "total_unique_query_candidate_pairs": total_unique_cands,
        "batch_policy": batch_policy_name(max_batch_size),
        "max_batch_size": max_batch_size,
        "batches_per_pass": n_batches,
        "expected_ab_calls": 2 * n_batches,
        "batch_size_distribution": dict(sorted(batch_sizes.items())),
        "single_candidate_batches": single_cand_batches,
        "codes_per_candidate": len(DENSE_19_FIDS),
        "total_dense_code_cells": total_unique_cands * len(DENSE_19_FIDS),
    }


def run_dense_batch_judging(
    pools_jsonl: Path,
    out_calls_jsonl: Path,
    *,
    max_workers: int = 3,
    passes: Sequence[str] = ("A", "B"),
    filter_qkeys: Optional[Set[str]] = None,
    filter_qkey_batches: Optional[Set[Tuple[str, int]]] = None,
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
    seed: int = DENSE_DEFAULT_SEED,
    timeout_sec: int = 240,
    progress_log: Optional[Path] = None,
    representative_only: bool = True,
) -> Dict[str, Any]:
    """Execute cached, resumable, content-verified Dense 19-code Codex visual judging."""
    out_calls_jsonl.parent.mkdir(parents=True, exist_ok=True)
    schema_file = out_calls_jsonl.parent / "dense_output_schema.json"
    schema_file.write_text(json.dumps(DENSE_OUTPUT_SCHEMA, indent=2), encoding="utf-8")
    schema_hash = sha256_file(schema_file)
    pol = batch_policy_name(max_batch_size)

    pools = _load_rep_pools(pools_jsonl) if representative_only else [
        json.loads(l) for l in pools_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    if filter_qkeys is not None:
        pools = [q for q in pools if q["canonical_query_key"] in filter_qkeys]
    if filter_qkey_batches is not None:
        allowed_q = {qk for qk, _ in filter_qkey_batches}
        pools = [q for q in pools if q["canonical_query_key"] in allowed_q]

    cached_by_v3: Dict[str, Dict[str, Any]] = {}
    if out_calls_jsonl.is_file():
        for line in out_calls_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ok") and rec.get("cache_key_v3"):
                cached_by_v3[rec["cache_key_v3"]] = rec

    src_hash_cache: Dict[str, str] = {}
    cached_reused_n = 0
    tasks: List[Dict[str, Any]] = []

    for q in pools:
        qkey = q["canonical_query_key"]
        ref_path = Path(q["ref_image_path"])
        ref_src_hash = _file_sha256_cached(ref_path, src_hash_cache)
        specs = build_dense_expected_pass_specs(q, seed=seed, passes=passes, max_batch_size=max_batch_size)

        for p_id in passes:
            batch_nums = sorted({b for (pp, b) in specs if pp == p_id})
            for batch_num in batch_nums:
                if filter_qkey_batches is not None and (qkey, batch_num) not in filter_qkey_batches:
                    continue
                sp = specs[(p_id, batch_num)]
                chunk = sp["ordered_candidates"]
                cand_src_hashes = [
                    _file_sha256_cached(Path(c_item["image_path"]), src_hash_cache)
                    for c_item in chunk
                ]
                ckey_v3_payload = {
                    "cache_version": 3,
                    "annotation_mode": DENSE_ANNOTATION_MODE,
                    "batch_policy": pol,
                    "max_batch_size": max_batch_size,
                    "seed": seed,
                    "canonical_query_key": qkey,
                    "pass_id": p_id,
                    "batch_idx": batch_num,
                    "ref_image_id": q["ref_id"],
                    "ref_src_sha256": ref_src_hash,
                    "instruction_sha256": sp["expected_instruction_sha256"],
                    "ordered_candidate_ids": sp["ordered_candidate_ids"],
                    "ordered_candidate_src_sha256s": cand_src_hashes,
                    "prompt_version": DENSE_PROMPT_VERSION,
                    "prompt_sha256": sp["expected_prompt_sha256"],
                    "schema_sha256": schema_hash,
                    "model_slug": CODEX_MODEL_SLUG,
                    "reasoning_effort": CODEX_REASONING_EFFORT,
                }
                cache_key_v3 = sha256_json(ckey_v3_payload)
                if cache_key_v3 in cached_by_v3:
                    cached_reused_n += 1
                    continue

                blind_pairs = [
                    (cb, Path(c_item["image_path"]))
                    for cb, c_item in zip(sp["candidate_ids_blind"], chunk)
                ]
                tasks.append(
                    {
                        "cache_key": cache_key_v3,
                        "cache_key_v3": cache_key_v3,
                        "batch_policy": pol,
                        "max_batch_size": max_batch_size,
                        "seed": seed,
                        "instruction_sha256": sp["expected_instruction_sha256"],
                        "ref_src_sha256": ref_src_hash,
                        "candidate_src_sha256s": cand_src_hashes,
                        "canonical_query_key": qkey,
                        "dataset": q["dataset"],
                        "query_id": q["query_id"],
                        "query_id_blind": q["query_id_blind"],
                        "pass_id": p_id,
                        "batch_idx": batch_num,
                        "n_batches_total": sp["n_batches_total"],
                        "instruction_text": q["instruction_text"],
                        "ref_image_path": ref_path,
                        "blind_pairs": blind_pairs,
                        "blind_to_real": sp["blind_to_real"],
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
    total_retries = 0
    t_batch_start = time.monotonic()

    if progress_log is not None:
        progress_log.parent.mkdir(parents=True, exist_ok=True)
        with progress_log.open("a", encoding="utf-8") as plf:
            plf.write(
                f"[{utc_now_iso()}] START passes={list(passes)} pools={len(pools)} cached={cached_reused_n} pending={len(tasks)} workers={max_workers} policy={pol}\n"
            )

    def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
        if quota_stop.is_set():
            return {"skipped_due_to_quota": True, "ok": False}
        res = invoke_dense_codex_call(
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
            "cache_key_v3": task["cache_key_v3"],
            "batch_policy": task["batch_policy"],
            "max_batch_size": task["max_batch_size"],
            "seed": task["seed"],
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
                att = int(rec.get("attempts", 1))
                if att > 1:
                    total_retries += att - 1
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
                    msg = f"[{utc_now_iso()}] progress {done_n}/{len(tasks)} ok={completed_ok} err={completed_err} retries={total_retries} elapsed={elapsed}s\n"
                    with progress_log.open("a", encoding="utf-8") as plf:
                        plf.write(msg)

    return {
        "n_pools": len(pools),
        "batch_policy": pol,
        "cached_reused": cached_reused_n,
        "new_tasks_executed": len(tasks) - skipped_quota,
        "skipped_due_to_quota": skipped_quota,
        "new_ok": completed_ok,
        "new_err": completed_err,
        "total_retries": total_retries,
        "stopped_due_to_quota": quota_stop.is_set(),
        "quota_error": quota_err_holder[0] if quota_err_holder else None,
        "elapsed_sec": round(time.monotonic() - t_batch_start, 2),
    }


def find_dense_ab_disagreed_batches(
    pools: Dict[str, Dict[str, Any]],
    calls_by_q: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]],
    *,
    include_already_adjudicated: bool = False,
) -> List[Tuple[str, int]]:
    """Return every (canonical_query_key, batch_idx) where Pass A and B disagree on instruction, relevance, or ANY of 19 codes."""
    disagreed: List[Tuple[str, int]] = []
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
            needs_c = out_a["instruction_status"] != out_b["instruction_status"]
            if not needs_c:
                ca_by_real = {rec_a["blind_to_real"][c["candidate_id_blind"]]: c for c in out_a["candidates"]}
                cb_by_real = {rec_b["blind_to_real"][c["candidate_id_blind"]]: c for c in out_b["candidates"]}
                for cid in set(ca_by_real.keys()) & set(cb_by_real.keys()):
                    ca, cb = ca_by_real[cid], cb_by_real[cid]
                    if ca["relevance"] != cb["relevance"]:
                        needs_c = True
                        break
                    sa_map = ca["statuses"]
                    sb_map = cb["statuses"]
                    if any(sa_map.get(fid) != sb_map.get(fid) for fid in DENSE_19_FIDS):
                        needs_c = True
                        break
            if needs_c:
                disagreed.append((qkey, b_idx))
    return disagreed


def _reconcile_dense_field(
    val_a: Optional[str],
    val_b: Optional[str],
    val_c: Optional[str],
    *,
    tie_label: str = "uncertain",
) -> Tuple[str, str]:
    """Per-field 2-or-3-pass reconciliation. NEVER coerces missing required passes into valid labels."""
    if val_a is None or val_b is None:
        return "missing", "incomplete_missing_ab"
    if val_a == val_b:
        return val_a, "stable_agree"
    if val_c is None:
        return "missing", "incomplete_missing_pass_c"
    cnt = Counter([val_a, val_b, val_c])
    top_val, top_n = cnt.most_common(1)[0]
    if top_n >= 2 and sum(1 for _, n in cnt.items() if n == top_n) == 1:
        return top_val, "adjudicated_2of3"
    return tie_label, "unresolved_3way_tie"


def _cohens_kappa_pairs(pairs: List[Tuple[str, str]]) -> Optional[float]:
    n_p = len(pairs)
    if n_p == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n_p
    ma: Counter = Counter(a for a, _ in pairs)
    mb: Counter = Counter(b for _, b in pairs)
    pe = sum((ma[k] / n_p) * (mb[k] / n_p) for k in set(ma) | set(mb))
    if (1.0 - pe) <= 1e-12:
        return None
    return round((po - pe) / (1.0 - pe), 4)


def reconcile_dense_judgments(
    pools_jsonl: Path,
    calls_jsonl: Path,
    out_reconciled_jsonl: Path,
    *,
    run_pass_c_fn: Optional[Any] = None,
    require_fingerprints: bool = True,
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
    seed: int = DENSE_DEFAULT_SEED,
    representative_only: bool = True,
) -> Dict[str, Any]:
    """Unblind and strictly reconcile Dense 19-code Pass A/B/C calls."""
    schema_file = calls_jsonl.parent / "dense_output_schema.json"
    if not schema_file.is_file():
        schema_file.parent.mkdir(parents=True, exist_ok=True)
        schema_file.write_text(json.dumps(DENSE_OUTPUT_SCHEMA, indent=2), encoding="utf-8")
    expected_schema_sha = sha256_file(schema_file)

    pool_list = _load_rep_pools(pools_jsonl) if representative_only else [
        json.loads(l) for l in pools_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    pools = {r["canonical_query_key"]: r for r in pool_list}

    calls_by_q: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    raw_calls: List[Dict[str, Any]] = []
    rejected_stale_or_mismatch = 0
    rejected_reasons: Counter = Counter()
    tier_counts: Counter = Counter()

    def _load_valid(tmp_dir: Path) -> None:
        nonlocal rejected_stale_or_mismatch
        calls_by_q.clear()
        raw_calls.clear()
        tier_counts.clear()
        rejected_reasons.clear()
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
                rejected_reasons["query_not_in_target_pools"] += 1
                continue
            ok_v, reason, tier = verify_dense_call_record_against_pool(
                rec,
                p_row,
                src_hc,
                stg_hc,
                tmp_dir,
                expected_schema_sha256=expected_schema_sha,
                seed=seed,
                max_batch_size=max_batch_size,
                require_fingerprints=require_fingerprints,
            )
            if not ok_v:
                rejected_stale_or_mismatch += 1
                rejected_reasons[reason] += 1
                continue
            tier_counts[tier] += 1
            calls_by_q[qkey][rec["pass_id"]][int(rec["batch_idx"])] = rec

    with tempfile.TemporaryDirectory(prefix="dense_reconcile_verify_") as rec_tmp:
        rec_tmp_p = Path(rec_tmp)
        _load_valid(rec_tmp_p)
        disagreed_before = find_dense_ab_disagreed_batches(pools, calls_by_q, include_already_adjudicated=False)
        if disagreed_before and run_pass_c_fn is not None:
            run_pass_c_fn(disagreed_before)
            _load_valid(rec_tmp_p)
        all_disagreed = find_dense_ab_disagreed_batches(pools, calls_by_q, include_already_adjudicated=True)
        missing_required_pass_c = find_dense_ab_disagreed_batches(pools, calls_by_q, include_already_adjudicated=False)

    def _collect_pass_map(qkey: str, pid: str) -> Optional[Dict[str, Any]]:
        batches = calls_by_q.get(qkey, {}).get(pid, {})
        if not batches:
            return None
        cand_map: Dict[str, Dict[str, Any]] = {}
        inst_statuses: List[str] = []
        inst_evidences: List[str] = []
        inst_bases: List[str] = []
        pool_multi: List[bool] = []
        pool_ambig: List[bool] = []
        for b_idx in sorted(batches):
            rec = batches[b_idx]
            b2r = rec["blind_to_real"]
            out = rec["output"]
            inst_statuses.append(out["instruction_status"])
            inst_evidences.append(out["instruction_evidence"])
            inst_bases.append(out.get("instruction_applicability_basis", ""))
            pool_multi.append(bool(out["pool_notes"]["possible_multiple_valid_candidates"]))
            pool_ambig.append(bool(out["pool_notes"]["possible_annotation_ambiguity"]))
            for c_out in out["candidates"]:
                real_id = b2r[c_out["candidate_id_blind"]]
                ev_map = {e["failure_id"]: e["evidence"] for e in c_out.get("evidences", [])}
                cand_map[real_id] = {
                    "relevance": c_out["relevance"],
                    "satisfied_constraints": c_out["satisfied_constraints"],
                    "violated_constraints": c_out["violated_constraints"],
                    "uncertain_constraints": c_out["uncertain_constraints"],
                    "statuses": dict(c_out["statuses"]),
                    "evidences": ev_map,
                }
        return {
            "instruction_status": inst_statuses[0] if len(set(inst_statuses)) == 1 else "ambiguous",
            "instruction_evidence": inst_evidences[0],
            "instruction_applicability_basis": inst_bases[0] if inst_bases else "",
            "possible_multiple_valid_candidates": any(pool_multi),
            "possible_annotation_ambiguity": any(pool_ambig),
            "candidates": cand_map,
        }

    reconciled_rows: List[Dict[str, Any]] = []
    rel_pairs: List[Tuple[str, str]] = []
    per_fid_pairs: Dict[str, List[Tuple[str, str]]] = {fid: [] for fid in DENSE_19_FIDS}
    per_fid_final_counts: Dict[str, Counter] = {fid: Counter() for fid in DENSE_19_FIDS}
    n_order_sensitive_queries = 0
    n_pass_c_used = 0
    n_incomplete_queries = 0
    total_missing_cells = 0
    actual_models_observed: Set[str] = set()
    total_retries_logged = 0

    for rec in raw_calls:
        if rec.get("actual_model_id_observed"):
            actual_models_observed.add(str(rec["actual_model_id_observed"]))
        att = int(rec.get("attempts", 1))
        if att > 1:
            total_retries_logged += att - 1

    for qkey, qinfo in sorted(pools.items()):
        pa = _collect_pass_map(qkey, "A")
        pb = _collect_pass_map(qkey, "B")
        pc = _collect_pass_map(qkey, "C")
        if pc is not None:
            n_pass_c_used += 1

        exp_batches = len(build_dense_batches(qinfo["candidates"], max_batch_size=max_batch_size))
        has_all_a = len(calls_by_q.get(qkey, {}).get("A", {})) == exp_batches
        has_all_b = len(calls_by_q.get(qkey, {}).get("B", {})) == exp_batches

        if not pa and not pb:
            n_incomplete_queries += 1
            reconciled_rows.append(
                {
                    "canonical_query_key": qkey,
                    "dataset": qinfo["dataset"],
                    "query_id": qinfo["query_id"],
                    "annotation_mode": DENSE_ANNOTATION_MODE,
                    "label_source": LABEL_SOURCE_CODEX,
                    "human_verified": False,
                    "judge_status": "missing_judge_output",
                    "dense_complete": False,
                    "candidates": {},
                    "query_failure_status": {},
                }
            )
            continue

        inst_a = pa["instruction_status"] if pa else None
        inst_b = pb["instruction_status"] if pb else None
        inst_c = pc["instruction_status"] if pc else None
        inst_stat, inst_reconcile = _reconcile_dense_field(inst_a, inst_b, inst_c, tie_label="ambiguous")

        q_order_sensitive = (inst_a is not None and inst_b is not None and inst_a != inst_b)
        q_incomplete = not (has_all_a and has_all_b)
        cand_out: Dict[str, Any] = {}
        cand_ids = [str(c["image_id"]) for c in qinfo["candidates"]]

        for cid in cand_ids:
            ca = pa["candidates"].get(cid) if pa else None
            cb = pb["candidates"].get(cid) if pb else None
            cc = pc["candidates"].get(cid) if pc else None

            ra = ca["relevance"] if ca else None
            rb = cb["relevance"] if cb else None
            rc = cc["relevance"] if cc else None
            if ra is not None and rb is not None:
                rel_pairs.append((ra, rb))
                if ra != rb:
                    q_order_sensitive = True

            final_rel, rel_status = _reconcile_dense_field(ra, rb, rc, tie_label="ambiguous")
            if final_rel == "missing":
                q_incomplete = True

            pass_rels = [r for r in (ra, rb, rc) if r is not None]
            fid_out: Dict[str, Any] = {}
            for fid in DENSE_19_FIDS:
                sa = ca["statuses"].get(fid) if ca else None
                sb = cb["statuses"].get(fid) if cb else None
                sc = cc["statuses"].get(fid) if cc else None
                if sa is not None and sb is not None:
                    per_fid_pairs[fid].append((sa, sb))
                    if sa != sb:
                        q_order_sensitive = True

                f_final, f_rec = _reconcile_dense_field(sa, sb, sc, tie_label="uncertain")
                per_fid_final_counts[fid][f_final] += 1
                if f_final == "missing":
                    q_incomplete = True
                    total_missing_cells += 1

                # Pick first non-empty evidence among A, B, C (preferring passes matching f_final)
                evs_matching = [
                    p_obj["evidences"].get(fid, "")
                    for p_obj, st in ((ca, sa), (cb, sb), (cc, sc))
                    if p_obj and st == f_final and p_obj["evidences"].get(fid, "")
                ]
                evs_any = [
                    p_obj["evidences"].get(fid, "")
                    for p_obj in (ca, cb, cc)
                    if p_obj and p_obj["evidences"].get(fid, "")
                ]
                ev_str = evs_matching[0] if evs_matching else (evs_any[0] if evs_any else "")

                if f_final == "missing":
                    f_inc = "missing"
                elif f_final in ("present", "uncertain"):
                    f_inc = "present"
                else:
                    f_inc = f_final

                fid_out[fid] = {
                    "status": f_final,
                    "inclusive_status": f_inc,
                    "reconciliation": f_rec,
                    "pass_statuses": [s for s in (sa, sb, sc) if s is not None],
                    "evidence": ev_str,
                }

            cand_out[cid] = {
                "relevance": final_rel,
                "relevance_reconciliation": rel_status,
                "pass_relevances": pass_rels,
                "observations": fid_out,
            }

        if q_order_sensitive:
            n_order_sensitive_queries += 1
        if q_incomplete:
            n_incomplete_queries += 1

        # Roll up query-level dense status for the 19 codes
        q_f_status: Dict[str, Any] = {}
        for fid in DENSE_19_FIDS:
            cand_sts = [cand_out[cid]["observations"][fid]["status"] for cid in cand_ids]
            if "present" in cand_sts:
                st_strict, st_inc = "present", "present"
            elif "missing" in cand_sts:
                st_strict, st_inc = "missing", "missing"
            elif "uncertain" in cand_sts:
                st_strict, st_inc = "uncertain", "present"
            elif all(s == "not_applicable" for s in cand_sts):
                st_strict, st_inc = "not_applicable", "not_applicable"
            else:
                st_strict, st_inc = "absent", "absent"
            q_f_status[fid] = {
                "strict_status": st_strict,
                "inclusive_status": st_inc,
                "cand_statuses": cand_sts,
            }

        pass_maps_nonnull = [p for p in (pa, pb, pc) if p is not None]
        reconciled_rows.append(
            {
                "canonical_query_key": qkey,
                "dataset": qinfo["dataset"],
                "query_id": qinfo["query_id"],
                "annotation_mode": DENSE_ANNOTATION_MODE,
                "label_source": LABEL_SOURCE_CODEX,
                "human_verified": False,
                "judge_status": "assessed" if not q_incomplete else "incomplete",
                "dense_complete": not q_incomplete,
                "n_passes": len(pass_maps_nonnull),
                "order_sensitive": q_order_sensitive,
                "instruction_status": inst_stat,
                "instruction_reconciliation": inst_reconcile,
                "instruction_applicability_basis": pa["instruction_applicability_basis"] if pa else "",
                "possible_multiple_valid_candidates": any(p["possible_multiple_valid_candidates"] for p in pass_maps_nonnull),
                "possible_annotation_ambiguity": any(p["possible_annotation_ambiguity"] for p in pass_maps_nonnull),
                "candidates": cand_out,
                "query_failure_status": q_f_status,
            }
        )

    out_reconciled_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_reconciled_jsonl.open("w", encoding="utf-8") as fh:
        for row in reconciled_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_rel_pairs = len(rel_pairs)
    n_rel_agree = sum(1 for a, b in rel_pairs if a == b)
    per_failure_ab: Dict[str, Any] = {}
    for fid in DENSE_19_FIDS:
        f_pairs = per_fid_pairs[fid]
        n_fp = len(f_pairs)
        n_pos_union = sum(1 for a, b in f_pairs if a == "present" or b == "present")
        n_pos_both = sum(1 for a, b in f_pairs if a == "present" and b == "present")
        n_unc_either = sum(1 for a, b in f_pairs if a == "uncertain" or b == "uncertain")
        n_trig_c = sum(1 for a, b in f_pairs if a != b)
        per_failure_ab[fid] = {
            "n_pairs": n_fp,
            "exact_agreement_rate": round(sum(1 for a, b in f_pairs if a == b) / n_fp, 4) if n_fp else None,
            "positive_agreement_rate": round(n_pos_both / n_pos_union, 4) if n_pos_union else None,
            "n_positive_both": n_pos_both,
            "n_positive_union": n_pos_union,
            "uncertain_either_rate": round(n_unc_either / n_fp, 4) if n_fp else None,
            "pass_c_trigger_rate": round(n_trig_c / n_fp, 4) if n_fp else None,
            "cohens_kappa": _cohens_kappa_pairs(f_pairs),
            "reconciled_status_counts": dict(per_fid_final_counts[fid]),
        }

    plan_stats = compute_dense_plan_stats(pools_jsonl, max_batch_size=max_batch_size) if representative_only else {
        "batches_per_pass": sum(len(build_dense_batches(q["candidates"], max_batch_size=max_batch_size)) for q in pool_list)
    }

    return {
        "annotation_mode": DENSE_ANNOTATION_MODE,
        "batch_policy": batch_policy_name(max_batch_size),
        "max_batch_size": max_batch_size,
        "seed": seed,
        "n_queries_total": len(pools),
        "n_queries_assessed": sum(1 for r in reconciled_rows if r["judge_status"] == "assessed"),
        "n_queries_incomplete": n_incomplete_queries,
        "total_missing_cells": total_missing_cells,
        "batches_per_pass": plan_stats["batches_per_pass"],
        "n_batches_disagreed_ab": len(all_disagreed),
        "batch_pass_c_trigger_rate": round(len(all_disagreed) / plan_stats["batches_per_pass"], 4) if plan_stats["batches_per_pass"] else None,
        "n_pass_c_adjudicated_queries": n_pass_c_used,
        "n_order_sensitive_queries": n_order_sensitive_queries,
        "pass_ab_relevance_pairs": n_rel_pairs,
        "pass_ab_relevance_agree": n_rel_agree,
        "pass_ab_relevance_agreement_rate": round(n_rel_agree / n_rel_pairs, 4) if n_rel_pairs else None,
        "pass_ab_relevance_cohens_kappa": _cohens_kappa_pairs(rel_pairs),
        "actual_models_observed": sorted(actual_models_observed) if actual_models_observed else None,
        "raw_calls_total": len(raw_calls),
        "raw_calls_ok": sum(1 for r in raw_calls if r.get("ok")),
        "raw_calls_err": sum(1 for r in raw_calls if not r.get("ok")),
        "total_retries_logged": total_retries_logged,
        "rejected_stale_or_mismatch_calls": rejected_stale_or_mismatch,
        "rejected_reasons": dict(rejected_reasons),
        "missing_required_pass_c_count": len(missing_required_pass_c),
        "missing_required_pass_c_pairs": [f"{q}:{b}" for q, b in missing_required_pass_c[:20]],
        "verification_tiers": dict(tier_counts),
        "per_failure_ab_agreement": per_failure_ab,
    }


def replay_and_compare_dense(
    pools_jsonl: Path,
    calls_jsonl: Path,
    reconciled_jsonl: Path,
    *,
    require_fingerprints: bool = True,
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
    seed: int = DENSE_DEFAULT_SEED,
    representative_only: bool = True,
) -> Dict[str, Any]:
    """Independently replay raw valid dense calls and compare every record against dense_reconciled.jsonl."""
    mismatches: List[str] = []
    with tempfile.TemporaryDirectory(prefix="dense_replay_") as tmpd:
        tmp_rec = Path(tmpd) / "dense_replayed.jsonl"
        summary = reconcile_dense_judgments(
            pools_jsonl,
            calls_jsonl,
            tmp_rec,
            run_pass_c_fn=None,
            require_fingerprints=require_fingerprints,
            max_batch_size=max_batch_size,
            seed=seed,
            representative_only=representative_only,
        )
        replayed = {
            r["canonical_query_key"]: r
            for r in (json.loads(l) for l in tmp_rec.read_text(encoding="utf-8").splitlines() if l.strip())
        }
    if not reconciled_jsonl.is_file():
        return {"ok": False, "mismatches": [f"Missing {reconciled_jsonl}"], "summary": summary}

    stored: Dict[str, Any] = {}
    for line in reconciled_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ck = row.get("canonical_query_key")
        if ck in stored:
            mismatches.append(f"Duplicate stored dense reconciled key: {ck}")
        stored[ck] = row

    if set(stored.keys()) != set(replayed.keys()):
        mismatches.append(
            f"Dense reconciled key set mismatch: missing={len(set(replayed) - set(stored))} extra={len(set(stored) - set(replayed))}"
        )
    for ck in sorted(set(stored.keys()) & set(replayed.keys())):
        if stored[ck] != replayed[ck]:
            mismatches.append(f"Dense reconciled content mismatch vs raw replay for {ck}")
            if len(mismatches) >= 20:
                break

    ok = (
        len(mismatches) == 0
        and summary.get("missing_required_pass_c_count", 0) == 0
        and summary.get("n_queries_incomplete", 0) == 0
        and summary.get("total_missing_cells", 0) == 0
    )
    return {"ok": ok, "mismatches": mismatches, "summary": summary}


def run_dense_preflight(max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE) -> Dict[str, Any]:
    """Run a 3-query (1 EDIR, 1 PinPoint, 1 FashionIQ) Pass A+B preflight + cache hit test.

    Deliberately selects queries with largest batch sizes (5 candidates where available) to stress-test schema & length.
    """
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    rep = _load_rep_pools(pools_p)
    pick_keys: Set[str] = set()
    for ds in ("edir", "pinpoint", "fashioniq"):
        ds_rows = [q for q in rep if q["dataset"] == ds]
        # Pick a query with 5 candidates if present (1 batch of 5) to stress-test max_batch_size
        five_c = [q for q in ds_rows if len(q["candidates"]) == max_batch_size]
        chosen = five_c[0] if five_c else ds_rows[0]
        pick_keys.add(chosen["canonical_query_key"])

    preflight_dir = DENSE_DIR / "preflight"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    calls_p = preflight_dir / "preflight_calls.jsonl"
    rec_p = preflight_dir / "preflight_reconciled.jsonl"
    prog_log = preflight_dir / "preflight_progress.log"

    plan_stats = compute_dense_plan_stats(pools_p, max_batch_size=max_batch_size)
    res1 = run_dense_batch_judging(
        pools_jsonl=pools_p,
        out_calls_jsonl=calls_p,
        max_workers=2,
        passes=("A", "B"),
        filter_qkeys=pick_keys,
        max_batch_size=max_batch_size,
        progress_log=prog_log,
    )
    res2 = run_dense_batch_judging(
        pools_jsonl=pools_p,
        out_calls_jsonl=calls_p,
        max_workers=2,
        passes=("A", "B"),
        filter_qkeys=pick_keys,
        max_batch_size=max_batch_size,
    )
    assert res2["new_tasks_executed"] == 0, f"Dense preflight cache hit failed: {res2}"

    sub_pools_p = preflight_dir / "preflight_pools.jsonl"
    sub_pools_p.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in rep if q["canonical_query_key"] in pick_keys) + "\n",
        encoding="utf-8",
    )
    rec_sum = reconcile_dense_judgments(
        sub_pools_p, calls_p, rec_p, run_pass_c_fn=None, require_fingerprints=True, max_batch_size=max_batch_size
    )

    out = {
        "generated_utc": utc_now_iso(),
        "codex_cli_version": get_codex_version(),
        "judge_requested": JUDGE_REQUESTED,
        "model_slug_requested": CODEX_MODEL_SLUG,
        "reasoning_effort_requested": CODEX_REASONING_EFFORT,
        "prompt_version": DENSE_PROMPT_VERSION,
        "preflight_queries": sorted(pick_keys),
        "full_plan_stats": plan_stats,
        "pass1": res1,
        "cache_recheck": res2,
        "reconcile_preview": rec_sum,
    }
    (DENSE_DIR / "dense_preflight.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_dense_ab_all(max_workers: int = 3, max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE) -> Dict[str, Any]:
    """Run Dense Pass A+B on all 180 locked representative queries (resumable, reusing valid preflight calls)."""
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    DENSE_DIR.mkdir(parents=True, exist_ok=True)
    calls_p = DENSE_DIR / "dense_calls.jsonl"
    prog_log = DENSE_DIR / "dense_progress.log"

    # Seed dense_calls.jsonl from valid preflight calls if matching policy
    pf_calls = DENSE_DIR / "preflight" / "preflight_calls.jsonl"
    pol = batch_policy_name(max_batch_size)
    if not calls_p.is_file() and pf_calls.is_file():
        valid_lines = [
            l
            for l in pf_calls.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("ok") and json.loads(l).get("batch_policy") == pol
        ]
        if valid_lines:
            calls_p.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

    return run_dense_batch_judging(
        pools_jsonl=pools_p,
        out_calls_jsonl=calls_p,
        max_workers=max_workers,
        passes=("A", "B"),
        max_batch_size=max_batch_size,
        progress_log=prog_log,
        representative_only=True,
    )


def build_combined_reconciled_and_provenance(
    *,
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
    max_workers: int = 3,
    sync_to_docs: bool = True,
) -> Dict[str, Any]:
    """Combine 180 dense_v2 representative rows + 120 sparse_v1 diagnostic rows cleanly without mutating sparse logs."""
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    dense_rec_p = DENSE_DIR / "dense_reconciled.jsonl"
    dense_prov_p = DENSE_DIR / "dense_provenance.json"
    sparse_rec_p = ARTIFACT_ROOT / "codex_judge" / "codex_reconciled.jsonl"
    sparse_prov_p = ARTIFACT_ROOT / "codex_judge" / "codex_provenance.json"

    pools = {
        r["canonical_query_key"]: r
        for r in (json.loads(l) for l in pools_p.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    dense_rows = {
        r["canonical_query_key"]: r
        for r in (json.loads(l) for l in dense_rec_p.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    sparse_rows = {
        r["canonical_query_key"]: r
        for r in (json.loads(l) for l in sparse_rec_p.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    combined_rows: List[Dict[str, Any]] = []
    n_dense_used = 0
    n_sparse_used = 0
    for qkey, qinfo in sorted(pools.items()):
        if qinfo.get("sample_design") == "representative_prob":
            if qkey not in dense_rows:
                raise RuntimeError(f"Missing dense reconciled row for representative query {qkey}")
            row = dict(dense_rows[qkey])
            row["annotation_mode"] = DENSE_ANNOTATION_MODE
            combined_rows.append(row)
            n_dense_used += 1
        else:
            if qkey not in sparse_rows:
                raise RuntimeError(f"Missing sparse reconciled row for diagnostic query {qkey}")
            row = dict(sparse_rows[qkey])
            row["annotation_mode"] = "sparse_v1"
            combined_rows.append(row)
            n_sparse_used += 1

    comb_rec_p = DENSE_DIR / "combined_reconciled.jsonl"
    with comb_rec_p.open("w", encoding="utf-8") as fh:
        for row in combined_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    dense_prov = json.loads(dense_prov_p.read_text(encoding="utf-8"))
    sparse_prov = json.loads(sparse_prov_p.read_text(encoding="utf-8")) if sparse_prov_p.is_file() else {}
    comb_prov = {
        **dense_prov,
        "combined_annotation_policy": {
            "representative_prob_180": DENSE_ANNOTATION_MODE,
            "diagnostic_120": "sparse_v1",
            "n_representative_dense": n_dense_used,
            "n_diagnostic_sparse": n_sparse_used,
            "strict_separation_note": (
                "180 representative queries use dense_v2 (explicit 4-state labels for all 19 model codes + relevance). "
                "120 diagnostic queries retain original sparse_v1 labels in a separate namespace and are NEVER pooled into dense representative estimates."
            ),
        },
        "sparse_diagnostic_provenance": {
            "prompt_version": sparse_prov.get("prompt_version"),
            "schema_sha256": sparse_prov.get("schema_sha256"),
            "summary": sparse_prov.get("summary"),
        },
    }
    comb_prov_p = DENSE_DIR / "combined_provenance.json"
    comb_prov_p.write_text(json.dumps(comb_prov, indent=2, ensure_ascii=False), encoding="utf-8")
    if sync_to_docs:
        DOCS_ROOT.mkdir(parents=True, exist_ok=True)
        (DOCS_ROOT / "codex_provenance.json").write_text(json.dumps(comb_prov, indent=2, ensure_ascii=False), encoding="utf-8")
    return comb_prov


def run_dense_c_and_finalize(
    max_workers: int = 3,
    max_batch_size: int = DENSE_DEFAULT_MAX_BATCH_SIZE,
    sync_to_docs: bool = True,
) -> Dict[str, Any]:
    """Run Pass C for all Dense A/B disagreements, write dense_reconciled.jsonl + provenance + combined files."""
    pools_p = ARTIFACT_ROOT / "blind_query_pools.jsonl"
    calls_p = DENSE_DIR / "dense_calls.jsonl"
    rec_p = DENSE_DIR / "dense_reconciled.jsonl"
    prog_log = DENSE_DIR / "dense_progress.log"

    def _run_c(qkey_batches: List[Tuple[str, int]]) -> None:
        res = run_dense_batch_judging(
            pools_jsonl=pools_p,
            out_calls_jsonl=calls_p,
            max_workers=max_workers,
            passes=("C",),
            filter_qkey_batches=set(qkey_batches),
            max_batch_size=max_batch_size,
            progress_log=prog_log,
            representative_only=True,
        )
        if res.get("stopped_due_to_quota"):
            raise RuntimeError(f"Dense Pass C stopped due to quota: {res.get('quota_error')}")

    rec_summary = reconcile_dense_judgments(
        pools_p,
        calls_p,
        rec_p,
        run_pass_c_fn=_run_c,
        require_fingerprints=True,
        max_batch_size=max_batch_size,
        representative_only=True,
    )
    schema_p = DENSE_DIR / "dense_output_schema.json"
    prov = {
        "schema_version": "2.0.0",
        "annotation_mode": DENSE_ANNOTATION_MODE,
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
        "prompt_version": DENSE_PROMPT_VERSION,
        "batch_policy": batch_policy_name(max_batch_size),
        "max_batch_size": max_batch_size,
        "seed": DENSE_DEFAULT_SEED,
        "schema_sha256": sha256_file(schema_p) if schema_p.is_file() else None,
        "command_template_redacted": (
            f'codex exec -m {CODEX_MODEL_SLUG} -c model_reasoning_effort="{CODEX_REASONING_EFFORT}" '
            '-s read-only --ephemeral --skip-git-repo-check -C <empty_sandbox> '
            '--output-schema <dense_output_schema.json> --json -o <out.json> -i <ref.jpg> [-i <c_k.jpg> ...] -'
        ),
        "max_workers": max_workers,
        "plan_stats": compute_dense_plan_stats(pools_p, max_batch_size=max_batch_size),
        "summary": rec_summary,
    }
    (DENSE_DIR / "dense_provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")

    # Only build combined & sync to docs when dense Pass A/B/C is 100% complete!
    if (
        rec_summary.get("missing_required_pass_c_count", 0) == 0
        and rec_summary.get("n_queries_incomplete", 0) == 0
        and rec_summary.get("total_missing_cells", 0) == 0
    ):
        return build_combined_reconciled_and_provenance(
            max_batch_size=max_batch_size, max_workers=max_workers, sync_to_docs=sync_to_docs
        )
    return prov


def main() -> None:
    ap = argparse.ArgumentParser(description="Dense 19-code Codex 6.1-sol-high AI Visual Judge CLI")
    ap.add_argument("--plan", action="store_true", help="Print locked representative pool & batch plan stats (no AI)")
    ap.add_argument("--preflight", action="store_true", help="Run 3-query (EDIR/PP/FIQ) Pass A+B preflight + cache check")
    ap.add_argument("--run-ab", action="store_true", help="Run/resume Dense Pass A+B on all 180 representative queries")
    ap.add_argument("--run-c-and-reconcile", action="store_true", help="Run/resume Dense Pass C + reconcile + provenance")
    ap.add_argument("--replay", action="store_true", help="Independently replay raw dense calls vs dense_reconciled.jsonl")
    ap.add_argument("--max-workers", type=int, default=3)
    ap.add_argument("--max-batch-size", type=int, default=DENSE_DEFAULT_MAX_BATCH_SIZE)
    args = ap.parse_args()

    if args.plan:
        print(json.dumps(compute_dense_plan_stats(max_batch_size=args.max_batch_size), indent=2))
    elif args.preflight:
        print(json.dumps(run_dense_preflight(max_batch_size=args.max_batch_size), indent=2, ensure_ascii=False))
    elif args.run_ab:
        print(json.dumps(run_dense_ab_all(max_workers=args.max_workers, max_batch_size=args.max_batch_size), indent=2))
    elif args.run_c_and_reconcile:
        res = run_dense_c_and_finalize(max_workers=args.max_workers, max_batch_size=args.max_batch_size)
        print(json.dumps(res.get("summary", res), indent=2, ensure_ascii=False))
    elif args.replay:
        res = replay_and_compare_dense(
            ARTIFACT_ROOT / "blind_query_pools.jsonl",
            DENSE_DIR / "dense_calls.jsonl",
            DENSE_DIR / "dense_reconciled.jsonl",
            require_fingerprints=True,
            max_batch_size=args.max_batch_size,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

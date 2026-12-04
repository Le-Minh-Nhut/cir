#!/usr/bin/env python3
"""Zero-Leak, High-Res, Quota-Efficient, Resumable Tiered VLM-Proxy Judge Pipeline (v3).

Runs ONLY via non-interactive `codex exec` against blind items (never touching
`validated_labels_v3.json` or `blind_labeling_pack_v3/`), tagging every verdict
with `label_source = "proxy_vlm_judge_tiered"` and watermarking every diagnostic
aggregation with `VLM-JUDGE PROXY DIAGNOSTIC — NOT HUMAN GROUND TRUTH`.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import PIL.ImageOps

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v3 import write_json_atomic  # noqa: E402
from workbench.probes_v3.semantic_labels_v3 import (  # noqa: E402
    EDIR_DIR,
    EDIR_SPLIT,
    FORBIDDEN_BLIND_REGEX,
    PP_DIR,
    PP_SPLIT,
    V2_PROBE_ROOT,
    V3_PROBE_ROOT,
    V3_PROTOCOL_VERSION,
    _compute_cohens_kappa,
    _fiq_img_path,
    _load_jsonl,
    aggregate_all_models_from_banks,
    compute_joint_status,
)

PROXY_LABEL_SOURCE = "proxy_vlm_judge_tiered"
DIAGNOSTIC_WATERMARK = "VLM-JUDGE PROXY DIAGNOSTIC — NOT HUMAN GROUND TRUTH"
DEFAULT_OUT_DIR = V3_PROBE_ROOT / "vlm_proxy_judge"
DEFAULT_PACK_DIR = V3_PROBE_ROOT / "blind_labeling_pack_v3"
DEFAULT_KEY_PATH = V3_PROBE_ROOT / "private_unblind_keys_v3/unblind_key_v3.json"
DEFAULT_BANKS_DIR = V3_PROBE_ROOT / "locked_candidate_banks"

WAVE_ORDER: Tuple[str, ...] = (
    "wave1_e08_v04",
    "wave2_e09_f26",
    "wave3_e18_v08",
    "wave4_v05",
    "wave5_e15",
)
CALIBRATION_AUDIT_SEED = 20261203
VALID_STATUSES = ("satisfied", "violated", "unknown", "not_applicable")
VALID_CONFIDENCES = ("high", "medium", "low")
NON_TOOL_ITEM_TYPES = frozenset({"agent_message", "reasoning", "user_message", "hook_prompt"})
TOOL_ITEM_TYPES = frozenset(
    {
        "command_execution",
        "mcp_tool_call",
        "web_search",
        "file_change",
        "dynamic_tool_call",
        "collab_tool_call",
        "image_view",
        "image_generation",
    }
)
QUOTA_EXIT_CODE = 42

_QUOTA_ERROR_RX = re.compile(
    r"(rate[\s_]?limit|usage[\s_]?limit|quota|too many requests|limit reached|session_budget_exceeded)",
    re.IGNORECASE,
)
_QUOTA_HTTP_429_RX = re.compile(r"(?:\bhttp\s*429\b|\bstatus\s*:?\s*429\b|\b429\b)", re.IGNORECASE)

CODEX_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["item_id", "requested_category_change", "candidates"],
    "properties": {
        "item_id": {"type": "string"},
        "requested_category_change": {"type": "boolean"},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "candidate_slot",
                    "clause_verdicts",
                    "preservation_verdicts",
                    "entity_binding_status",
                    "entity_binding_confidence",
                    "candidate_matches_requested_category",
                    "overall_confidence",
                    "needs_escalation",
                    "brief_rationale",
                ],
                "properties": {
                    "candidate_slot": {"type": "string"},
                    "clause_verdicts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["clause_id", "status", "confidence", "brief_reason"],
                            "properties": {
                                "clause_id": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["satisfied", "violated", "unknown", "not_applicable"],
                                },
                                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                                "brief_reason": {"type": "string"},
                            },
                        },
                    },
                    "preservation_verdicts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["requirement_idx", "status", "confidence", "brief_reason"],
                            "properties": {
                                "requirement_idx": {"type": "integer"},
                                "status": {
                                    "type": "string",
                                    "enum": ["satisfied", "violated", "unknown", "not_applicable"],
                                },
                                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                                "brief_reason": {"type": "string"},
                            },
                        },
                    },
                    "entity_binding_status": {
                        "type": "string",
                        "enum": ["satisfied", "violated", "unknown", "not_applicable"],
                    },
                    "entity_binding_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "candidate_matches_requested_category": {
                        "type": "string",
                        "enum": ["satisfied", "violated", "unknown", "not_applicable"],
                    },
                    "overall_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "needs_escalation": {"type": "boolean"},
                    "brief_rationale": {"type": "string"},
                },
            },
        },
    },
}

# Byte-identical static prompt prefix across ALL calls for prompt caching.
# Intentionally avoids forbidden blind-pack tokens.
STATIC_JUDGE_PROMPT_PREFIX: str = (
    "You are an impartial visual-semantic verifier for Composed Image Retrieval.\n"
    "RULES:\n"
    "1. Do NOT call any tools, shell commands, web searches, or file operations; judge SOLELY from the attached images and the item input below.\n"
    "2. Attached images are labeled on top banners: 'REFERENCE IMAGE (REF)' is the reference image, and 'CANDIDATE <SLOT>' tiles/images identify candidate slots (A, B, ...). Match each candidate_slot strictly to its labeled banner.\n"
    "3. Evaluate ONLY the slots listed in `slots_to_evaluate`, returning one object in `candidates` per slot in that exact list.\n"
    "4. Check EACH clause in `clauses` independently by exact `clause_id` (`c0`, `c1`, ...), returning one verdict per clause in `clause_verdicts`.\n"
    "5. Check EACH preservation requirement in `preservation_prompts` independently by 0-based `requirement_idx` (`0`, `1`, ...), returning one verdict per requirement in `preservation_verdicts`.\n"
    "6. Condition statuses (`satisfied`, `violated`, `unknown`, `not_applicable`):\n"
    "   - `satisfied`: clearly and unambiguously fulfilled by the candidate image (relative to REF when relational/comparative).\n"
    "   - `violated`: clearly and unambiguously contradicted by the candidate image.\n"
    "   - `unknown`: occluded, too blurry/small, missing visual evidence, or genuinely ambiguous. NEVER guess `violated` when uncertain; mark `status=\"unknown\"` and `needs_escalation=true`.\n"
    "   - `not_applicable`: condition does not apply to this query/slot.\n"
    "7. Requested category/domain change (T12): If the instruction explicitly requests changing the object/domain category (e.g., turning an item or color theme into Home Decor, pillow, lamp, dining room, or living room), set `requested_category_change=true`, judge `candidate_matches_requested_category` (`satisfied`, `violated`, or `unknown`), and mark domain/category-retention `preservation_verdicts` as `not_applicable` or `satisfied` — NEVER penalize an explicitly requested category change in `preservation_verdicts`. Otherwise set `requested_category_change=false` and `candidate_matches_requested_category=\"not_applicable\"`.\n"
    "8. Multi-axis attributes (T07): Sleeve length (`sleeveless`, `short`, `three-quarter`, `long`) and pattern (`solid`, `printed`, `striped`, `floral`, `plaid`) are orthogonal axes; e.g., a printed long-sleeve garment satisfies BOTH `is printed` and `has long sleeves`.\n"
    "9. Entity binding (`entity_binding_status`): Mark `violated` ONLY when requested attributes are attached to the wrong object or region (e.g., swapped colors/parts). Otherwise mark `satisfied` (multi-part binding respected) or `not_applicable` (single-attribute or non-binding instruction).\n"
    "10. Escalation & confidence: Set `overall_confidence=\"high\"` and `needs_escalation=false` ONLY when every verdict is visually clear and `confidence=\"high\"`. If ANY detail is uncertain, borderline, occluded, or `confidence!=\"high\"`, set `needs_escalation=true`.\n"
    "11. Conciseness: Echo the exact `item_id` and `candidate_slot` strings. Keep every `brief_reason` and `brief_rationale` <= 15 words.\n"
    "12. Return ONLY JSON conforming strictly to the output schema."
)

# Byte-identical static prompt prefix for Tier-4 pragmatic human-like adjudication.
# Intentionally avoids forbidden blind-pack tokens.
STATIC_PRAGMATIC_PROMPT_PREFIX: str = (
    "You are a practical human Composed Image Retrieval (CIR) annotator evaluating whether a candidate image reasonably fulfills the user's intended visual edit.\n"
    "RULES:\n"
    "1. Do NOT call any tools, shell commands, web searches, or file operations; judge SOLELY from the attached images and the item input below.\n"
    "2. Attached images are labeled on top banners: 'REFERENCE IMAGE (REF)' is the reference image, and 'CANDIDATE <SLOT>' tiles/images identify candidate slots (A, B, ...). Match each candidate_slot strictly to its labeled banner.\n"
    "3. Evaluate ONLY the slots listed in `slots_to_evaluate`, returning one object in `candidates` per slot in that exact list.\n"
    "4. Check EACH clause in `clauses` independently by exact `clause_id` (`c0`, `c1`, ...), returning one verdict per clause in `clause_verdicts`.\n"
    "5. Check EACH preservation requirement in `preservation_prompts` independently by 0-based `requirement_idx` (`0`, `1`, ...), returning one verdict per requirement in `preservation_verdicts`.\n"
    "6. Condition statuses (`satisfied`, `violated`, `unknown`, `not_applicable`):\n"
    "   - `satisfied`: the candidate reasonably and clearly satisfies the core visual intent of the clause or preservation requirement (relative to REF when relational/comparative). Minor micro-details, normal catalog/SKU differences in unrequested cut, pose, framing, or lighting, or natural contextual inference should NOT block `satisfied`.\n"
    "   - `violated`: the candidate clearly fails, misses, or contradicts the requested visual edit or core preserved identity.\n"
    "   - `unknown`: use ONLY as a last resort when the central requested attribute is genuinely completely occluded, cropped out, or physically unobservable from a static image (e.g., asking about an unseen back side or an unobservable dynamic state). Do NOT return `unknown` for minor ambiguity or subjective wording when a reasonable human annotator would clearly lean `satisfied` or `violated`.\n"
    "   - `not_applicable`: condition does not apply to this query/slot.\n"
    "7. Requested category/domain change (T12): If the instruction explicitly requests changing the object/domain category (e.g., turning an item or color theme into Home Decor, pillow, lamp, dining room, or living room), set `requested_category_change=true`, judge `candidate_matches_requested_category` (`satisfied`, `violated`, or `unknown`), and mark domain/category-retention `preservation_verdicts` as `not_applicable` or `satisfied` — NEVER penalize an explicitly requested category change in `preservation_verdicts`. Otherwise set `requested_category_change=false` and `candidate_matches_requested_category=\"not_applicable\"`.\n"
    "8. Multi-axis attributes (T07): Sleeve length (`sleeveless`, `short`, `three-quarter`, `long`) and pattern (`solid`, `printed`, `striped`, `floral`, `plaid`) are orthogonal axes; e.g., a printed long-sleeve garment satisfies BOTH `is printed` and `has long sleeves`.\n"
    "9. Entity binding (`entity_binding_status`): Mark `violated` ONLY when requested attributes are attached to the wrong object or region (e.g., swapped colors/parts). Otherwise mark `satisfied` (multi-part binding respected) or `not_applicable` (single-attribute or non-binding instruction).\n"
    "10. Escalation & confidence: Set `overall_confidence=\"high\"` and `needs_escalation=false` (with `confidence=\"high\"` on resolved conditions) whenever your pragmatic verdict is clear; reserve `needs_escalation=true` / `unknown` strictly for genuinely unobservable cases.\n"
    "11. Conciseness: Echo the exact `item_id` and `candidate_slot` strings. Keep every `brief_reason` and `brief_rationale` <= 15 words.\n"
    "12. Return ONLY JSON conforming strictly to the output schema."
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_bold_font(size: int) -> PIL.ImageFont.ImageFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ):
        if Path(fp).is_file():
            try:
                return PIL.ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    return PIL.ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. Original High-Res Dataset Path Resolution & Zero-Leak Image Renderer
# ---------------------------------------------------------------------------


class OriginalImageResolver:
    """Resolve original high-res dataset images for EDIR, FashionIQ, and PinPoint with blind-pack fallback."""

    def __init__(self, pack_dir: Path = DEFAULT_PACK_DIR) -> None:
        self.pack_dir = Path(pack_dir)
        self.ed_te: Dict[str, Dict[str, Any]] = {}
        self.ed_corp: Dict[str, Path] = {}
        self.pp_te: Dict[str, Dict[str, Any]] = {}
        self.pp_corp: Dict[str, Path] = {}

        if (EDIR_SPLIT / "test.jsonl").is_file():
            self.ed_te = {str(r["query_id"]): r for r in _load_jsonl(EDIR_SPLIT / "test.jsonl")}
        if (EDIR_SPLIT / "corpus_full.jsonl").is_file():
            self.ed_corp = {
                str(r["image_id"]): (EDIR_DIR / r["image_rel"]) for r in _load_jsonl(EDIR_SPLIT / "corpus_full.jsonl")
            }
        if (PP_SPLIT / "test.jsonl").is_file():
            self.pp_te = {str(r["query_id"]): r for r in _load_jsonl(PP_SPLIT / "test.jsonl")}
        if (PP_SPLIT / "corpus_full.jsonl").is_file():
            self.pp_corp = {
                str(r["image_id"]): (PP_DIR / r["image_rel"]) for r in _load_jsonl(PP_SPLIT / "corpus_full.jsonl")
            }

    def resolve_image(
        self,
        *,
        dataset: str,
        query_id: str,
        image_id: str,
        is_ref: bool,
        blind_rel: str,
    ) -> Tuple[Path, str]:
        """Return `(image_path, source_kind)` where `source_kind` is `'original'` or `'blind_fallback'`."""
        ds = str(dataset).strip().lower()
        qid = str(query_id)
        iid = str(image_id)
        cand_paths: List[Path] = []

        if ds == "fashioniq":
            p = _fiq_img_path(iid)
            cand_paths.append(p)
            cand_paths.append(p.parent / f"{iid}.jpeg")
        elif ds == "edir":
            if is_ref and qid in self.ed_te and "ref_image_rel" in self.ed_te[qid]:
                cand_paths.append(EDIR_DIR / self.ed_te[qid]["ref_image_rel"])
            if iid in self.ed_corp:
                cand_paths.append(self.ed_corp[iid])
            cand_paths.append(EDIR_DIR / "imgs_mc" / iid)
        elif ds == "pinpoint":
            if is_ref and qid in self.pp_te and "ref_image_rel" in self.pp_te[qid]:
                cand_paths.append(PP_DIR / self.pp_te[qid]["ref_image_rel"])
            if iid in self.pp_corp:
                cand_paths.append(self.pp_corp[iid])

        for p in cand_paths:
            if p.is_file():
                return p, "original"

        fb = self.pack_dir / blind_rel
        if fb.is_file():
            return fb, "blind_fallback"
        raise FileNotFoundError(
            f"Missing both original ({ds}, qid={qid}, iid={iid}) and blind fallback ({fb})"
        )

    def audit_all_items(
        self,
        blind_items: Sequence[Dict[str, Any]],
        unblind_items: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Measure exact original high-res image resolution vs blind-pack fallback across all items."""
        n_items = len(blind_items)
        n_items_all_orig = 0
        ref_orig = ref_fb = 0
        cand_orig = cand_fb = 0
        missing: List[Dict[str, str]] = []
        by_ds: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"items": 0, "ref_orig": 0, "ref_fb": 0, "cand_orig": 0, "cand_fb": 0}
        )

        for b_it in blind_items:
            iid = b_it["item_id"]
            uk = unblind_items[iid]
            ds = uk["dataset"]
            qid = str(uk["query_id"])
            by_ds[ds]["items"] += 1
            all_orig = True

            try:
                _, rsrc = self.resolve_image(
                    dataset=ds,
                    query_id=qid,
                    image_id=str(uk["ref_id"]),
                    is_ref=True,
                    blind_rel=b_it["ref_image_rel"],
                )
                if rsrc == "original":
                    ref_orig += 1
                    by_ds[ds]["ref_orig"] += 1
                else:
                    ref_fb += 1
                    by_ds[ds]["ref_fb"] += 1
                    all_orig = False
            except FileNotFoundError as exc:
                all_orig = False
                missing.append({"item_id": iid, "kind": "ref", "error": str(exc)})

            slot_to_cid = uk["slot_to_candidate_id"]
            for c_entry in b_it["candidates"]:
                slot = c_entry["slot"]
                cid = str(slot_to_cid[slot])
                try:
                    _, csrc = self.resolve_image(
                        dataset=ds,
                        query_id=qid,
                        image_id=cid,
                        is_ref=False,
                        blind_rel=c_entry["image_rel"],
                    )
                    if csrc == "original":
                        cand_orig += 1
                        by_ds[ds]["cand_orig"] += 1
                    else:
                        cand_fb += 1
                        by_ds[ds]["cand_fb"] += 1
                        all_orig = False
                except FileNotFoundError as exc:
                    all_orig = False
                    missing.append({"item_id": iid, "kind": f"cand_{slot}", "error": str(exc)})

            if all_orig:
                n_items_all_orig += 1

        tot_imgs = ref_orig + ref_fb + cand_orig + cand_fb
        tot_orig = ref_orig + cand_orig
        return {
            "n_items": n_items,
            "n_items_100pct_original": n_items_all_orig,
            "ref_original": ref_orig,
            "ref_fallback": ref_fb,
            "cand_original": cand_orig,
            "cand_fallback": cand_fb,
            "total_images": tot_imgs,
            "total_original": tot_orig,
            "total_fallback": ref_fb + cand_fb,
            "original_resolution_rate": (tot_orig / tot_imgs) if tot_imgs else 0.0,
            "missing_count": len(missing),
            "missing_samples": missing[:10],
            "by_dataset": dict(sorted(by_ds.items())),
        }


def _draw_banner(canvas: PIL.Image.Image, width: int, banner_h: int, label_text: str, font_size: int = 18) -> None:
    draw = PIL.ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (width - 1, banner_h - 1)], fill=(31, 36, 45))
    font = _load_bold_font(font_size)
    bbox = draw.textbbox((0, 0), label_text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = max(4, (width - tw) // 2)
    ty = max(2, (banner_h - th) // 2 - bbox[1])
    draw.text((tx, ty), label_text, fill=(255, 255, 255), font=font)


def _save_clean_jpeg(img: PIL.Image.Image, dst: Path, quality: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    clean = PIL.Image.new("RGB", rgb.size)
    clean.paste(rgb)
    clean.save(dst, format="JPEG", quality=quality, optimize=True)


def _open_rgb_clean(src: Path) -> PIL.Image.Image:
    with PIL.Image.open(src) as raw:
        transposed = PIL.ImageOps.exif_transpose(raw)
        return transposed.convert("RGB")


def _render_labeled_single_image(
    src: Path,
    dst: Path,
    label_text: str,
    *,
    max_side: int,
    quality: int,
    banner_h: int = 36,
    min_width: int = 320,
    max_upscale: float = 2.0,
) -> Tuple[int, int]:
    """Render an EXIF-stripped aspect-preserving labeled JPEG with zero cropping."""
    rgb = _open_rgb_clean(src)
    w, h = rgb.size
    m = max(w, h, 1)
    scale = min(max_side / float(m), max_upscale)
    new_w = max(1, min(max_side, int(round(w * scale))))
    new_h = max(1, min(max_side, int(round(h * scale))))
    if (new_w, new_h) != (w, h):
        rgb = rgb.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)

    canvas_w = max(new_w, min_width)
    canvas_h = banner_h + new_h
    canvas = PIL.Image.new("RGB", (canvas_w, canvas_h), (234, 234, 234))
    _draw_banner(canvas, canvas_w, banner_h, label_text, font_size=17)
    canvas.paste(rgb, ((canvas_w - new_w) // 2, banner_h))
    _save_clean_jpeg(canvas, dst, quality=quality)
    return canvas.size


def _render_candidate_tile(
    src: Path,
    slot: str,
    *,
    tile_img_size: int,
    banner_h: int = 36,
    max_upscale: float = 2.5,
) -> PIL.Image.Image:
    """Render one padded `tile_img_size x (banner_h + tile_img_size)` candidate tile."""
    rgb = _open_rgb_clean(src)
    w, h = rgb.size
    scale = min(tile_img_size / float(max(w, 1)), tile_img_size / float(max(h, 1)), max_upscale)
    new_w = max(1, min(tile_img_size, int(round(w * scale))))
    new_h = max(1, min(tile_img_size, int(round(h * scale))))
    if (new_w, new_h) != (w, h):
        rgb = rgb.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)

    tile = PIL.Image.new("RGB", (tile_img_size, banner_h + tile_img_size), (234, 234, 234))
    _draw_banner(tile, tile_img_size, banner_h, f"CANDIDATE {slot}", font_size=18)
    px = (tile_img_size - new_w) // 2
    py = banner_h + (tile_img_size - new_h) // 2
    tile.paste(rgb, (px, py))
    return tile


def _render_tile_grid(
    tile_entries: Sequence[Tuple[str, Path]],
    dst: Path,
    *,
    cols: int,
    tile_img_size: int,
    quality: int,
    banner_h: int = 36,
    gap: int = 6,
) -> Tuple[int, int]:
    """Compose labeled candidate tiles into a crisp `cols x rows` JPEG grid."""
    n = len(tile_entries)
    rows = max(1, math.ceil(n / cols))
    tile_w = tile_img_size
    tile_h = banner_h + tile_img_size
    canvas_w = cols * tile_w + (cols + 1) * gap
    canvas_h = rows * tile_h + (rows + 1) * gap
    canvas = PIL.Image.new("RGB", (canvas_w, canvas_h), (184, 184, 184))

    for idx, (slot, src) in enumerate(tile_entries):
        r = idx // cols
        c = idx % cols
        tile = _render_candidate_tile(src, slot, tile_img_size=tile_img_size, banner_h=banner_h)
        ox = gap + c * (tile_w + gap)
        oy = gap + r * (tile_h + gap)
        canvas.paste(tile, (ox, oy))

    _save_clean_jpeg(canvas, dst, quality=quality)
    return canvas.size


def _chunk_list(seq: Sequence[Any], size: int) -> List[List[Any]]:
    return [list(seq[i : i + size]) for i in range(0, len(seq), size)]


def render_item_images_for_judge(
    blind_item: Dict[str, Any],
    unblind_meta: Dict[str, Any],
    resolver: OriginalImageResolver,
    *,
    mode: str = "grid",
    target_slots: Optional[Sequence[str]] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render zero-leak EXIF-stripped judge images (`mode='grid'`, `'focused'`, or `'tier3_zoom'`)."""
    if mode not in ("grid", "focused", "tier3_zoom"):
        raise ValueError(f"Unsupported render mode={mode!r}; expected 'grid', 'focused', or 'tier3_zoom'")

    item_id = blind_item["item_id"]
    if out_dir is None:
        item_dir = Path(f"/tmp/codex_vlm_imgs_{os.getpid()}") / item_id
    else:
        item_dir = Path(out_dir)
    item_dir.mkdir(parents=True, exist_ok=True)

    ds = unblind_meta["dataset"]
    qid = str(unblind_meta["query_id"])
    slot_to_cid = unblind_meta["slot_to_candidate_id"]
    cand_rel_by_slot = {c["slot"]: c["image_rel"] for c in blind_item["candidates"]}
    all_slots = [c["slot"] for c in blind_item["candidates"]]

    if target_slots is None:
        chosen_slots = list(all_slots)
    else:
        chosen_set = {str(s).upper() for s in target_slots}
        chosen_slots = [s for s in all_slots if s in chosen_set]
        if not chosen_slots:
            raise ValueError(f"No valid target_slots={target_slots!r} for item_id={item_id}")

    ref_src, ref_kind = resolver.resolve_image(
        dataset=ds,
        query_id=qid,
        image_id=str(unblind_meta["ref_id"]),
        is_ref=True,
        blind_rel=blind_item["ref_image_rel"],
    )
    cand_sources: List[Tuple[str, Path, str]] = []
    for slot in chosen_slots:
        csrc, ckind = resolver.resolve_image(
            dataset=ds,
            query_id=qid,
            image_id=str(slot_to_cid[slot]),
            is_ref=False,
            blind_rel=cand_rel_by_slot[slot],
        )
        cand_sources.append((slot, csrc, ckind))

    ref_max = 768 if mode == "tier3_zoom" else (640 if mode == "focused" else 512)
    ref_q = 95 if mode == "tier3_zoom" else (94 if mode == "focused" else 92)
    ref_out = item_dir / "IMG_0_REF.jpg"
    ref_size = _render_labeled_single_image(
        ref_src, ref_out, "REFERENCE IMAGE (REF)", max_side=ref_max, quality=ref_q
    )

    cand_outputs: List[Path] = []
    cand_sizes: Dict[str, Tuple[int, int]] = {}
    if mode == "grid":
        chunks = _chunk_list([(s, p) for s, p, _ in cand_sources], 6)
        for g_idx, chunk in enumerate(chunks, start=1):
            fname = (
                f"IMG_{g_idx}_CAND_{chunk[0][0]}.jpg"
                if len(chunk) == 1
                else f"IMG_{g_idx}_CANDS_{chunk[0][0]}_{chunk[-1][0]}.jpg"
            )
            dst = item_dir / fname
            sz = _render_tile_grid(chunk, dst, cols=2, tile_img_size=448, quality=92)
            cand_outputs.append(dst)
            cand_sizes[dst.name] = sz
    else:
        if len(cand_sources) <= 4:
            cand_max = 640 if mode == "tier3_zoom" else 512
            for slot, p, _ in cand_sources:
                dst = item_dir / f"IMG_CAND_{slot}.jpg"
                sz = _render_labeled_single_image(
                    p, dst, f"CANDIDATE {slot}", max_side=cand_max, quality=94
                )
                cand_outputs.append(dst)
                cand_sizes[dst.name] = sz
        else:
            per_grid = 4 if len(cand_sources) <= 16 else max(6, math.ceil(len(cand_sources) / 4))
            chunks = _chunk_list([(s, p) for s, p, _ in cand_sources], per_grid)
            for g_idx, chunk in enumerate(chunks, start=1):
                fname = (
                    f"IMG_{g_idx}_CAND_{chunk[0][0]}.jpg"
                    if len(chunk) == 1
                    else f"IMG_{g_idx}_CANDS_{chunk[0][0]}_{chunk[-1][0]}.jpg"
                )
                dst = item_dir / fname
                sz = _render_tile_grid(chunk, dst, cols=2, tile_img_size=512, quality=94)
                cand_outputs.append(dst)
                cand_sizes[dst.name] = sz

    image_paths = [ref_out, *cand_outputs]
    return {
        "item_id": item_id,
        "mode": mode,
        "item_dir": item_dir,
        "ref_image": ref_out,
        "candidate_images": cand_outputs,
        "image_paths": image_paths,
        "slots_covered": chosen_slots,
        "ref_size": ref_size,
        "candidate_sizes": cand_sizes,
        "resolution_sources": {
            "ref": ref_kind,
            "candidates": {s: k for s, _, k in cand_sources},
        },
    }


@contextlib.contextmanager
def rendered_item_images(
    blind_item: Dict[str, Any],
    unblind_meta: Dict[str, Any],
    resolver: OriginalImageResolver,
    *,
    mode: str = "grid",
    target_slots: Optional[Sequence[str]] = None,
    tmp_root: Optional[Path] = None,
) -> Iterator[Dict[str, Any]]:
    """Render judge images into `/tmp/codex_vlm_imgs_<pid>/<item_id>/` and clean up in `finally:`."""
    base = Path(tmp_root) if tmp_root is not None else Path(f"/tmp/codex_vlm_imgs_{os.getpid()}")
    item_dir = base / blind_item["item_id"]
    try:
        info = render_item_images_for_judge(
            blind_item,
            unblind_meta,
            resolver,
            mode=mode,
            target_slots=target_slots,
            out_dir=item_dir,
        )
        yield info
    finally:
        shutil.rmtree(item_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. Prompt Construction, Strict Response Validation & Codex Event Parsing
# ---------------------------------------------------------------------------


def build_judge_prompt(
    blind_item: Dict[str, Any],
    target_slots: Sequence[str],
    *,
    prompt_prefix: str = STATIC_JUDGE_PROMPT_PREFIX,
) -> str:
    """Build blind judge prompt with byte-identical static prefix followed by item payload."""
    pres_list = [
        {"requirement_idx": i, "text": txt}
        for i, txt in enumerate(blind_item.get("preservation_prompts", []))
    ]
    payload = {
        "item_id": blind_item["item_id"],
        "prompt_text": blind_item["prompt_text"],
        "clauses": blind_item["clauses"],
        "preservation_prompts": pres_list,
        "slots_to_evaluate": list(target_slots),
    }
    return f"{prompt_prefix}\n\n--- ITEM INPUT ---\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n"


def validate_judge_response(
    raw_obj: Any,
    *,
    expected_item_id: str,
    expected_slots: Sequence[str],
    expected_clause_ids: Sequence[str],
    n_preservation_prompts: int,
) -> Dict[str, Any]:
    """Strictly validate Codex JSON response against schema, exact IDs, slots, clauses, and req indices."""
    if not isinstance(raw_obj, dict):
        raise ValueError("Judge response must be a JSON object")

    allowed_top = {"item_id", "requested_category_change", "candidates"}
    if set(raw_obj.keys()) != allowed_top:
        raise ValueError(f"Unexpected top-level keys={sorted(raw_obj.keys())}; expected={sorted(allowed_top)}")

    if str(raw_obj["item_id"]).strip() != expected_item_id:
        raise ValueError(f"Mismatched item_id={raw_obj['item_id']!r}; expected={expected_item_id!r}")
    if not isinstance(raw_obj["requested_category_change"], bool):
        raise ValueError("requested_category_change must be boolean")

    cands = raw_obj["candidates"]
    if not isinstance(cands, list):
        raise ValueError("candidates must be a list")

    exp_slot_list = [str(s).strip().upper() for s in expected_slots]
    seen_slots: List[str] = []
    exp_clause_set = set(expected_clause_ids)
    exp_pres_set = set(range(n_preservation_prompts))
    req_cand_keys = set(CODEX_RESPONSE_SCHEMA["properties"]["candidates"]["items"]["required"])

    norm_cands: List[Dict[str, Any]] = []
    for c in cands:
        if not isinstance(c, dict) or set(c.keys()) != req_cand_keys:
            raise ValueError(f"Candidate entry has invalid keys: {list(c.keys()) if isinstance(c, dict) else type(c)}")
        slot = str(c["candidate_slot"]).strip().upper()
        if slot in seen_slots:
            raise ValueError(f"Duplicate candidate_slot={slot!r}")
        seen_slots.append(slot)

        for field_st in ("entity_binding_status", "candidate_matches_requested_category"):
            if c[field_st] not in VALID_STATUSES:
                raise ValueError(f"Invalid {field_st}={c[field_st]!r} for slot={slot}")
        for field_cf in ("entity_binding_confidence", "overall_confidence"):
            if c[field_cf] not in VALID_CONFIDENCES:
                raise ValueError(f"Invalid {field_cf}={c[field_cf]!r} for slot={slot}")
        if not isinstance(c["needs_escalation"], bool):
            raise ValueError(f"needs_escalation must be bool for slot={slot}")
        if not isinstance(c["brief_rationale"], str):
            raise ValueError(f"brief_rationale must be string for slot={slot}")

        cl_verdicts = c["clause_verdicts"]
        if not isinstance(cl_verdicts, list):
            raise ValueError(f"clause_verdicts must be list for slot={slot}")
        seen_cids: List[str] = []
        norm_cl: List[Dict[str, str]] = []
        for cv in cl_verdicts:
            if not isinstance(cv, dict) or set(cv.keys()) != {"clause_id", "status", "confidence", "brief_reason"}:
                raise ValueError(f"Invalid clause_verdict keys for slot={slot}: {cv!r}")
            cid = str(cv["clause_id"]).strip()
            if cid in seen_cids:
                raise ValueError(f"Duplicate clause_id={cid!r} for slot={slot}")
            seen_cids.append(cid)
            if cv["status"] not in VALID_STATUSES or cv["confidence"] not in VALID_CONFIDENCES:
                raise ValueError(f"Invalid clause verdict status/confidence for ({slot}, {cid}): {cv!r}")
            norm_cl.append(
                {
                    "clause_id": cid,
                    "status": cv["status"],
                    "confidence": cv["confidence"],
                    "brief_reason": str(cv["brief_reason"]),
                }
            )
        if set(seen_cids) != exp_clause_set:
            raise ValueError(
                f"Clause set mismatch for slot={slot}: got={sorted(seen_cids)} expected={sorted(exp_clause_set)}"
            )

        pr_verdicts = c["preservation_verdicts"]
        if not isinstance(pr_verdicts, list):
            raise ValueError(f"preservation_verdicts must be list for slot={slot}")
        seen_pidx: List[int] = []
        norm_pr: List[Dict[str, Any]] = []
        for pv in pr_verdicts:
            if not isinstance(pv, dict) or set(pv.keys()) != {"requirement_idx", "status", "confidence", "brief_reason"}:
                raise ValueError(f"Invalid preservation_verdict keys for slot={slot}: {pv!r}")
            ridx = pv["requirement_idx"]
            if not isinstance(ridx, int) or isinstance(ridx, bool):
                raise ValueError(f"requirement_idx must be integer for slot={slot}: {ridx!r}")
            if ridx in seen_pidx:
                raise ValueError(f"Duplicate requirement_idx={ridx} for slot={slot}")
            seen_pidx.append(ridx)
            if pv["status"] not in VALID_STATUSES or pv["confidence"] not in VALID_CONFIDENCES:
                raise ValueError(f"Invalid preservation verdict for ({slot}, {ridx}): {pv!r}")
            norm_pr.append(
                {
                    "requirement_idx": ridx,
                    "status": pv["status"],
                    "confidence": pv["confidence"],
                    "brief_reason": str(pv["brief_reason"]),
                }
            )
        if set(seen_pidx) != exp_pres_set:
            raise ValueError(
                f"Preservation index mismatch for slot={slot}: got={sorted(seen_pidx)} expected={sorted(exp_pres_set)}"
            )

        norm_cands.append(
            {
                "candidate_slot": slot,
                "clause_verdicts": norm_cl,
                "preservation_verdicts": sorted(norm_pr, key=lambda x: x["requirement_idx"]),
                "entity_binding_status": c["entity_binding_status"],
                "entity_binding_confidence": c["entity_binding_confidence"],
                "candidate_matches_requested_category": c["candidate_matches_requested_category"],
                "overall_confidence": c["overall_confidence"],
                "needs_escalation": c["needs_escalation"],
                "brief_rationale": str(c["brief_rationale"]),
            }
        )

    if set(seen_slots) != set(exp_slot_list):
        raise ValueError(f"Candidate slot mismatch: got={sorted(seen_slots)} expected={sorted(exp_slot_list)}")

    order_map = {s: i for i, s in enumerate(exp_slot_list)}
    norm_cands.sort(key=lambda x: order_map[x["candidate_slot"]])
    return {
        "item_id": expected_item_id,
        "requested_category_change": raw_obj["requested_category_change"],
        "candidates": norm_cands,
    }


def detect_quota_error(text: str, *, allow_bare_429: bool = False) -> bool:
    """Detect Codex rate/usage/quota limit strings cleanly without false-matching random numbers."""
    if not text:
        return False
    if _QUOTA_ERROR_RX.search(text):
        return True
    if allow_bare_429 and _QUOTA_HTTP_429_RX.search(text):
        return True
    return False


def parse_codex_json_events(stdout_text: str) -> Dict[str, Any]:
    """Parse `codex exec --json` JSONL events for token usage, tool call count, and errors."""
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    reasoning_output_tokens = 0
    total_tokens = 0
    saw_usage = False
    tool_ids: set = set()
    tool_events_no_id = 0
    tool_types_seen: List[str] = []
    errors: List[str] = []
    last_agent_message: Optional[str] = None
    non_json_lines: List[str] = []

    for line in (stdout_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            non_json_lines.append(s)
            continue
        if not isinstance(ev, dict):
            continue

        ev_type = str(ev.get("type", ""))
        usage = ev.get("usage")
        if not isinstance(usage, dict):
            usage = ev.get("token_usage")
        if isinstance(usage, dict):
            saw_usage = True
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            cached_input_tokens += int(usage.get("cached_input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            reasoning_output_tokens += int(usage.get("reasoning_output_tokens", 0) or 0)
            total_tokens += int(usage.get("total_tokens", 0) or 0)

        item = ev.get("item")
        if isinstance(item, dict):
            itype = str(item.get("type", "") or item.get("item_type", ""))
            if itype == "agent_message" and isinstance(item.get("text"), str):
                last_agent_message = item["text"]
            elif itype and itype not in NON_TOOL_ITEM_TYPES:
                is_tool = (itype in TOOL_ITEM_TYPES) or ("tool" in itype) or ("command" in itype) or ("search" in itype)
                if is_tool:
                    iid = item.get("id") or item.get("call_id")
                    if iid:
                        if iid not in tool_ids:
                            tool_ids.add(iid)
                            tool_types_seen.append(itype)
                    elif ev_type in ("item.completed", "item.started"):
                        tool_events_no_id += 1
                        tool_types_seen.append(itype)

        if ev_type in ("turn.failed", "error"):
            err = ev.get("error")
            if isinstance(err, dict):
                errors.append(json.dumps(err, ensure_ascii=False))
            elif err is not None:
                errors.append(str(err))
            elif ev.get("message"):
                errors.append(str(ev["message"]))

    n_tool_calls = len(tool_ids) + tool_events_no_id
    return {
        "saw_usage": saw_usage,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_output_tokens,
        "total_tokens": total_tokens if total_tokens > 0 else (input_tokens + output_tokens),
        "n_tool_calls": n_tool_calls,
        "tool_types_seen": tool_types_seen,
        "errors": errors,
        "last_agent_message": last_agent_message,
        "non_json_lines": non_json_lines,
    }


# ---------------------------------------------------------------------------
# 3. Wave Ordering, 10% Calibration Audit & Escalation Logic
# ---------------------------------------------------------------------------


def assign_wave(unblind_meta: Dict[str, Any]) -> str:
    """Assign exact priority wave using internal unblind metadata (never exposed to judge)."""
    tags = set(unblind_meta.get("suite_tags", []))
    if "E08_V04" in tags:
        return "wave1_e08_v04"
    if "E09_F26" in tags:
        return "wave2_e09_f26"
    if "E18_V08" in tags:
        return "wave3_e18_v08"
    if "V05" in tags:
        return "wave4_v05"
    if "E15" in tags:
        return "wave5_e15"
    raise ValueError(f"Item {unblind_meta.get('item_id')} has no recognized wave in suite_tags={tags}")


def build_wave_schedule(
    blind_items: Sequence[Dict[str, Any]],
    unblind_items: Dict[str, Any],
    *,
    waves: Sequence[str] = WAVE_ORDER,
    pilot: Optional[int] = None,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Build priority-ordered list of `(wave_name, [blind_items])`, with optional balanced `--pilot N`."""
    for w in waves:
        if w not in WAVE_ORDER:
            raise ValueError(f"Unknown wave={w!r}; valid={WAVE_ORDER}")

    by_wave: Dict[str, List[Dict[str, Any]]] = {w: [] for w in waves}
    for b_it in sorted(blind_items, key=lambda x: x["item_id"]):
        w = assign_wave(unblind_items[b_it["item_id"]])
        if w in by_wave:
            by_wave[w].append(b_it)

    if pilot is not None:
        if pilot <= 0:
            return [(w, []) for w in waves]
        selected: Dict[str, List[Dict[str, Any]]] = {w: [] for w in waves}
        idx_by_w = {w: 0 for w in waves}
        picked = 0
        while picked < pilot:
            progressed = False
            for w in waves:
                if picked >= pilot:
                    break
                i = idx_by_w[w]
                if i < len(by_wave[w]):
                    selected[w].append(by_wave[w][i])
                    idx_by_w[w] = i + 1
                    picked += 1
                    progressed = True
            if not progressed:
                break
        return [(w, selected[w]) for w in waves if selected[w]]

    return [(w, by_wave[w]) for w in waves]


def compute_calibration_audit_payload(
    unblind_items: Dict[str, Any],
    *,
    audit_rate: float = 0.10,
    seed: int = CALIBRATION_AUDIT_SEED,
) -> Dict[str, Any]:
    """Deterministically select stratified `audit_rate` (~10% = 82) items across all 5 waves."""
    by_wave: Dict[str, List[str]] = {w: [] for w in WAVE_ORDER}
    for iid, meta in sorted(unblind_items.items()):
        by_wave[assign_wave(meta)].append(iid)

    n_total = len(unblind_items)
    target_total = max(0, min(n_total, int(round(float(audit_rate) * n_total))))
    rng = random.Random(seed)

    exact_shares = {w: (len(by_wave[w]) * target_total / max(n_total, 1)) for w in WAVE_ORDER}
    alloc = {w: min(len(by_wave[w]), int(math.floor(exact_shares[w]))) for w in WAVE_ORDER}
    rem = target_total - sum(alloc.values())
    if rem > 0:
        ranked_rems = sorted(
            WAVE_ORDER,
            key=lambda w: (-(exact_shares[w] - alloc[w]), WAVE_ORDER.index(w)),
        )
        for w in ranked_rems:
            if rem <= 0:
                break
            if alloc[w] < len(by_wave[w]):
                alloc[w] += 1
                rem -= 1

    picked_by_wave: Dict[str, List[str]] = {}
    all_picked: List[str] = []
    for w in WAVE_ORDER:
        pool = list(by_wave[w])
        rng.shuffle(pool)
        chosen = sorted(pool[: alloc[w]])
        picked_by_wave[w] = chosen
        all_picked.extend(chosen)

    all_picked.sort()
    return {
        "schema_version": "calibration_audit_ids_v3",
        "seed": seed,
        "audit_rate": float(audit_rate),
        "n_total_items": n_total,
        "n_audit_items": len(all_picked),
        "counts_by_wave": {w: len(picked_by_wave[w]) for w in WAVE_ORDER},
        "wave_totals": {w: len(by_wave[w]) for w in WAVE_ORDER},
        "item_ids": all_picked,
        "by_wave": picked_by_wave,
    }


def load_or_create_calibration_audit_ids(
    out_dir: Path,
    unblind_items: Dict[str, Any],
    *,
    audit_rate: float = 0.10,
    seed: int = CALIBRATION_AUDIT_SEED,
) -> Dict[str, Any]:
    path = Path(out_dir) / "calibration_audit_ids.json"
    expected = compute_calibration_audit_payload(unblind_items, audit_rate=audit_rate, seed=seed)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if (
            abs(float(existing.get("audit_rate", -1.0)) - float(audit_rate)) < 1e-9
            and int(existing.get("seed", -1)) == int(seed)
            and int(existing.get("n_total_items", -1)) == len(unblind_items)
        ):
            return existing
    write_json_atomic(path, expected)
    return expected


def _slot_uncertainty_reasons(cand_verdict: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    if cand_verdict["needs_escalation"]:
        reasons.append("needs_escalation")
    if cand_verdict["overall_confidence"] != "high":
        reasons.append(f"overall_confidence={cand_verdict['overall_confidence']}")
    for cv in cand_verdict["clause_verdicts"]:
        if cv["status"] == "unknown":
            reasons.append(f"{cv['clause_id']}_unknown")
        elif cv["confidence"] != "high":
            reasons.append(f"{cv['clause_id']}_conf={cv['confidence']}")
    for pv in cand_verdict["preservation_verdicts"]:
        if pv["status"] == "unknown":
            reasons.append(f"pres_{pv['requirement_idx']}_unknown")
        elif pv["confidence"] != "high":
            reasons.append(f"pres_{pv['requirement_idx']}_conf={pv['confidence']}")
    if cand_verdict["entity_binding_status"] == "unknown":
        reasons.append("entity_binding_unknown")
    elif cand_verdict["entity_binding_confidence"] != "high":
        reasons.append(f"entity_binding_conf={cand_verdict['entity_binding_confidence']}")
    return reasons


def select_slots_for_tier2(
    tier1_verdict: Dict[str, Any],
    calibration_audit_ids: set,
    *,
    audit_seed: int = CALIBRATION_AUDIT_SEED,
) -> Dict[str, Any]:
    """Determine exact candidate slots to escalate to Tier 2 (`Sol 6.1 high`)."""
    item_id = tier1_verdict["item_id"]
    cands = tier1_verdict["candidates"]
    all_slots = [c["candidate_slot"] for c in cands]

    uncertain_reasons: Dict[str, List[str]] = {}
    for c in cands:
        rs = _slot_uncertainty_reasons(c)
        if rs:
            uncertain_reasons[c["candidate_slot"]] = rs

    is_audit_item = item_id in calibration_audit_ids
    audit_slots: set = set()
    if is_audit_item:
        if len(all_slots) <= 4:
            audit_slots = set(all_slots)
        else:
            det_rng = random.Random(f"{audit_seed}:{item_id}")
            audit_slots = set(det_rng.sample(all_slots, 4))

    reasons_by_slot: Dict[str, List[str]] = {}
    target_slots: List[str] = []
    for slot in all_slots:
        rs: List[str] = []
        if slot in uncertain_reasons:
            rs.extend(uncertain_reasons[slot])
        if slot in audit_slots:
            rs.append("calibration_audit_10pct")
        if rs:
            target_slots.append(slot)
            reasons_by_slot[slot] = rs

    return {
        "target_slots": target_slots,
        "reasons_by_slot": reasons_by_slot,
        "uncertain_slots": [s for s in all_slots if s in uncertain_reasons],
        "audit_slots": [s for s in all_slots if s in audit_slots],
        "is_calibration_audit_item": is_audit_item,
    }


def _verdict_to_v3_slot_record(
    *,
    item_id: str,
    cand_verdict: Dict[str, Any],
    requested_category_change: bool,
    preservation_prompts: Sequence[str],
    judge_model: str,
    judge_tier: str,
    blind_slot_to_cid: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    slot = cand_verdict["candidate_slot"]
    cl_status = {
        cv["clause_id"]: {"status": cv["status"], "reason": cv["brief_reason"]}
        for cv in cand_verdict["clause_verdicts"]
    }
    pr_status = [
        {
            "requirement": (
                preservation_prompts[pv["requirement_idx"]]
                if 0 <= pv["requirement_idx"] < len(preservation_prompts)
                else f"preserve_req_{pv['requirement_idx']}"
            ),
            "status": pv["status"],
            "reason": pv["brief_reason"],
        }
        for pv in sorted(cand_verdict["preservation_verdicts"], key=lambda x: x["requirement_idx"])
    ]
    eb = {
        "status": cand_verdict["entity_binding_status"],
        "notes": cand_verdict["brief_rationale"],
    }
    cat_field = {
        "requested_category_change": bool(requested_category_change),
        "candidate_matches_requested_category": cand_verdict["candidate_matches_requested_category"],
        "candidate_category": None,
        "notes": "",
    }
    joint_st = compute_joint_status(cl_status, pr_status, eb)
    rec = {
        "item_id": item_id,
        "candidate_slot": slot,
        "clause_status": cl_status,
        "preservation_status": pr_status,
        "entity_binding": eb,
        "category_field": cat_field,
        "joint_status": joint_st,
        "status": "resolved",
        "label_source": PROXY_LABEL_SOURCE,
        "label_version": V3_PROTOCOL_VERSION,
        "provenance": f"{judge_tier}:{judge_model}",
        "rater_id": judge_model,
        "confidence": cand_verdict["overall_confidence"],
        "needs_escalation": bool(cand_verdict["needs_escalation"]),
        "judge_tier": judge_tier,
        "brief_rationale": cand_verdict["brief_rationale"],
        "adjudication_status": "proxy_vlm_judge",
        "notes": "",
    }
    if blind_slot_to_cid and slot in blind_slot_to_cid:
        rec["candidate_id"] = blind_slot_to_cid[slot]
    return rec


def classify_tier3_human_escalation(
    tier1_cand: Dict[str, Any],
    tier2_cand: Optional[Dict[str, Any]],
    *,
    tier1_joint: str,
    tier2_joint: Optional[str],
    tier2_skipped: bool = False,
) -> Optional[Dict[str, Any]]:
    """Apply exact Tier-2 -> Tier-3 Human Escalation rule (`HIGH` vs `MEDIUM`)."""
    if tier2_cand is not None:
        sol_uncertain = _slot_uncertainty_reasons(tier2_cand)
        disagreed = (tier2_joint is not None) and (tier1_joint != tier2_joint)
        if sol_uncertain:
            reasons = list(sol_uncertain)
            if disagreed:
                reasons.append(f"terra_vs_sol_disagreement:{tier1_joint}_vs_{tier2_joint}")
            return {
                "priority": "HIGH",
                "reasons": reasons,
                "disagreed_with_tier1": disagreed,
            }
        if disagreed:
            return {
                "priority": "MEDIUM",
                "reasons": [f"terra_vs_sol_disagreement:{tier1_joint}_vs_{tier2_joint}"],
                "disagreed_with_tier1": True,
            }
        return None

    if tier2_skipped:
        t1_uncertain = _slot_uncertainty_reasons(tier1_cand)
        if t1_uncertain:
            return {
                "priority": "HIGH",
                "reasons": ["tier2_skipped", *t1_uncertain],
                "disagreed_with_tier1": False,
            }
    return None


# ---------------------------------------------------------------------------
# 4. Codex Subprocess Invocation, Circuit Breaker & Resumable Pipeline
# ---------------------------------------------------------------------------


class QuotaCircuitBreaker:
    """Thread-safe consecutive quota-error tracker with cancellable backoff & exit code 42."""

    def __init__(
        self,
        max_consecutive_quota_errors: int = 3,
        backoff_schedule: Sequence[float] = (30.0, 90.0),
    ) -> None:
        self.max_consecutive = int(max_consecutive_quota_errors)
        self.backoff_schedule = tuple(float(x) for x in backoff_schedule)
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self.consecutive_errors = 0
        self.total_quota_errors = 0
        self.last_quota_message = ""
        self.tripped = False

    def record_success(self) -> None:
        with self._lock:
            self.consecutive_errors = 0

    def record_quota_error(self, message: str) -> Tuple[bool, int]:
        """Record a quota error and return `(should_stop, current_consecutive_count)`."""
        with self._lock:
            self.consecutive_errors += 1
            self.total_quota_errors += 1
            self.last_quota_message = message[:500]
            if self.consecutive_errors >= self.max_consecutive:
                self.tripped = True
                self.stop_event.set()
            return self.tripped, self.consecutive_errors

    def wait_backoff(self, retry_idx: int) -> bool:
        """Sleep for backoff unless `stop_event` is set. Returns True if aborted early."""
        if self.stop_event.is_set():
            return True
        delay = self.backoff_schedule[min(retry_idx, len(self.backoff_schedule) - 1)] if self.backoff_schedule else 0.0
        if delay <= 0:
            return self.stop_event.is_set()
        return self.stop_event.wait(timeout=delay)


def build_codex_exec_command(
    *,
    model_slug: str,
    reasoning_effort: str,
    empty_cwd: Path,
    schema_path: Path,
    out_json_path: Path,
    image_paths: Sequence[Path],
) -> List[str]:
    """Construct exact `codex exec` command matching the verified codex-cli 0.170.0 contract."""
    return [
        "codex",
        "exec",
        "-m",
        model_slug,
        "-c",
        f'model_reasoning_effort="{reasoning_effort}"',
        "-c",
        "mcp_servers={}",
        "-C",
        str(empty_cwd),
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-rules",
        "-s",
        "read-only",
        "--json",
        "--output-schema",
        str(schema_path),
        "-o",
        str(out_json_path),
        "-i",
        *[str(p) for p in image_paths],
        "-",
    ]


def invoke_codex_judge_once(
    *,
    blind_item: Dict[str, Any],
    unblind_meta: Dict[str, Any],
    resolver: OriginalImageResolver,
    mode: str,
    target_slots: Sequence[str],
    model_slug: str,
    reasoning_effort: str,
    schema_path: Path,
    empty_cwd: Path,
    tmp_root: Path,
    timeout_sec: int,
    breaker: QuotaCircuitBreaker,
    prompt_prefix: str = STATIC_JUDGE_PROMPT_PREFIX,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    max_transient_retries: int = 1,
) -> Dict[str, Any]:
    """Render images into isolated temp dir, run `codex exec` with retries, validate, and clean up."""
    item_id = blind_item["item_id"]
    clause_ids = [c["clause_id"] for c in blind_item["clauses"]]
    n_pres = len(blind_item.get("preservation_prompts", []))
    prompt_text = build_judge_prompt(blind_item, target_slots, prompt_prefix=prompt_prefix)

    with rendered_item_images(
        blind_item,
        unblind_meta,
        resolver,
        mode=mode,
        target_slots=target_slots,
        tmp_root=tmp_root,
    ) as img_info:
        out_json_path = img_info["item_dir"] / "codex_out.json"
        cmd = build_codex_exec_command(
            model_slug=model_slug,
            reasoning_effort=reasoning_effort,
            empty_cwd=empty_cwd,
            schema_path=schema_path,
            out_json_path=out_json_path,
            image_paths=img_info["image_paths"],
        )

        transient_attempt = 0
        quota_retry_idx = 0
        while True:
            if breaker.stop_event.is_set():
                return {"status": "aborted_quota", "item_id": item_id}

            if out_json_path.exists():
                out_json_path.unlink()

            t0 = time.monotonic()
            try:
                proc = runner(
                    cmd,
                    input=prompt_text,
                    text=True,
                    capture_output=True,
                    timeout=timeout_sec,
                    encoding="utf-8",
                    errors="replace",
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = round(time.monotonic() - t0, 3)
                if transient_attempt < max_transient_retries and not breaker.stop_event.is_set():
                    transient_attempt += 1
                    continue
                return {
                    "status": "error",
                    "error_kind": "timeout",
                    "item_id": item_id,
                    "elapsed_sec": elapsed,
                    "message": f"Timeout after {timeout_sec}s: {exc}",
                }

            elapsed = round(time.monotonic() - t0, 3)
            ev_stats = parse_codex_json_events(proc.stdout or "")
            err_blob = "\n".join(
                [proc.stderr or "", *ev_stats["errors"], *ev_stats["non_json_lines"]]
            )
            quota_hit = detect_quota_error(err_blob, allow_bare_429=(proc.returncode != 0)) or (
                proc.returncode != 0 and detect_quota_error(proc.stdout or "", allow_bare_429=False)
            )

            if quota_hit:
                tripped, n_consec = breaker.record_quota_error(err_blob or proc.stdout or f"rc={proc.returncode}")
                if tripped or quota_retry_idx >= len(breaker.backoff_schedule):
                    if not tripped:
                        breaker.tripped = True
                        breaker.stop_event.set()
                    return {
                        "status": "quota_limit",
                        "item_id": item_id,
                        "consecutive_quota_errors": n_consec,
                        "message": (err_blob or f"codex rc={proc.returncode}")[:400],
                    }
                aborted = breaker.wait_backoff(quota_retry_idx)
                quota_retry_idx += 1
                if aborted:
                    return {"status": "aborted_quota", "item_id": item_id}
                continue

            if proc.returncode != 0:
                if transient_attempt < max_transient_retries and not breaker.stop_event.is_set():
                    transient_attempt += 1
                    continue
                return {
                    "status": "error",
                    "error_kind": "nonzero_exit",
                    "item_id": item_id,
                    "returncode": proc.returncode,
                    "elapsed_sec": elapsed,
                    "message": (err_blob or proc.stdout or "")[:500],
                }

            raw_text = ""
            if out_json_path.is_file():
                raw_text = out_json_path.read_text(encoding="utf-8").strip()
            if not raw_text and ev_stats["last_agent_message"]:
                raw_text = ev_stats["last_agent_message"].strip()

            try:
                parsed = json.loads(raw_text)
                validated = validate_judge_response(
                    parsed,
                    expected_item_id=item_id,
                    expected_slots=target_slots,
                    expected_clause_ids=clause_ids,
                    n_preservation_prompts=n_pres,
                )
            except (json.JSONDecodeError, ValueError) as exc:
                if transient_attempt < max_transient_retries and not breaker.stop_event.is_set():
                    transient_attempt += 1
                    continue
                return {
                    "status": "error",
                    "error_kind": "validation_error",
                    "item_id": item_id,
                    "elapsed_sec": elapsed,
                    "message": f"{exc}",
                }

            breaker.record_success()
            return {
                "status": "ok",
                "item_id": item_id,
                "model_slug": model_slug,
                "mode": mode,
                "target_slots": list(target_slots),
                "n_images_attached": len(img_info["image_paths"]),
                "resolution_sources": img_info["resolution_sources"],
                "response": validated,
                "usage": {
                    "input_tokens": ev_stats["input_tokens"],
                    "cached_input_tokens": ev_stats["cached_input_tokens"],
                    "output_tokens": ev_stats["output_tokens"],
                    "reasoning_output_tokens": ev_stats["reasoning_output_tokens"],
                    "total_tokens": ev_stats["total_tokens"],
                },
                "n_tool_calls": ev_stats["n_tool_calls"],
                "tool_types_seen": ev_stats["tool_types_seen"],
                "elapsed_sec": elapsed,
                "timestamp": _now_iso(),
            }


def _load_existing_jsonl_by_item(path: Path) -> Dict[str, Dict[str, Any]]:
    by_item: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return by_item
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        iid = rec.get("item_id")
        if isinstance(iid, str) and "response" in rec:
            by_item[iid] = rec
    return by_item


def _append_jsonl_locked(path: Path, lock: threading.Lock, record: Dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def run_vlm_judge_pipeline(
    *,
    pack_dir: Path,
    key_path: Path,
    out_dir: Path,
    waves: Sequence[str] = WAVE_ORDER,
    pilot: Optional[int] = None,
    workers: int = 3,
    tier1_model: str = "gpt-6.1-terra",
    tier2_model: str = "gpt-6.1-sol",
    reasoning_effort: str = "high",
    audit_rate: float = 0.10,
    audit_seed: int = CALIBRATION_AUDIT_SEED,
    skip_tier2: bool = False,
    timeout_sec: int = 240,
    backoff_schedule: Sequence[float] = (30.0, 90.0),
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Tuple[int, Dict[str, Any]]:
    """Run priority-wave tiered VLM proxy pipeline with atomic resume and hard quota circuit breaker."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blind_items = _load_jsonl(Path(pack_dir) / "items_blind.jsonl")
    blind_by_id = {it["item_id"]: it for it in blind_items}
    uk_raw = json.loads(Path(key_path).read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)

    resolver = OriginalImageResolver(pack_dir=pack_dir)
    audit_doc = load_or_create_calibration_audit_ids(
        out_dir, unblind_items, audit_rate=audit_rate, seed=audit_seed
    )
    audit_ids = set(audit_doc["item_ids"])
    wave_schedule = build_wave_schedule(blind_items, unblind_items, waves=waves, pilot=pilot)

    t1_path = out_dir / "tier1_terra_61_high.jsonl"
    t2_path = out_dir / "tier2_sol_61_high.jsonl"
    err_path = out_dir / "run_errors_vlm_proxy.jsonl"
    stats_path = out_dir / "run_stats_vlm_proxy.json"

    t1_done = _load_existing_jsonl_by_item(t1_path)
    t2_done = _load_existing_jsonl_by_item(t2_path)
    t1_lock = threading.Lock()
    t2_lock = threading.Lock()
    err_lock = threading.Lock()
    breaker = QuotaCircuitBreaker(max_consecutive_quota_errors=3, backoff_schedule=backoff_schedule)

    tmp_root = Path(f"/tmp/codex_vlm_imgs_{os.getpid()}")
    empty_cwd = tmp_root / "empty_cwd"
    schema_path = tmp_root / "response_schema.json"
    tmp_root.mkdir(parents=True, exist_ok=True)
    empty_cwd.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(json.dumps(CODEX_RESPONSE_SCHEMA, indent=2), encoding="utf-8")

    session_t1_new = 0
    session_t2_new = 0
    session_errors = 0
    tool_call_warnings = 0
    t0 = time.monotonic()

    try:
        for wave_name, wave_items in wave_schedule:
            if breaker.stop_event.is_set():
                break

            # --- Tier 1 for this wave ---
            t1_todo = [it for it in wave_items if it["item_id"] not in t1_done]
            if t1_todo:
                def _run_t1(b_it: Dict[str, Any]) -> Dict[str, Any]:
                    iid = b_it["item_id"]
                    slots = [c["slot"] for c in b_it["candidates"]]
                    res = invoke_codex_judge_once(
                        blind_item=b_it,
                        unblind_meta=unblind_items[iid],
                        resolver=resolver,
                        mode="grid",
                        target_slots=slots,
                        model_slug=tier1_model,
                        reasoning_effort=reasoning_effort,
                        schema_path=schema_path,
                        empty_cwd=empty_cwd,
                        tmp_root=tmp_root,
                        timeout_sec=timeout_sec,
                        breaker=breaker,
                        runner=runner,
                    )
                    if res["status"] == "ok":
                        rec = {
                            "item_id": iid,
                            "wave": wave_name,
                            "tier": "tier1",
                            "label_source": PROXY_LABEL_SOURCE,
                            "model_slug": tier1_model,
                            "reasoning_effort": reasoning_effort,
                            "mode": "grid",
                            "target_slots": slots,
                            "n_images_attached": res["n_images_attached"],
                            "resolution_sources": res["resolution_sources"],
                            "usage": res["usage"],
                            "n_tool_calls": res["n_tool_calls"],
                            "tool_call_warning": res["n_tool_calls"] > 0,
                            "elapsed_sec": res["elapsed_sec"],
                            "timestamp": res["timestamp"],
                            "response": res["response"],
                        }
                        _append_jsonl_locked(t1_path, t1_lock, rec)
                        return {"status": "ok", "rec": rec}
                    return res

                with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    futs = [pool.submit(_run_t1, b_it) for b_it in t1_todo]
                    for fut in as_completed(futs):
                        out = fut.result()
                        if out["status"] == "ok":
                            rec = out["rec"]
                            t1_done[rec["item_id"]] = rec
                            session_t1_new += 1
                            if rec["n_tool_calls"] > 0:
                                tool_call_warnings += 1
                        elif out["status"] == "error":
                            session_errors += 1
                            _append_jsonl_locked(err_path, err_lock, {**out, "tier": "tier1", "wave": wave_name})

            if breaker.stop_event.is_set() or skip_tier2:
                continue

            # --- Tier 2 for this wave ---
            t2_jobs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for b_it in wave_items:
                iid = b_it["item_id"]
                t1_rec = t1_done.get(iid)
                if t1_rec is None:
                    continue
                esc_info = select_slots_for_tier2(
                    t1_rec["response"], audit_ids, audit_seed=audit_seed
                )
                target_slots = esc_info["target_slots"]
                if not target_slots:
                    continue
                prev_t2 = t2_done.get(iid)
                if prev_t2 is not None and set(prev_t2.get("target_slots", [])) >= set(target_slots):
                    continue
                t2_jobs.append((b_it, esc_info))

            if t2_jobs:
                def _run_t2(pair: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
                    b_it, esc_info = pair
                    iid = b_it["item_id"]
                    target_slots = esc_info["target_slots"]
                    res = invoke_codex_judge_once(
                        blind_item=b_it,
                        unblind_meta=unblind_items[iid],
                        resolver=resolver,
                        mode="focused",
                        target_slots=target_slots,
                        model_slug=tier2_model,
                        reasoning_effort=reasoning_effort,
                        schema_path=schema_path,
                        empty_cwd=empty_cwd,
                        tmp_root=tmp_root,
                        timeout_sec=timeout_sec,
                        breaker=breaker,
                        runner=runner,
                    )
                    if res["status"] == "ok":
                        rec = {
                            "item_id": iid,
                            "wave": wave_name,
                            "tier": "tier2",
                            "label_source": PROXY_LABEL_SOURCE,
                            "model_slug": tier2_model,
                            "reasoning_effort": reasoning_effort,
                            "mode": "focused",
                            "target_slots": target_slots,
                            "escalation_info": esc_info,
                            "n_images_attached": res["n_images_attached"],
                            "resolution_sources": res["resolution_sources"],
                            "usage": res["usage"],
                            "n_tool_calls": res["n_tool_calls"],
                            "tool_call_warning": res["n_tool_calls"] > 0,
                            "elapsed_sec": res["elapsed_sec"],
                            "timestamp": res["timestamp"],
                            "response": res["response"],
                        }
                        _append_jsonl_locked(t2_path, t2_lock, rec)
                        return {"status": "ok", "rec": rec}
                    return res

                with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                    futs = [pool.submit(_run_t2, pair) for pair in t2_jobs]
                    for fut in as_completed(futs):
                        out = fut.result()
                        if out["status"] == "ok":
                            rec = out["rec"]
                            t2_done[rec["item_id"]] = rec
                            session_t2_new += 1
                            if rec["n_tool_calls"] > 0:
                                tool_call_warnings += 1
                        elif out["status"] == "error":
                            session_errors += 1
                            _append_jsonl_locked(err_path, err_lock, {**out, "tier": "tier2", "wave": wave_name})
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    scheduled_ids = [it["item_id"] for _, witems in wave_schedule for it in witems]
    t1_tokens = _sum_usage(t1_done.values())
    t2_tokens = _sum_usage(t2_done.values())

    if breaker.tripped or breaker.stop_event.is_set():
        run_status = "PAUSED_QUOTA_LIMIT"
        exit_code = QUOTA_EXIT_CODE
    elif session_errors > 0:
        run_status = "COMPLETED_WITH_ERRORS"
        exit_code = 1
    else:
        run_status = "COMPLETED"
        exit_code = 0

    stats = {
        "schema_version": "run_stats_vlm_proxy_v3",
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        "status": run_status,
        "exit_code": exit_code,
        "tier1_model": tier1_model,
        "tier2_model": tier2_model,
        "reasoning_effort": reasoning_effort,
        "skip_tier2": bool(skip_tier2),
        "waves_requested": list(waves),
        "pilot": pilot,
        "scheduled_items_count": len(scheduled_ids),
        "scheduled_by_wave": {w: len(items) for w, items in wave_schedule},
        "tier1_completed_total": len(t1_done),
        "tier1_completed_scheduled": sum(1 for i in scheduled_ids if i in t1_done),
        "tier2_completed_total": len(t2_done),
        "tier2_completed_scheduled": sum(1 for i in scheduled_ids if i in t2_done),
        "session_tier1_new": session_t1_new,
        "session_tier2_new": session_t2_new,
        "session_errors": session_errors,
        "tool_call_warnings_total": sum(
            1 for r in [*t1_done.values(), *t2_done.values()] if int(r.get("n_tool_calls", 0)) > 0
        ),
        "session_tool_call_warnings": tool_call_warnings,
        "quota_circuit_breaker": {
            "tripped": breaker.tripped,
            "consecutive_quota_errors": breaker.consecutive_errors,
            "total_quota_errors": breaker.total_quota_errors,
            "last_quota_message": breaker.last_quota_message,
        },
        "usage": {
            "tier1": t1_tokens,
            "tier2": t2_tokens,
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "timestamp": _now_iso(),
        "blind_items_present_check": len(blind_by_id),
    }
    write_json_atomic(stats_path, stats)
    return exit_code, stats


def _sum_usage(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    inp = cached = outp = reas = tot = tools = calls = 0
    for r in records:
        calls += 1
        u = r.get("usage") or {}
        inp += int(u.get("input_tokens", 0) or 0)
        cached += int(u.get("cached_input_tokens", 0) or 0)
        outp += int(u.get("output_tokens", 0) or 0)
        reas += int(u.get("reasoning_output_tokens", 0) or 0)
        tot += int(u.get("total_tokens", 0) or 0)
        tools += int(r.get("n_tool_calls", 0) or 0)
    return {
        "n_calls": calls,
        "input_tokens": inp,
        "cached_input_tokens": cached,
        "cache_hit_rate": round(cached / inp, 4) if inp > 0 else None,
        "output_tokens": outp,
        "reasoning_output_tokens": reas,
        "total_tokens": tot,
        "n_tool_calls": tools,
    }


def _resolve_run_outcome(breaker: QuotaCircuitBreaker, session_errors: int) -> Tuple[str, int]:
    """Return `(run_status, exit_code)` from circuit breaker state and session error count."""
    if breaker.tripped or breaker.stop_event.is_set():
        return "PAUSED_QUOTA_LIMIT", QUOTA_EXIT_CODE
    if session_errors > 0:
        return "COMPLETED_WITH_ERRORS", 1
    return "COMPLETED", 0


def load_escalation_queue_csv(
    queue_csv_path: Path,
    blind_by_id: Dict[str, Dict[str, Any]],
    unblind_items: Dict[str, Any],
    *,
    waves: Sequence[str] = WAVE_ORDER,
    missing_label: str = "escalation queue CSV",
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load `(item_id -> sorted target_slots)` from a frozen escalation queue CSV in priority order."""
    queue_csv_path = Path(queue_csv_path)
    if not queue_csv_path.is_file():
        raise FileNotFoundError(
            f"Missing {missing_label}: {queue_csv_path}. Run --stage aggregate first."
        )
    for w in waves:
        if w not in WAVE_ORDER:
            raise ValueError(f"Unknown wave={w!r}; valid={WAVE_ORDER}")
    allowed_waves = set(waves)

    slots_by_item: Dict[str, set] = defaultdict(set)
    prios_by_item: Dict[str, Dict[str, str]] = defaultdict(dict)
    n_csv_rows = 0
    n_csv_high = 0
    n_csv_medium = 0

    with queue_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_csv_rows += 1
            iid = str(row.get("item_id", "")).strip()
            slot = str(row.get("candidate_slot", "")).strip().upper()
            prio = str(row.get("escalation_priority", "HIGH")).strip().upper() or "HIGH"
            if not iid or not slot:
                raise ValueError(f"Malformed escalation queue row #{n_csv_rows}: {row!r}")
            if iid not in blind_by_id or iid not in unblind_items:
                raise KeyError(f"Escalation queue item_id={iid!r} missing from blind/unblind inputs")
            slots_by_item[iid].add(slot)
            prios_by_item[iid][slot] = prio
            if prio == "HIGH":
                n_csv_high += 1
            else:
                n_csv_medium += 1

    wave_rank = {w: idx for idx, w in enumerate(WAVE_ORDER)}
    jobs: List[Dict[str, Any]] = []
    for iid, slot_set in slots_by_item.items():
        wave = assign_wave(unblind_items[iid])
        if wave not in allowed_waves:
            continue
        b_it = blind_by_id[iid]
        valid_slots = [c["slot"] for c in b_it["candidates"]]
        unknown_slots = slot_set - set(valid_slots)
        if unknown_slots:
            raise ValueError(f"Unknown slots {sorted(unknown_slots)} for item_id={iid}")
        sorted_slots = sorted(slot_set)
        prios = {s: prios_by_item[iid][s] for s in sorted_slots}
        has_high = any(p == "HIGH" for p in prios.values())
        jobs.append(
            {
                "item_id": iid,
                "wave": wave,
                "has_high_priority": has_high,
                "target_slots": sorted_slots,
                "priorities_by_slot": prios,
            }
        )

    jobs.sort(key=lambda j: (0 if j["has_high_priority"] else 1, wave_rank[j["wave"]], j["item_id"]))
    meta = {
        "queue_total_rows": n_csv_rows,
        "queue_total_unique_items": len(slots_by_item),
        "queue_total_high_slots": n_csv_high,
        "queue_total_medium_slots": n_csv_medium,
    }
    return jobs, meta


def load_tier3_escalation_queue(
    queue_csv_path: Path,
    blind_by_id: Dict[str, Dict[str, Any]],
    unblind_items: Dict[str, Any],
    *,
    waves: Sequence[str] = WAVE_ORDER,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load `(item_id -> sorted target_slots)` from frozen `human_escalation_queue_v3.csv` in priority order."""
    return load_escalation_queue_csv(
        queue_csv_path,
        blind_by_id,
        unblind_items,
        waves=waves,
        missing_label="Tier-2 escalation queue CSV",
    )


def load_tier4_escalation_queue(
    queue_csv_path: Path,
    blind_by_id: Dict[str, Dict[str, Any]],
    unblind_items: Dict[str, Any],
    *,
    waves: Sequence[str] = WAVE_ORDER,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load `(item_id -> sorted target_slots)` from frozen `human_escalation_queue_post_tier3_v3.csv`."""
    return load_escalation_queue_csv(
        queue_csv_path,
        blind_by_id,
        unblind_items,
        waves=waves,
        missing_label="Post-Tier-3 escalation queue CSV",
    )


def _run_escalation_tier_pipeline(
    *,
    pack_dir: Path,
    key_path: Path,
    out_dir: Path,
    waves: Sequence[str],
    pilot: Optional[int],
    workers: int,
    model_slug: str,
    reasoning_effort: str,
    timeout_sec: int,
    backoff_schedule: Sequence[float],
    runner: Callable[..., subprocess.CompletedProcess],
    tier_label: str,
    tier_key: str,
    usage_key: str,
    schema_version: str,
    queue_csv_filename: str,
    queue_missing_label: str,
    out_jsonl_filename: str,
    err_jsonl_filename: str,
    stats_json_filename: str,
    prompt_prefix: str,
    rubric_name: Optional[str] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Shared blind high-res adjudication runner over a frozen escalation queue CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blind_items = _load_jsonl(Path(pack_dir) / "items_blind.jsonl")
    blind_by_id = {it["item_id"]: it for it in blind_items}
    uk_raw = json.loads(Path(key_path).read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)

    queue_csv_path = out_dir / queue_csv_filename
    all_jobs, queue_meta = load_escalation_queue_csv(
        queue_csv_path,
        blind_by_id,
        unblind_items,
        waves=waves,
        missing_label=queue_missing_label,
    )
    if pilot is not None:
        scheduled_jobs = all_jobs[: max(0, int(pilot))]
    else:
        scheduled_jobs = all_jobs

    resolver = OriginalImageResolver(pack_dir=pack_dir)
    out_path = out_dir / out_jsonl_filename
    err_path = out_dir / err_jsonl_filename
    stats_path = out_dir / stats_json_filename

    done_by_item = _load_existing_jsonl_by_item(out_path)
    out_lock = threading.Lock()
    err_lock = threading.Lock()
    breaker = QuotaCircuitBreaker(max_consecutive_quota_errors=3, backoff_schedule=backoff_schedule)

    todo_jobs: List[Dict[str, Any]] = []
    for job in scheduled_jobs:
        prev = done_by_item.get(job["item_id"])
        if prev is not None and set(prev.get("target_slots", [])) >= set(job["target_slots"]):
            continue
        todo_jobs.append(job)

    tmp_root = Path(f"/tmp/codex_vlm_imgs_{os.getpid()}")
    empty_cwd = tmp_root / "empty_cwd"
    schema_path = tmp_root / "response_schema.json"
    tmp_root.mkdir(parents=True, exist_ok=True)
    empty_cwd.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(json.dumps(CODEX_RESPONSE_SCHEMA, indent=2), encoding="utf-8")

    session_new = 0
    session_errors = 0
    tool_call_warnings = 0
    t0 = time.monotonic()

    try:
        if todo_jobs:
            def _run_job(job: Dict[str, Any]) -> Dict[str, Any]:
                iid = job["item_id"]
                if breaker.stop_event.is_set():
                    return {"status": "aborted_quota", "item_id": iid}
                target_slots = job["target_slots"]
                res = invoke_codex_judge_once(
                    blind_item=blind_by_id[iid],
                    unblind_meta=unblind_items[iid],
                    resolver=resolver,
                    mode="tier3_zoom",
                    target_slots=target_slots,
                    model_slug=model_slug,
                    reasoning_effort=reasoning_effort,
                    schema_path=schema_path,
                    empty_cwd=empty_cwd,
                    tmp_root=tmp_root,
                    timeout_sec=timeout_sec,
                    breaker=breaker,
                    prompt_prefix=prompt_prefix,
                    runner=runner,
                )
                if res["status"] == "ok":
                    rec: Dict[str, Any] = {
                        "item_id": iid,
                        "wave": job["wave"],
                        "tier": tier_label,
                        "label_source": PROXY_LABEL_SOURCE,
                        "model_slug": model_slug,
                        "reasoning_effort": reasoning_effort,
                        "mode": "tier3_zoom",
                        "target_slots": target_slots,
                        "escalation_priorities": job["priorities_by_slot"],
                        "n_images_attached": res["n_images_attached"],
                        "resolution_sources": res["resolution_sources"],
                        "usage": res["usage"],
                        "n_tool_calls": res["n_tool_calls"],
                        "tool_call_warning": res["n_tool_calls"] > 0,
                        "elapsed_sec": res["elapsed_sec"],
                        "timestamp": res["timestamp"],
                        "response": res["response"],
                    }
                    if rubric_name is not None:
                        rec["rubric"] = rubric_name
                    _append_jsonl_locked(out_path, out_lock, rec)
                    return {"status": "ok", "rec": rec}
                return {**res, "wave": job["wave"]}

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_run_job, job) for job in todo_jobs]
                for fut in as_completed(futs):
                    out = fut.result()
                    if out["status"] == "ok":
                        rec = out["rec"]
                        done_by_item[rec["item_id"]] = rec
                        session_new += 1
                        if rec["n_tool_calls"] > 0:
                            tool_call_warnings += 1
                    elif out["status"] == "error":
                        session_errors += 1
                        _append_jsonl_locked(err_path, err_lock, {**out, "tier": tier_label})
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    run_status, exit_code = _resolve_run_outcome(breaker, session_errors)
    scheduled_ids = [j["item_id"] for j in scheduled_jobs]
    sched_by_wave = {w: sum(1 for j in scheduled_jobs if j["wave"] == w) for w in waves}
    tokens = _sum_usage(done_by_item.values())

    stats: Dict[str, Any] = {
        "schema_version": schema_version,
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        "status": run_status,
        "exit_code": exit_code,
        f"{tier_key}_model": model_slug,
        "reasoning_effort": reasoning_effort,
        "mode": "tier3_zoom",
        "timeout_sec": int(timeout_sec),
        "waves_requested": list(waves),
        "pilot": pilot,
        "queue_csv_path": str(queue_csv_path),
        **queue_meta,
        "scheduled_items_count": len(scheduled_jobs),
        "scheduled_slots_count": sum(len(j["target_slots"]) for j in scheduled_jobs),
        "scheduled_high_priority_items": sum(1 for j in scheduled_jobs if j["has_high_priority"]),
        "scheduled_by_wave": sched_by_wave,
        f"{tier_key}_completed_total": len(done_by_item),
        f"{tier_key}_completed_scheduled": sum(1 for i in scheduled_ids if i in done_by_item),
        f"{tier_key}_slots_completed_total": sum(len(r.get("target_slots", [])) for r in done_by_item.values()),
        f"session_{tier_key}_new": session_new,
        "session_errors": session_errors,
        "tool_call_warnings_total": sum(
            1 for r in done_by_item.values() if int(r.get("n_tool_calls", 0)) > 0
        ),
        "session_tool_call_warnings": tool_call_warnings,
        "quota_circuit_breaker": {
            "tripped": breaker.tripped,
            "consecutive_quota_errors": breaker.consecutive_errors,
            "total_quota_errors": breaker.total_quota_errors,
            "last_quota_message": breaker.last_quota_message,
        },
        "usage": {
            usage_key: tokens,
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "timestamp": _now_iso(),
    }
    if rubric_name is not None:
        stats["rubric"] = rubric_name
        stats["prompt_prefix_sha256"] = hashlib.sha256(prompt_prefix.encode("utf-8")).hexdigest()
    write_json_atomic(stats_path, stats)
    return exit_code, stats


def run_vlm_tier3_pipeline(
    *,
    pack_dir: Path,
    key_path: Path,
    out_dir: Path,
    waves: Sequence[str] = WAVE_ORDER,
    pilot: Optional[int] = None,
    workers: int = 3,
    tier3_model: str = "gpt-6-astra",
    reasoning_effort: str = "high",
    timeout_sec: int = 360,
    backoff_schedule: Sequence[float] = (30.0, 90.0),
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Tuple[int, Dict[str, Any]]:
    """Run blind Tier-3 (`gpt-6-astra high`) adjudication strictly over `human_escalation_queue_v3.csv`."""
    return _run_escalation_tier_pipeline(
        pack_dir=pack_dir,
        key_path=key_path,
        out_dir=out_dir,
        waves=waves,
        pilot=pilot,
        workers=workers,
        model_slug=tier3_model,
        reasoning_effort=reasoning_effort,
        timeout_sec=timeout_sec,
        backoff_schedule=backoff_schedule,
        runner=runner,
        tier_label="tier3",
        tier_key="tier3",
        usage_key="tier3",
        schema_version="run_stats_tier3_vlm_proxy_v3",
        queue_csv_filename="human_escalation_queue_v3.csv",
        queue_missing_label="Tier-2 escalation queue CSV",
        out_jsonl_filename="tier3_astra_6_high.jsonl",
        err_jsonl_filename="run_errors_tier3_vlm_proxy.jsonl",
        stats_json_filename="run_stats_tier3_vlm_proxy.json",
        prompt_prefix=STATIC_JUDGE_PROMPT_PREFIX,
        rubric_name=None,
    )


def run_vlm_tier4_pragmatic_pipeline(
    *,
    pack_dir: Path,
    key_path: Path,
    out_dir: Path,
    waves: Sequence[str] = WAVE_ORDER,
    pilot: Optional[int] = None,
    workers: int = 3,
    tier4_model: str = "gpt-6.1-sol",
    reasoning_effort: str = "high",
    timeout_sec: int = 300,
    backoff_schedule: Sequence[float] = (30.0, 90.0),
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Tuple[int, Dict[str, Any]]:
    """Run blind Tier-4 pragmatic human-rubric adjudication over `human_escalation_queue_post_tier3_v3.csv`."""
    return _run_escalation_tier_pipeline(
        pack_dir=pack_dir,
        key_path=key_path,
        out_dir=out_dir,
        waves=waves,
        pilot=pilot,
        workers=workers,
        model_slug=tier4_model,
        reasoning_effort=reasoning_effort,
        timeout_sec=timeout_sec,
        backoff_schedule=backoff_schedule,
        runner=runner,
        tier_label="tier4_pragmatic",
        tier_key="tier4",
        usage_key="tier4_pragmatic",
        schema_version="run_stats_tier4_pragmatic_vlm_proxy_v3",
        queue_csv_filename="human_escalation_queue_post_tier3_v3.csv",
        queue_missing_label="Post-Tier-3 escalation queue CSV",
        out_jsonl_filename="tier4_sol_61_pragmatic_high.jsonl",
        err_jsonl_filename="run_errors_tier4_pragmatic_vlm_proxy.jsonl",
        stats_json_filename="run_stats_tier4_pragmatic_vlm_proxy.json",
        prompt_prefix=STATIC_PRAGMATIC_PROMPT_PREFIX,
        rubric_name="pragmatic_human",
    )


# ---------------------------------------------------------------------------
# 5. Standalone Zero-GPU Diagnostic Aggregator (`--stage aggregate`)
# ---------------------------------------------------------------------------


def _agreement_block(pairs: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    if not pairs:
        return {"n_slots": 0, "percent_agreement": None, "cohens_kappa": None, "confusion": {}}
    la = [a for a, _ in pairs]
    lb = [b for _, b in pairs]
    po, kappa = _compute_cohens_kappa(la, lb)
    conf: Dict[str, int] = Counter(f"{a} -> {b}" for a, b in pairs)
    return {
        "n_slots": len(pairs),
        "percent_agreement": po,
        "cohens_kappa": kappa,
        "confusion": dict(sorted(conf.items())),
    }


def _new_axis_bundle() -> Dict[str, List[Tuple[str, str]]]:
    return {"joint": [], "bin": [], "clause": [], "pres": []}


def _record_axis_pair(
    bundle: Dict[str, List[Tuple[str, str]]],
    rec_a: Dict[str, Any],
    rec_b: Dict[str, Any],
) -> None:
    ja, jb = rec_a["joint_status"], rec_b["joint_status"]
    bundle["joint"].append((ja, jb))
    bundle["bin"].append(("valid" if ja == "joint_valid" else "not_valid", "valid" if jb == "joint_valid" else "not_valid"))
    bundle["clause"].extend(
        (rec_a["clause_status"][ck]["status"], rec_b["clause_status"][ck]["status"])
        for ck in sorted(rec_a["clause_status"].keys())
        if ck in rec_b["clause_status"]
    )
    bundle["pres"].extend(
        (pa["status"], pb["status"])
        for pa, pb in zip(rec_a["preservation_status"], rec_b["preservation_status"])
    )


def _finalize_axis_bundle(bundle: Dict[str, List[Tuple[str, str]]]) -> Dict[str, Any]:
    return {
        "joint_status": _agreement_block(bundle["joint"]),
        "binary_valid_vs_not": _agreement_block(bundle["bin"]),
        "clause_status": _agreement_block(bundle["clause"]),
        "preservation_status": _agreement_block(bundle["pres"]),
    }


def _compute_inter_model_and_escalation_stats(
    t1_records: Dict[str, Dict[str, Any]],
    t2_records: Dict[str, Dict[str, Any]],
    blind_by_id: Dict[str, Dict[str, Any]],
    audit_ids: set,
    audit_seed: int = CALIBRATION_AUDIT_SEED,
    *,
    t3_records: Optional[Dict[str, Dict[str, Any]]] = None,
    t4_records: Optional[Dict[str, Dict[str, Any]]] = None,
    skip_tier2: bool = False,
) -> Dict[str, Any]:
    t3_map = t3_records or {}
    t4_map = t4_records or {}

    cal_all = _new_axis_bundle()
    cal_high_joint: List[Tuple[str, str]] = []
    hard = _new_axis_bundle()
    all_joint: List[Tuple[str, str]] = []

    a_vs_s_all = _new_axis_bundle()
    a_vs_s_high = _new_axis_bundle()
    a_vs_s_med = _new_axis_bundle()
    a_vs_s_resolved = _new_axis_bundle()
    a_vs_t_all = _new_axis_bundle()
    a_vs_t_high = _new_axis_bundle()
    a_vs_t_med = _new_axis_bundle()
    a_vs_t_resolved = _new_axis_bundle()
    p4_vs_a_all = _new_axis_bundle()
    p4_vs_a_resolved = _new_axis_bundle()
    p4_vs_s_all = _new_axis_bundle()
    p4_vs_s_resolved = _new_axis_bundle()

    t1_total_slots = 0
    t1_esc_items = 0
    t1_esc_slots_uncertain = 0
    t1_esc_slots_audit_only = 0
    t1_esc_slots_both = 0
    t2_slots_total = 0
    t3_slots_total = sum(len(r["response"]["candidates"]) for r in t3_map.values())
    t4_slots_total = sum(len(r["response"]["candidates"]) for r in t4_map.values())

    deciding_tier_counts: Counter = Counter()
    tier2_esc_items_set: set = set()
    tier2_esc_slots_total = 0
    tier2_esc_high = 0
    tier2_esc_medium = 0
    t3_judged_esc_slots = 0
    t3_resolved_cleanly = 0
    t3_resolved_valid = 0
    t3_resolved_invalid = 0
    t3_still_uncertain = 0
    t3_still_unk_joint = 0
    t3_still_conf_not_high = 0
    t3_still_needs_esc = 0
    t3_pending_slots = 0
    by_prio: Dict[str, Dict[str, int]] = {
        "HIGH": {
            "total": 0,
            "judged": 0,
            "resolved_cleanly": 0,
            "resolved_joint_valid": 0,
            "resolved_joint_invalid": 0,
            "still_uncertain": 0,
            "pending_tier3": 0,
        },
        "MEDIUM": {
            "total": 0,
            "judged": 0,
            "resolved_cleanly": 0,
            "resolved_joint_valid": 0,
            "resolved_joint_invalid": 0,
            "still_uncertain": 0,
            "pending_tier3": 0,
        },
    }
    med_tiebreak = {"n_slots": 0, "astra_agreed_with_sol": 0, "astra_agreed_with_terra": 0, "astra_agreed_with_neither": 0}

    post_t3_res_items_set: set = set()
    post_t3_res_slots_total = 0
    t4_judged_res_slots = 0
    t4_resolved_cleanly = 0
    t4_resolved_valid = 0
    t4_resolved_invalid = 0
    t4_still_uncertain = 0
    t4_still_unk_joint = 0
    t4_still_conf_not_high = 0
    t4_still_needs_esc = 0
    t4_pending_slots = 0
    t3_to_t4_transitions: Counter = Counter()
    t4_by_t3_joint: Dict[str, Dict[str, Any]] = {}

    for iid, t1_rec in sorted(t1_records.items()):
        if iid not in blind_by_id:
            continue
        b_it = blind_by_id[iid]
        pres_prompts = b_it.get("preservation_prompts", [])
        t1_cands = {c["candidate_slot"]: c for c in t1_rec["response"]["candidates"]}
        t1_total_slots += len(t1_cands)

        esc_info = select_slots_for_tier2(t1_rec["response"], audit_ids, audit_seed=audit_seed)
        unc_set = set(esc_info["uncertain_slots"])
        aud_set = set(esc_info["audit_slots"])
        if esc_info["target_slots"]:
            t1_esc_items += 1
        for slot in esc_info["target_slots"]:
            if slot in unc_set and slot in aud_set:
                t1_esc_slots_both += 1
            elif slot in unc_set:
                t1_esc_slots_uncertain += 1
            elif slot in aud_set:
                t1_esc_slots_audit_only += 1

        t2_rec = t2_records.get(iid)
        t2_cands = {c["candidate_slot"]: c for c in t2_rec["response"]["candidates"]} if t2_rec else {}
        if t2_rec:
            t2_slots_total += len(t2_cands)
        t3_rec = t3_map.get(iid)
        t3_cands = {c["candidate_slot"]: c for c in t3_rec["response"]["candidates"]} if t3_rec else {}
        t4_rec = t4_map.get(iid)
        t4_cands = {c["candidate_slot"]: c for c in t4_rec["response"]["candidates"]} if t4_rec else {}

        for slot, c1 in sorted(t1_cands.items()):
            r1 = _verdict_to_v3_slot_record(
                item_id=iid,
                cand_verdict=c1,
                requested_category_change=t1_rec["response"]["requested_category_change"],
                preservation_prompts=pres_prompts,
                judge_model=t1_rec.get("model_slug", "gpt-6.1-terra"),
                judge_tier="tier1_terra_61_high",
            )
            c2 = t2_cands.get(slot) if (t2_rec and not skip_tier2) else None
            r2 = (
                _verdict_to_v3_slot_record(
                    item_id=iid,
                    cand_verdict=c2,
                    requested_category_change=t2_rec["response"]["requested_category_change"],
                    preservation_prompts=pres_prompts,
                    judge_model=t2_rec.get("model_slug", "gpt-6.1-sol"),
                    judge_tier="tier2_sol_61_high",
                )
                if c2 is not None
                else None
            )
            c3 = t3_cands.get(slot)
            r3 = (
                _verdict_to_v3_slot_record(
                    item_id=iid,
                    cand_verdict=c3,
                    requested_category_change=t3_rec["response"]["requested_category_change"],
                    preservation_prompts=pres_prompts,
                    judge_model=t3_rec.get("model_slug", "gpt-6-astra"),
                    judge_tier="tier3_astra_6_high",
                )
                if c3 is not None
                else None
            )
            c4 = t4_cands.get(slot)
            r4 = (
                _verdict_to_v3_slot_record(
                    item_id=iid,
                    cand_verdict=c4,
                    requested_category_change=t4_rec["response"]["requested_category_change"],
                    preservation_prompts=pres_prompts,
                    judge_model=t4_rec.get("model_slug", "gpt-6.1-sol"),
                    judge_tier="tier4_sol_61_pragmatic_high",
                )
                if c4 is not None
                else None
            )

            if r4 is not None:
                deciding_tier_counts["tier4_sol_61_pragmatic_high"] += 1
            elif r3 is not None:
                deciding_tier_counts["tier3_astra_6_high"] += 1
            elif r2 is not None:
                deciding_tier_counts["tier2_sol_61_high"] += 1
            else:
                deciding_tier_counts["tier1_terra_61_high"] += 1

            if r2 is not None:
                j1, j2 = r1["joint_status"], r2["joint_status"]
                all_joint.append((j1, j2))
                in_cal = (iid in audit_ids) and (slot in aud_set)
                if in_cal:
                    _record_axis_pair(cal_all, r1, r2)
                    if slot not in unc_set:
                        cal_high_joint.append((j1, j2))
                if slot in unc_set:
                    _record_axis_pair(hard, r1, r2)

            esc = classify_tier3_human_escalation(
                c1,
                c2,
                tier1_joint=r1["joint_status"],
                tier2_joint=(r2["joint_status"] if r2 is not None else None),
                tier2_skipped=skip_tier2,
            )
            if esc is not None:
                prio = esc["priority"]
                tier2_esc_items_set.add(iid)
                tier2_esc_slots_total += 1
                if prio == "HIGH":
                    tier2_esc_high += 1
                else:
                    tier2_esc_medium += 1
                bp = by_prio.setdefault(
                    prio,
                    {
                        "total": 0,
                        "judged": 0,
                        "resolved_cleanly": 0,
                        "resolved_joint_valid": 0,
                        "resolved_joint_invalid": 0,
                        "still_uncertain": 0,
                        "pending_tier3": 0,
                    },
                )
                bp["total"] += 1
                t3_is_residual = False
                if r3 is None or c3 is None:
                    t3_pending_slots += 1
                    bp["pending_tier3"] += 1
                    t3_is_residual = True
                else:
                    t3_judged_esc_slots += 1
                    bp["judged"] += 1
                    j3 = r3["joint_status"]
                    is_uncertain = (
                        (j3 == "unknown")
                        or (c3["overall_confidence"] != "high")
                        or bool(c3["needs_escalation"])
                    )
                    if not is_uncertain:
                        t3_resolved_cleanly += 1
                        bp["resolved_cleanly"] += 1
                        if j3 == "joint_valid":
                            t3_resolved_valid += 1
                            bp["resolved_joint_valid"] += 1
                        else:
                            t3_resolved_invalid += 1
                            bp["resolved_joint_invalid"] += 1
                    else:
                        t3_is_residual = True
                        t3_still_uncertain += 1
                        bp["still_uncertain"] += 1
                        if j3 == "unknown":
                            t3_still_unk_joint += 1
                        if c3["overall_confidence"] != "high":
                            t3_still_conf_not_high += 1
                        if c3["needs_escalation"]:
                            t3_still_needs_esc += 1

                if t3_is_residual:
                    post_t3_res_items_set.add(iid)
                    post_t3_res_slots_total += 1
                    t3_j_label = r3["joint_status"] if r3 is not None else "not_run"
                    bt3 = t4_by_t3_joint.setdefault(
                        t3_j_label,
                        {
                            "total": 0,
                            "judged": 0,
                            "resolved_cleanly": 0,
                            "resolved_joint_valid": 0,
                            "resolved_joint_invalid": 0,
                            "still_uncertain": 0,
                            "still_unknown_joint": 0,
                            "pending_tier4": 0,
                        },
                    )
                    bt3["total"] += 1
                    if r4 is None or c4 is None:
                        t4_pending_slots += 1
                        bt3["pending_tier4"] += 1
                    else:
                        t4_judged_res_slots += 1
                        bt3["judged"] += 1
                        j4 = r4["joint_status"]
                        t3_to_t4_transitions[f"{t3_j_label} -> {j4}"] += 1
                        t4_uncertain = (
                            (j4 == "unknown")
                            or (c4["overall_confidence"] != "high")
                            or bool(c4["needs_escalation"])
                        )
                        if not t4_uncertain:
                            t4_resolved_cleanly += 1
                            bt3["resolved_cleanly"] += 1
                            if j4 == "joint_valid":
                                t4_resolved_valid += 1
                                bt3["resolved_joint_valid"] += 1
                            else:
                                t4_resolved_invalid += 1
                                bt3["resolved_joint_invalid"] += 1
                        else:
                            t4_still_uncertain += 1
                            bt3["still_uncertain"] += 1
                            if j4 == "unknown":
                                t4_still_unk_joint += 1
                                bt3["still_unknown_joint"] += 1
                            if c4["overall_confidence"] != "high":
                                t4_still_conf_not_high += 1
                            if c4["needs_escalation"]:
                                t4_still_needs_esc += 1

            if r3 is not None and c3 is not None:
                is_t3_clean = (
                    (r3["joint_status"] != "unknown")
                    and (c3["overall_confidence"] == "high")
                    and not c3["needs_escalation"]
                )
                _record_axis_pair(a_vs_t_all, r3, r1)
                if esc is not None:
                    if esc["priority"] == "HIGH":
                        _record_axis_pair(a_vs_t_high, r3, r1)
                    else:
                        _record_axis_pair(a_vs_t_med, r3, r1)
                if is_t3_clean:
                    _record_axis_pair(a_vs_t_resolved, r3, r1)

                if r2 is not None:
                    _record_axis_pair(a_vs_s_all, r3, r2)
                    if esc is not None:
                        if esc["priority"] == "HIGH":
                            _record_axis_pair(a_vs_s_high, r3, r2)
                        else:
                            _record_axis_pair(a_vs_s_med, r3, r2)
                            med_tiebreak["n_slots"] += 1
                            if r3["joint_status"] == r2["joint_status"]:
                                med_tiebreak["astra_agreed_with_sol"] += 1
                            elif r3["joint_status"] == r1["joint_status"]:
                                med_tiebreak["astra_agreed_with_terra"] += 1
                            else:
                                med_tiebreak["astra_agreed_with_neither"] += 1
                    if is_t3_clean:
                        _record_axis_pair(a_vs_s_resolved, r3, r2)

            if r4 is not None and c4 is not None:
                is_t4_clean = (
                    (r4["joint_status"] != "unknown")
                    and (c4["overall_confidence"] == "high")
                    and not c4["needs_escalation"]
                )
                if r3 is not None:
                    _record_axis_pair(p4_vs_a_all, r4, r3)
                    if is_t4_clean:
                        _record_axis_pair(p4_vs_a_resolved, r4, r3)
                if r2 is not None:
                    _record_axis_pair(p4_vs_s_all, r4, r2)
                    if is_t4_clean:
                        _record_axis_pair(p4_vs_s_resolved, r4, r2)

    for bp in by_prio.values():
        bp["resolution_rate"] = (bp["resolved_cleanly"] / bp["judged"]) if bp["judged"] > 0 else None
    for bt3 in t4_by_t3_joint.values():
        bt3["resolution_rate"] = (bt3["resolved_cleanly"] / bt3["judged"]) if bt3["judged"] > 0 else None

    t1_esc_slots_tot = t1_esc_slots_uncertain + t1_esc_slots_audit_only + t1_esc_slots_both
    return {
        "tier1_items_completed": len(t1_records),
        "tier1_slots_completed": t1_total_slots,
        "tier2_items_completed": len(t2_records),
        "tier2_slots_completed": t2_slots_total,
        "tier3_items_completed": len(t3_map),
        "tier3_slots_completed": t3_slots_total,
        "tier4_items_completed": len(t4_map),
        "tier4_slots_completed": t4_slots_total,
        "deciding_tier_slot_counts": {
            "tier1_terra_61_high": deciding_tier_counts.get("tier1_terra_61_high", 0),
            "tier2_sol_61_high": deciding_tier_counts.get("tier2_sol_61_high", 0),
            "tier3_astra_6_high": deciding_tier_counts.get("tier3_astra_6_high", 0),
            "tier4_sol_61_pragmatic_high": deciding_tier_counts.get("tier4_sol_61_pragmatic_high", 0),
        },
        "escalation_tier1_to_tier2": {
            "items_flagged": t1_esc_items,
            "item_rate": t1_esc_items / max(len(t1_records), 1),
            "slots_flagged_total": t1_esc_slots_tot,
            "slot_rate_total": t1_esc_slots_tot / max(t1_total_slots, 1),
            "slots_uncertainty_only": t1_esc_slots_uncertain,
            "slots_audit_only": t1_esc_slots_audit_only,
            "slots_both_uncertainty_and_audit": t1_esc_slots_both,
            "uncertainty_slot_rate": (t1_esc_slots_uncertain + t1_esc_slots_both) / max(t1_total_slots, 1),
        },
        "tier3_resolution_breakdown": {
            "tier2_escalated_items": len(tier2_esc_items_set),
            "tier2_escalated_slots": tier2_esc_slots_total,
            "tier2_escalated_high": tier2_esc_high,
            "tier2_escalated_medium": tier2_esc_medium,
            "tier3_judged_escalated_slots": t3_judged_esc_slots,
            "resolved_cleanly_total": t3_resolved_cleanly,
            "resolved_cleanly_joint_valid": t3_resolved_valid,
            "resolved_cleanly_joint_invalid": t3_resolved_invalid,
            "resolved_cleanly_rate": (
                (t3_resolved_cleanly / t3_judged_esc_slots) if t3_judged_esc_slots > 0 else None
            ),
            "still_uncertain_total": t3_still_uncertain,
            "still_uncertain_unknown_joint": t3_still_unk_joint,
            "still_uncertain_low_or_med_conf": t3_still_conf_not_high,
            "still_uncertain_needs_escalation": t3_still_needs_esc,
            "still_uncertain_rate": (
                (t3_still_uncertain / t3_judged_esc_slots) if t3_judged_esc_slots > 0 else None
            ),
            "pending_tier3_slots": t3_pending_slots,
            "residual_human_queue_total": t3_still_uncertain + t3_pending_slots,
            "by_tier2_priority": by_prio,
        },
        "tier4_pragmatic_resolution_breakdown": {
            "post_tier3_residual_items": len(post_t3_res_items_set),
            "post_tier3_residual_slots": post_t3_res_slots_total,
            "tier4_judged_residual_slots": t4_judged_res_slots,
            "resolved_cleanly_total": t4_resolved_cleanly,
            "resolved_cleanly_joint_valid": t4_resolved_valid,
            "resolved_cleanly_joint_invalid": t4_resolved_invalid,
            "resolved_cleanly_rate": (
                (t4_resolved_cleanly / t4_judged_res_slots) if t4_judged_res_slots > 0 else None
            ),
            "still_uncertain_total": t4_still_uncertain,
            "still_unknown_joint": t4_still_unk_joint,
            "still_low_or_med_conf": t4_still_conf_not_high,
            "still_needs_escalation": t4_still_needs_esc,
            "still_uncertain_rate": (
                (t4_still_uncertain / t4_judged_res_slots) if t4_judged_res_slots > 0 else None
            ),
            "pending_tier4_slots": t4_pending_slots,
            "residual_human_queue_post_tier4_total": t4_still_uncertain + t4_pending_slots,
            "tier3_to_tier4_joint_transitions": dict(sorted(t3_to_t4_transitions.items())),
            "by_tier3_joint_status": dict(sorted(t4_by_t3_joint.items())),
        },
        "inter_model_terra_vs_sol": {
            "calibration_audit_10pct_all": _finalize_axis_bundle(cal_all),
            "calibration_audit_terra_high_conf_silent_check": _agreement_block(cal_high_joint),
            "escalated_uncertainty_hard_cases": _finalize_axis_bundle(hard),
            "all_dual_judged_slots": _agreement_block(all_joint),
        },
        "inter_model_astra_vs_sol": {
            "all_tier3_escalated_slots": _finalize_axis_bundle(a_vs_s_all),
            "high_priority_escalated_slots": _finalize_axis_bundle(a_vs_s_high),
            "medium_priority_disagreement_slots": _finalize_axis_bundle(a_vs_s_med),
            "astra_resolved_high_conf_slots": _finalize_axis_bundle(a_vs_s_resolved),
            "medium_disagreement_tiebreak": med_tiebreak,
        },
        "inter_model_astra_vs_terra": {
            "all_tier3_escalated_slots": _finalize_axis_bundle(a_vs_t_all),
            "high_priority_escalated_slots": _finalize_axis_bundle(a_vs_t_high),
            "medium_priority_disagreement_slots": _finalize_axis_bundle(a_vs_t_med),
            "astra_resolved_high_conf_slots": _finalize_axis_bundle(a_vs_t_resolved),
        },
        "inter_model_tier4_pragmatic_vs_astra": {
            "all_tier4_judged_slots": _finalize_axis_bundle(p4_vs_a_all),
            "tier4_resolved_high_conf_slots": _finalize_axis_bundle(p4_vs_a_resolved),
        },
        "inter_model_tier4_pragmatic_vs_sol_strict": {
            "all_tier4_judged_slots": _finalize_axis_bundle(p4_vs_s_all),
            "tier4_resolved_high_conf_slots": _finalize_axis_bundle(p4_vs_s_resolved),
        },
    }


def _weighted_rate(flags: Sequence[float], weights: Sequence[float]) -> Optional[float]:
    w_sum = sum(weights)
    if w_sum <= 0:
        return None
    return float(sum(f * w for f, w in zip(flags, weights)) / w_sum)


def _audit_e18_v08_proxy(resolved_items: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items_e18 = [it for it in resolved_items.values() if "E18_V08" in it.get("suite_tags", [])]
    prob_items = [
        it for it in items_e18 if bool((it.get("inclusion_prob_or_scope") or {}).get("E18_V08", {}).get("is_probability_sample"))
    ]

    def _summarize(subset: Sequence[Dict[str, Any]], use_weights: bool) -> Dict[str, Any]:
        gt_inv_f: List[float] = []
        gt_unk_f: List[float] = []
        gt_w: List[float] = []
        nongt_val_f: List[float] = []
        nongt_unk_f: List[float] = []
        nongt_w: List[float] = []
        item_has_fn_f: List[float] = []
        item_w: List[float] = []
        by_ds: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"items": 0, "gt_slots": 0, "gt_invalid": 0, "gt_unknown": 0, "nongt_slots": 0, "nongt_valid": 0, "nongt_unknown": 0}
        )

        for it in subset:
            ds = it["dataset"]
            by_ds[ds]["items"] += 1
            w = float((it.get("inclusion_prob_or_scope") or {}).get("E18_V08", {}).get("sampling_weight", 1.0) or 1.0)
            if not use_weights:
                w = 1.0
            roles_by_cid = it.get("_slot_to_role_by_cid", {})
            has_fn = False
            for cid, c_rec in it["candidates_by_id"].items():
                role = roles_by_cid.get(cid, "")
                jst = c_rec["joint_status"]
                is_gt = role in ("v2_gt_pos", "v2_fiq_state_11")
                if is_gt:
                    by_ds[ds]["gt_slots"] += 1
                    if jst == "joint_invalid":
                        by_ds[ds]["gt_invalid"] += 1
                    elif jst == "unknown":
                        by_ds[ds]["gt_unknown"] += 1
                    gt_inv_f.append(1.0 if jst == "joint_invalid" else 0.0)
                    gt_unk_f.append(1.0 if jst == "unknown" else 0.0)
                    gt_w.append(w)
                else:
                    by_ds[ds]["nongt_slots"] += 1
                    if jst == "joint_valid":
                        by_ds[ds]["nongt_valid"] += 1
                        has_fn = True
                    elif jst == "unknown":
                        by_ds[ds]["nongt_unknown"] += 1
                    nongt_val_f.append(1.0 if jst == "joint_valid" else 0.0)
                    nongt_unk_f.append(1.0 if jst == "unknown" else 0.0)
                    nongt_w.append(w)
            item_has_fn_f.append(1.0 if has_fn else 0.0)
            item_w.append(w)

        return {
            "n_items": len(subset),
            "n_gt_slots": len(gt_inv_f),
            "gt_noise_invalid_rate": _weighted_rate(gt_inv_f, gt_w),
            "gt_unknown_rate": _weighted_rate(gt_unk_f, gt_w),
            "n_nongt_slots": len(nongt_val_f),
            "hidden_fn_slot_rate": _weighted_rate(nongt_val_f, nongt_w),
            "nongt_unknown_rate": _weighted_rate(nongt_unk_f, nongt_w),
            "item_any_hidden_fn_rate": _weighted_rate(item_has_fn_f, item_w),
            "by_dataset": dict(sorted(by_ds.items())),
        }

    return {
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        "all_e18_items_unweighted": _summarize(items_e18, use_weights=False),
        "probability_sample_weighted": _summarize(prob_items, use_weights=True),
        "probability_sample_unweighted": _summarize(prob_items, use_weights=False),
    }


def _audit_e15_proxy(resolved_items: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items_e15 = [it for it in resolved_items.values() if "E15" in it.get("suite_tags", [])]
    by_ds: Dict[str, Any] = {}
    for ds_filter in ("all", "edir", "fashioniq"):
        sub = items_e15 if ds_filter == "all" else [it for it in items_e15 if it["dataset"] == ds_filter]
        abs_val_f: List[float] = []
        abs_unk_f: List[float] = []
        abs_w: List[float] = []
        pos_inv_f: List[float] = []
        pos_unk_f: List[float] = []
        pos_w: List[float] = []
        ep_contam = ep_cert = ep_unk = 0

        for it in sub:
            sc = (it.get("inclusion_prob_or_scope") or {}).get("E15", {})
            p_samp = float(sc.get("sampling_prob", 1.0) or 1.0)
            wt = 1.0 / max(p_samp, 1e-6)
            roles_by_cid = it.get("_slot_to_role_by_cid", {})
            cby = it["candidates_by_id"]

            for cid, c_rec in cby.items():
                role = roles_by_cid.get(cid, "")
                jst = c_rec["joint_status"]
                if role.endswith("_pos"):
                    pos_inv_f.append(1.0 if jst == "joint_invalid" else 0.0)
                    pos_unk_f.append(1.0 if jst == "unknown" else 0.0)
                    pos_w.append(wt)
                elif role.endswith("_absent_cand"):
                    abs_val_f.append(1.0 if jst == "joint_valid" else 0.0)
                    abs_unk_f.append(1.0 if jst == "unknown" else 0.0)
                    abs_w.append(wt)

            pool_abs = [str(c) for c in sc.get("pool_absent", []) if c in cby]
            if pool_abs:
                has_val = any(cby[c]["joint_status"] == "joint_valid" for c in pool_abs)
                has_unk = any(cby[c]["joint_status"] == "unknown" for c in pool_abs)
                if has_val:
                    ep_contam += 1
                elif has_unk:
                    ep_unk += 1
                else:
                    ep_cert += 1

        by_ds[ds_filter] = {
            "n_items": len(sub),
            "n_absent_slots": len(abs_val_f),
            "absent_fn_rate_unweighted": _weighted_rate(abs_val_f, [1.0] * len(abs_val_f)),
            "absent_fn_rate_weighted": _weighted_rate(abs_val_f, abs_w),
            "absent_unknown_rate_unweighted": _weighted_rate(abs_unk_f, [1.0] * len(abs_unk_f)),
            "n_pos_slots": len(pos_inv_f),
            "pos_gt_noise_invalid_rate": _weighted_rate(pos_inv_f, [1.0] * len(pos_inv_f)),
            "pos_unknown_rate": _weighted_rate(pos_unk_f, [1.0] * len(pos_unk_f)),
            "episodes_contaminated_absent_has_valid": ep_contam,
            "episodes_certified_all_absent_invalid": ep_cert,
            "episodes_unverified_unknown": ep_unk,
        }
    return {
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        **by_ds,
    }


def _audit_v05_proxy(resolved_items: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items_v05 = [it for it in resolved_items.values() if "V05" in it.get("suite_tags", [])]
    by_split: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "items": 0,
            "pos_slots": 0,
            "pos_joint_valid": 0,
            "pos_joint_invalid": 0,
            "pos_unknown": 0,
            "neg_slots": 0,
            "neg_joint_valid_fn": 0,
            "neg_unknown": 0,
            "neg_all_clauses_satisfied": 0,
            "state10_c1_satisfied": 0,
            "state10_total": 0,
            "state01_c0_satisfied": 0,
            "state01_total": 0,
        }
    )
    by_combo: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"items": 0, "pos_valid": 0, "pos_tot": 0, "neg_valid_fn": 0, "neg_tot": 0}
    )

    for it in items_v05:
        strata = it.get("sampling_stratum") or []
        sp_name = "train_single" if any("train_single" in s for s in strata) else (strata[0].replace("v05_", "") if strata else "unknown")
        combo = str(it.get("combination_id") or "unknown")
        roles_by_cid = it.get("_slot_to_role_by_cid", {})
        b_sp = by_split[sp_name]
        b_cm = by_combo[combo]
        b_sp["items"] += 1
        b_cm["items"] += 1

        for cid, c_rec in it["candidates_by_id"].items():
            role = roles_by_cid.get(cid, "")
            jst = c_rec["joint_status"]
            cl = c_rec["clause_status"]
            all_cl_sat = bool(cl) and all(v["status"] == "satisfied" for v in cl.values())
            is_pos = role in ("v2_v05_state_11", "v2_train_single_pos")

            if is_pos:
                b_sp["pos_slots"] += 1
                b_cm["pos_tot"] += 1
                if jst == "joint_valid":
                    b_sp["pos_joint_valid"] += 1
                    b_cm["pos_valid"] += 1
                elif jst == "joint_invalid":
                    b_sp["pos_joint_invalid"] += 1
                else:
                    b_sp["pos_unknown"] += 1
            else:
                b_sp["neg_slots"] += 1
                b_cm["neg_tot"] += 1
                if jst == "joint_valid":
                    b_sp["neg_joint_valid_fn"] += 1
                    b_cm["neg_valid_fn"] += 1
                elif jst == "unknown":
                    b_sp["neg_unknown"] += 1
                if all_cl_sat:
                    b_sp["neg_all_clauses_satisfied"] += 1
                if role == "v2_v05_state_10":
                    b_sp["state10_total"] += 1
                    if cl.get("c1", {}).get("status") == "satisfied":
                        b_sp["state10_c1_satisfied"] += 1
                elif role == "v2_v05_state_01":
                    b_sp["state01_total"] += 1
                    if cl.get("c0", {}).get("status") == "satisfied":
                        b_sp["state01_c0_satisfied"] += 1

    # Check ontology entanglement (train_single / non-heldout captions vs heldout combos)
    heldout_combos = [("black", "long_sleeve"), ("white", "sleeveless"), ("blue", "printed"), ("red", "solid")]
    train_single_heldout_presence = {f"{c}+{s}": 0 for c, s in heldout_combos}
    try:
        from workbench.probes_v3.v05_repaired_v3 import extract_axis_values_proxy

        fiq_caps: Dict[str, List[str]] = defaultdict(list)
        fiq_cap_dir = REPO_ROOT / "data/FashionIQ/captions"
        if fiq_cap_dir.is_dir():
            for cat in ("dress", "shirt", "toptee"):
                for sp in ("train", "val"):
                    fp = fiq_cap_dir / f"cap.{cat}.{sp}.json"
                    if fp.is_file():
                        for r in json.loads(fp.read_text(encoding="utf-8")):
                            fiq_caps[str(r["target"])].extend(r["captions"])
        for it in items_v05:
            strata = it.get("sampling_stratum") or []
            if not any("train_single" in s for s in strata):
                continue
            for cid in it["candidates_by_id"]:
                ax = extract_axis_values_proxy(fiq_caps.get(cid, []), include_synonyms=True)
                cols = set() if ax["color"] == "unknown" else set(ax["color"])
                attrs = set()
                for ak in ("sleeve_length", "pattern"):
                    if ax[ak] != "unknown":
                        attrs.update(ax[ak])
                for hc, hs in heldout_combos:
                    if hc in cols and hs in attrs:
                        train_single_heldout_presence[f"{hc}+{hs}"] += 1
    except Exception:
        pass

    tot_neg = sum(v["neg_slots"] for v in by_split.values())
    tot_neg_fn = sum(v["neg_joint_valid_fn"] for v in by_split.values())
    tot_pos = sum(v["pos_slots"] for v in by_split.values())
    tot_pos_val = sum(v["pos_joint_valid"] for v in by_split.values())

    return {
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        "n_items": len(items_v05),
        "overall_pos_joint_valid_rate": (tot_pos_val / tot_pos) if tot_pos else None,
        "overall_neg_false_negative_rate": (tot_neg_fn / tot_neg) if tot_neg else None,
        "by_split": dict(sorted(by_split.items())),
        "by_combination": dict(sorted(by_combo.items())),
        "train_single_caption_heldout_combo_entanglement_hits": train_single_heldout_presence,
    }


GT_POSITIVE_ROLES = frozenset(
    {
        "v2_gt_pos",
        "v2_designated_pos",
        "v2_fiq_state_11",
        "v2_v05_state_11",
        "v2_train_single_pos",
        "e15_edir_pos",
        "e15_fiq_pos",
        "11_both_ok",
    }
)


def _compute_gt_role_clause_vs_preservation_breakdown(
    resolved_items_for_audits: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute dataset-level GT-role `clause_only_satisfied` vs `preservation_satisfied` vs `joint_valid` breakdown."""

    def _new_bucket() -> Dict[str, int]:
        return {
            "n_slots": 0,
            "clause_only_satisfied": 0,
            "preservation_satisfied": 0,
            "joint_valid": 0,
            "joint_invalid": 0,
            "joint_unknown": 0,
            "clause_ok_but_pres_failed": 0,
        }

    def _finalize_bucket(b: Dict[str, int]) -> Dict[str, Any]:
        n = b["n_slots"]
        return {
            **b,
            "clause_only_satisfied_rate": (b["clause_only_satisfied"] / n) if n else None,
            "preservation_satisfied_rate": (b["preservation_satisfied"] / n) if n else None,
            "joint_valid_rate": (b["joint_valid"] / n) if n else None,
            "clause_ok_but_pres_failed_rate": (b["clause_ok_but_pres_failed"] / n) if n else None,
        }

    by_ds: Dict[str, Dict[str, int]] = defaultdict(_new_bucket)
    by_ds_role: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(_new_bucket))

    for it in resolved_items_for_audits.values():
        ds = str(it.get("dataset", "unknown"))
        roles_by_cid = it.get("_slot_to_role_by_cid", {})
        for cid, c_rec in it["candidates_by_id"].items():
            role = roles_by_cid.get(cid, "")
            if role not in GT_POSITIVE_ROLES:
                continue
            cl_vals = [
                v["status"]
                for v in c_rec.get("clause_status", {}).values()
                if v["status"] != "not_applicable"
            ]
            pr_vals = [
                p["status"]
                for p in c_rec.get("preservation_status", [])
                if p["status"] != "not_applicable"
            ]
            cl_ok = bool(cl_vals) and all(s == "satisfied" for s in cl_vals)
            pr_ok = all(s == "satisfied" for s in pr_vals) if pr_vals else True
            jst = c_rec["joint_status"]

            for target in (by_ds[ds], by_ds_role[ds][role]):
                target["n_slots"] += 1
                if cl_ok:
                    target["clause_only_satisfied"] += 1
                if pr_ok:
                    target["preservation_satisfied"] += 1
                if jst == "joint_valid":
                    target["joint_valid"] += 1
                elif jst == "joint_invalid":
                    target["joint_invalid"] += 1
                else:
                    target["joint_unknown"] += 1
                if cl_ok and not pr_ok:
                    target["clause_ok_but_pres_failed"] += 1

    return {
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        "gt_positive_roles_included": sorted(GT_POSITIVE_ROLES),
        "fashioniq_multi_sku_nuance_note": (
            "FashionIQ candidate pools (especially v2_fiq_state_11, v2_v05_state_11, v2_train_single_pos, "
            "and catalog-paired v2_gt_pos / e15_fiq_pos) pair distinct catalog SKUs rather than pixel-level "
            "edits of the reference image. Consequently, positive SKUs frequently satisfy all requested "
            "textual modification clauses (`clause_only_satisfied`) while failing strict reference-SKU "
            "preservation (`preservation_satisfied`, e.g. unrequested garment cut, collar, fabric, or model "
            "pose differences), causing `joint_valid` to sit sharply below `clause_only_satisfied`."
        ),
        "by_dataset": {ds: _finalize_bucket(b) for ds, b in sorted(by_ds.items())},
        "by_dataset_and_role": {
            ds: {role: _finalize_bucket(b) for role, b in sorted(rmap.items())}
            for ds, rmap in sorted(by_ds_role.items())
        },
    }


def _export_human_escalation_queue(
    out_dir: Path,
    escalation_rows: Sequence[Dict[str, Any]],
    blind_by_id: Dict[str, Dict[str, Any]],
    unblind_items: Dict[str, Any],
    resolver: OriginalImageResolver,
    *,
    csv_filename: str = "human_escalation_queue_v3.csv",
    html_filename: str = "human_escalation_queue_v3.html",
    images_subdir: str = "escalation_images",
    include_tier3_columns: bool = False,
    include_tier4_columns: bool = False,
    clean_images_dir: bool = False,
) -> Dict[str, Any]:
    """Write blind human escalation queue CSV + self-contained HTML with EXIF-stripped thumbnails."""
    csv_path = out_dir / csv_filename
    html_path = out_dir / html_filename
    esc_img_dir = out_dir / images_subdir
    esc_img_dir.mkdir(parents=True, exist_ok=True)
    if clean_images_dir:
        for old_img in esc_img_dir.glob("*.jpg"):
            old_img.unlink()

    fieldnames = [
        "item_id",
        "candidate_slot",
        "ref_image_rel",
        "candidate_image_rel",
        "prompt_text",
        "n_clauses",
        "clause_texts_json",
        "preservation_requirements_json",
        "rater_id",
        "clause_status_json",
        "preservation_status_json",
        "entity_binding_status",
        "entity_binding_notes",
        "category_field",
        "confidence",
        "timestamp",
        "notes",
        "escalation_priority",
        "escalation_reasons",
        "tier1_joint_status",
        "tier2_joint_status",
        "tier1_summary",
        "tier2_summary",
    ]
    if include_tier3_columns:
        fieldnames.extend(["tier3_joint_status", "tier3_summary"])
    if include_tier4_columns:
        fieldnames.extend(["tier4_joint_status", "tier4_summary"])

    csv_records: List[Dict[str, Any]] = []
    cards_html: List[str] = []
    rendered_refs: set = set()

    prio_rank = {"HIGH": 0, "MEDIUM": 1}
    sorted_rows = sorted(
        escalation_rows,
        key=lambda r: (prio_rank.get(r["priority"], 9), r["item_id"], r["candidate_slot"]),
    )

    for row in sorted_rows:
        iid = row["item_id"]
        slot = row["candidate_slot"]
        b_it = blind_by_id[iid]
        uk = unblind_items[iid]
        ds = uk["dataset"]
        qid = str(uk["query_id"])
        cand_rel_map = {c["slot"]: c["image_rel"] for c in b_it["candidates"]}

        ref_thumb_name = f"{iid}_REF.jpg"
        cand_thumb_name = f"{iid}_CAND_{slot}.jpg"
        ref_rel_html = f"{images_subdir}/{ref_thumb_name}"
        cand_rel_html = f"{images_subdir}/{cand_thumb_name}"

        if iid not in rendered_refs:
            rsrc, _ = resolver.resolve_image(
                dataset=ds,
                query_id=qid,
                image_id=str(uk["ref_id"]),
                is_ref=True,
                blind_rel=b_it["ref_image_rel"],
            )
            _render_labeled_single_image(
                rsrc, esc_img_dir / ref_thumb_name, "REFERENCE IMAGE (REF)", max_side=384, quality=88
            )
            rendered_refs.add(iid)

        csrc, _ = resolver.resolve_image(
            dataset=ds,
            query_id=qid,
            image_id=str(uk["slot_to_candidate_id"][slot]),
            is_ref=False,
            blind_rel=cand_rel_map[slot],
        )
        _render_labeled_single_image(
            csrc, esc_img_dir / cand_thumb_name, f"CANDIDATE {slot}", max_side=384, quality=88
        )

        pres_reqs = b_it.get("preservation_prompts", [])
        csv_rec = {
            "item_id": iid,
            "candidate_slot": slot,
            "ref_image_rel": b_it["ref_image_rel"],
            "candidate_image_rel": cand_rel_map[slot],
            "prompt_text": b_it["prompt_text"],
            "n_clauses": len(b_it["clauses"]),
            "clause_texts_json": json.dumps(b_it["clauses"], ensure_ascii=False),
            "preservation_requirements_json": json.dumps(pres_reqs, ensure_ascii=False),
            "rater_id": "",
            "clause_status_json": "",
            "preservation_status_json": "",
            "entity_binding_status": "",
            "entity_binding_notes": "",
            "category_field": "",
            "confidence": "",
            "timestamp": "",
            "notes": "",
            "escalation_priority": row["priority"],
            "escalation_reasons": "; ".join(row["reasons"]),
            "tier1_joint_status": row["tier1_joint_status"],
            "tier2_joint_status": row["tier2_joint_status"] or "",
            "tier1_summary": row["tier1_summary"],
            "tier2_summary": row["tier2_summary"],
        }
        if include_tier3_columns:
            csv_rec["tier3_joint_status"] = row.get("tier3_joint_status") or ""
            csv_rec["tier3_summary"] = row.get("tier3_summary") or "not_run"
        if include_tier4_columns:
            csv_rec["tier4_joint_status"] = row.get("tier4_joint_status") or ""
            csv_rec["tier4_summary"] = row.get("tier4_summary") or "not_run"
        csv_records.append(csv_rec)

        prio_cls = "high" if row["priority"] == "HIGH" else "medium"
        clauses_li = "".join(
            f"<li><b>{html.escape(c['clause_id'])}:</b> {html.escape(c['text'])}</li>" for c in b_it["clauses"]
        )
        pres_li = "".join(
            f"<li><b>P{idx}:</b> {html.escape(ptxt)}</li>" for idx, ptxt in enumerate(pres_reqs)
        )
        t3_verdict_html = ""
        if include_tier3_columns:
            t3_verdict_html = (
                f"\n    <div><b>Tier 3 (Astra 6 high):</b> "
                f"<code>{html.escape(row.get('tier3_joint_status') or 'not_run')}</code> — "
                f"{html.escape(row.get('tier3_summary') or 'not_run')}</div>"
            )
        t4_verdict_html = ""
        if include_tier4_columns:
            t4_verdict_html = (
                f"\n    <div><b>Tier 4 (Sol 6.1 pragmatic high):</b> "
                f"<code>{html.escape(row.get('tier4_joint_status') or 'not_run')}</code> — "
                f"{html.escape(row.get('tier4_summary') or 'not_run')}</div>"
            )
        cards_html.append(
            f"""
<div class="card" data-priority="{row['priority']}" data-search="{html.escape((iid + ' ' + slot + ' ' + b_it['prompt_text']).lower())}">
  <div class="card-head">
    <span class="badge {prio_cls}">{row['priority']}</span>
    <span class="meta"><b>{html.escape(iid)}</b> &middot; Slot <b>{html.escape(slot)}</b></span>
    <span class="reasons">{html.escape('; '.join(row['reasons']))}</span>
  </div>
  <div class="prompt-box">
    <div><b>Instruction:</b> {html.escape(b_it['prompt_text'])}</div>
    <ul>{clauses_li}</ul>
    <div><b>Preservation:</b></div>
    <ul>{pres_li}</ul>
  </div>
  <div class="imgs">
    <figure><img src="{html.escape(ref_rel_html)}" loading="lazy" alt="REF"><figcaption>REF</figcaption></figure>
    <figure><img src="{html.escape(cand_rel_html)}" loading="lazy" alt="CAND {html.escape(slot)}"><figcaption>CAND {html.escape(slot)}</figcaption></figure>
  </div>
  <div class="verdicts">
    <div><b>Tier 1 (Terra 6.1 high):</b> <code>{html.escape(row['tier1_joint_status'])}</code> — {html.escape(row['tier1_summary'])}</div>
    <div><b>Tier 2 (Sol 6.1 high):</b> <code>{html.escape(row['tier2_joint_status'] or 'not_run')}</code> — {html.escape(row['tier2_summary'])}</div>{t3_verdict_html}{t4_verdict_html}
  </div>
</div>"""
        )

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_records)

    n_high = sum(1 for r in sorted_rows if r["priority"] == "HIGH")
    n_med = sum(1 for r in sorted_rows if r["priority"] == "MEDIUM")
    body_content = "".join(cards_html) if cards_html else "<p class='empty'>0 slots escalated to human queue.</p>"
    if include_tier4_columns:
        queue_label = "Post-Tier-4 Pragmatic Residual Human Escalation Queue"
    elif include_tier3_columns:
        queue_label = "Post-Tier-3 Residual Human Escalation Queue"
    else:
        queue_label = "Blind Human Escalation Queue"
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{queue_label} v3 ({DIAGNOSTIC_WATERMARK})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #f5f6f8; color: #1b1f24; }}
  .banner {{ background: #fff3cd; border: 1px solid #d4a72c; padding: 12px 16px; border-radius: 6px; margin-bottom: 16px; }}
  .controls {{ display: flex; gap: 10px; align-items: center; margin-bottom: 16px; flex-wrap: wrap; }}
  .controls button {{ padding: 6px 12px; border: 1px solid #cbd5e1; background: #fff; border-radius: 5px; cursor: pointer; font-weight: 600; }}
  .controls input {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 5px; min-width: 240px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 14px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  .card-head {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }}
  .badge {{ padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: 700; color: #fff; }}
  .badge.high {{ background: #cf222e; }}
  .badge.medium {{ background: #bf8700; }}
  .reasons {{ color: #57606a; font-size: 13px; }}
  .prompt-box {{ background: #f6f8fa; padding: 10px; border-radius: 6px; font-size: 13px; margin-bottom: 10px; }}
  .prompt-box ul {{ margin: 4px 0 6px 20px; padding: 0; }}
  .imgs {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 10px; }}
  figure {{ margin: 0; text-align: center; }}
  figure img {{ max-height: 360px; border: 1px solid #d0d7de; border-radius: 4px; }}
  figcaption {{ font-size: 12px; color: #57606a; margin-top: 4px; }}
  .verdicts {{ font-size: 13px; line-height: 1.5; border-top: 1px solid #eaeef2; padding-top: 8px; }}
  .empty {{ padding: 24px; background: #fff; border-radius: 8px; border: 1px solid #d0d7de; }}
</style>
</head>
<body>
<div class="banner">
  <b>{DIAGNOSTIC_WATERMARK}</b><br>
  {queue_label}: Total=<b>{len(sorted_rows)}</b> slots (HIGH=<b>{n_high}</b>, MEDIUM=<b>{n_med}</b>).
  Fill blank columns in <code>{html.escape(csv_filename)}</code> for escalated slots.
</div>
<div class="controls">
  <button onclick="filterCards('ALL')">All ({len(sorted_rows)})</button>
  <button onclick="filterCards('HIGH')">HIGH ({n_high})</button>
  <button onclick="filterCards('MEDIUM')">MEDIUM ({n_med})</button>
  <input id="q" type="search" placeholder="Filter by item_id, slot, or prompt..." oninput="applyFilters()">
</div>
<div id="cards">{body_content}</div>
<script>
let activePrio = 'ALL';
function filterCards(p) {{ activePrio = p; applyFilters(); }}
function applyFilters() {{
  const q = (document.getElementById('q').value || '').toLowerCase();
  for (const el of document.querySelectorAll('.card')) {{
    const pOk = activePrio === 'ALL' || el.dataset.priority === activePrio;
    const qOk = !q || (el.dataset.search || '').includes(q);
    el.style.display = (pOk && qOk) ? '' : 'none';
  }}
}}
</script>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return {
        "csv_path": str(csv_path),
        "html_path": str(html_path),
        "images_dir": str(esc_img_dir),
        "n_total": len(sorted_rows),
        "n_high": n_high,
        "n_medium": n_med,
    }


def _summarize_cand_verdict(c: Dict[str, Any]) -> str:
    cls = ",".join(f"{x['clause_id']}={x['status']}({x['confidence']})" for x in c["clause_verdicts"])
    prs = ",".join(f"p{x['requirement_idx']}={x['status']}({x['confidence']})" for x in c["preservation_verdicts"])
    return (
        f"clauses=[{cls}] pres=[{prs}] eb={c['entity_binding_status']}({c['entity_binding_confidence']}) "
        f"conf={c['overall_confidence']} esc={c['needs_escalation']} | {c['brief_rationale']}"
    )


def _render_diagnostic_report_md(agg_payload: Dict[str, Any]) -> str:
    cal = agg_payload["inter_model_and_escalation"]
    esc12 = cal["escalation_tier1_to_tier2"]
    im = cal["inter_model_terra_vs_sol"]
    im32 = cal.get("inter_model_astra_vs_sol", {})
    im31 = cal.get("inter_model_astra_vs_terra", {})
    im43 = cal.get("inter_model_tier4_pragmatic_vs_astra", {})
    im42 = cal.get("inter_model_tier4_pragmatic_vs_sol_strict", {})
    res3 = cal.get("tier3_resolution_breakdown", {})
    res4 = cal.get("tier4_pragmatic_resolution_breakdown", {})
    dec_counts = cal.get("deciding_tier_slot_counts", {})
    hq = agg_payload["human_escalation_queue"]
    post_hq = agg_payload.get("human_escalation_queue_post_tier3")
    post4_hq = agg_payload.get("human_escalation_queue_post_tier4")
    e18 = agg_payload["suite_audits"]["e18_v08"]["all_e18_items_unweighted"]
    e15 = agg_payload["suite_audits"]["e15"]["all"]
    v05 = agg_payload["suite_audits"]["v05"]
    gt_bd = agg_payload.get("gt_role_clause_vs_preservation", {})

    def _fmt(v: Any) -> str:
        if v is None:
            return "N/A"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    has_t4_slots = cal.get("tier4_slots_completed", 0) > 0
    dec_line = (
        f"- Deciding tier slot counts (`Sol-Pragmatic > Astra > Sol > Terra`): "
        f"Tier4=**{dec_counts.get('tier4_sol_61_pragmatic_high', 0)}**, "
        f"Tier3=**{dec_counts.get('tier3_astra_6_high', 0)}**, "
        f"Tier2=**{dec_counts.get('tier2_sol_61_high', 0)}**, "
        f"Tier1=**{dec_counts.get('tier1_terra_61_high', 0)}**"
        if has_t4_slots
        else (
            f"- Deciding tier slot counts (`Astra > Sol > Terra`): "
            f"Tier3=**{dec_counts.get('tier3_astra_6_high', 0)}**, "
            f"Tier2=**{dec_counts.get('tier2_sol_61_high', 0)}**, "
            f"Tier1=**{dec_counts.get('tier1_terra_61_high', 0)}**"
        )
    )

    lines = [
        f"# VLM-Proxy Diagnostic Report (v3)",
        "",
        f"> [!WARNING]",
        f"> **{DIAGNOSTIC_WATERMARK}**",
        f"> All labels carry `label_source = \"{PROXY_LABEL_SOURCE}\"`. Never treat these proxy diagnostics as human ground truth or copy them into `validated_labels_v3.json`.",
        "",
        "## 1. Coverage, Escalation & Inter-Model Agreement (Tier 1 & Tier 2)",
        f"- Tier 1 completed: **{cal['tier1_items_completed']}** items / **{cal['tier1_slots_completed']}** slots",
        f"- Tier 2 completed: **{cal['tier2_items_completed']}** items / **{cal['tier2_slots_completed']}** slots",
        dec_line,
        f"- Tier 1 -> Tier 2 escalation: **{esc12['slots_flagged_total']} / {cal['tier1_slots_completed']}** slots ({_fmt(esc12['slot_rate_total'])}), uncertainty={esc12['slots_uncertainty_only']}, audit_only={esc12['slots_audit_only']}, both={esc12['slots_both_uncertainty_and_audit']}",
        f"- Tier 2 -> Tier 3 Escalation queue (`human_escalation_queue_v3.csv`): **{hq['n_total']}** slots (HIGH=**{hq['n_high']}**, MEDIUM=**{hq['n_medium']}**)",
        f"- 10% Blind Calibration Audit (`Terra` vs `Sol` `joint_status`): n={im['calibration_audit_10pct_all']['joint_status']['n_slots']}, agree={_fmt(im['calibration_audit_10pct_all']['joint_status']['percent_agreement'])}, kappa={_fmt(im['calibration_audit_10pct_all']['joint_status']['cohens_kappa'])}",
        f"- 10% Blind Audit (`Terra` high-confidence silent check): n={im['calibration_audit_terra_high_conf_silent_check']['n_slots']}, agree={_fmt(im['calibration_audit_terra_high_conf_silent_check']['percent_agreement'])}, kappa={_fmt(im['calibration_audit_terra_high_conf_silent_check']['cohens_kappa'])}",
        f"- Escalated Uncertainty Hard Cases (`Terra` vs `Sol` `joint_status`): n={im['escalated_uncertainty_hard_cases']['joint_status']['n_slots']}, agree={_fmt(im['escalated_uncertainty_hard_cases']['joint_status']['percent_agreement'])}, kappa={_fmt(im['escalated_uncertainty_hard_cases']['joint_status']['cohens_kappa'])}",
        "",
        "## 2. Tier-3 Adjudication (`gpt-6-astra` High)",
    ]
    if cal.get("tier3_slots_completed", 0) > 0:
        a_sol_all = (im32.get("all_tier3_escalated_slots") or {}).get("joint_status", {})
        a_sol_bin = (im32.get("all_tier3_escalated_slots") or {}).get("binary_valid_vs_not", {})
        a_ter_all = (im31.get("all_tier3_escalated_slots") or {}).get("joint_status", {})
        a_ter_bin = (im31.get("all_tier3_escalated_slots") or {}).get("binary_valid_vs_not", {})
        tb = im32.get("medium_disagreement_tiebreak", {})
        lines.extend(
            [
                f"- Tier 3 completed: **{cal.get('tier3_items_completed', 0)}** items / **{cal.get('tier3_slots_completed', 0)}** slots",
                (
                    f"- Escalated slots resolution (`{res3.get('tier3_judged_escalated_slots', 0)} / {res3.get('tier2_escalated_slots', 0)}` judged): "
                    f"resolved cleanly to `high` confidence = **{res3.get('resolved_cleanly_total', 0)}** ({_fmt(res3.get('resolved_cleanly_rate'))}; "
                    f"`joint_valid`={res3.get('resolved_cleanly_joint_valid', 0)}, `joint_invalid`={res3.get('resolved_cleanly_joint_invalid', 0)}), "
                    f"still uncertain = **{res3.get('still_uncertain_total', 0)}** ({_fmt(res3.get('still_uncertain_rate'))}), "
                    f"pending Tier 3 = **{res3.get('pending_tier3_slots', 0)}**"
                ),
                (
                    f"- Residual post-Tier-3 human queue (`human_escalation_queue_post_tier3_v3.csv`): "
                    f"**{(post_hq or {}).get('n_total', res3.get('residual_human_queue_total', 0))}** unresolvable/pending slots "
                    f"(HIGH=**{(post_hq or {}).get('n_high', 0)}**, MEDIUM=**{(post_hq or {}).get('n_medium', 0)}**)"
                ),
                (
                    f"- `Astra` vs `Sol` on Tier-3 escalated slots: "
                    f"`joint_status` n={a_sol_all.get('n_slots', 0)}, agree={_fmt(a_sol_all.get('percent_agreement'))}, kappa={_fmt(a_sol_all.get('cohens_kappa'))}; "
                    f"`binary_valid` agree={_fmt(a_sol_bin.get('percent_agreement'))}, kappa={_fmt(a_sol_bin.get('cohens_kappa'))}"
                ),
                (
                    f"- `Astra` vs `Terra` on Tier-3 escalated slots: "
                    f"`joint_status` n={a_ter_all.get('n_slots', 0)}, agree={_fmt(a_ter_all.get('percent_agreement'))}, kappa={_fmt(a_ter_all.get('cohens_kappa'))}; "
                    f"`binary_valid` agree={_fmt(a_ter_bin.get('percent_agreement'))}, kappa={_fmt(a_ter_bin.get('cohens_kappa'))}"
                ),
                (
                    f"- `MEDIUM` disagreement tie-break (`Astra` vs `Sol`/`Terra`): "
                    f"n={tb.get('n_slots', 0)}, agreed_with_Sol={tb.get('astra_agreed_with_sol', 0)}, "
                    f"agreed_with_Terra={tb.get('astra_agreed_with_terra', 0)}, neither={tb.get('astra_agreed_with_neither', 0)}"
                ),
            ]
        )
        for prio in ("HIGH", "MEDIUM"):
            bp = (res3.get("by_tier2_priority") or {}).get(prio, {})
            if bp.get("total", 0) > 0:
                lines.append(
                    f"  - Tier-2 `{prio}` slots ({bp['total']}): judged={bp['judged']}, "
                    f"resolved_cleanly={bp['resolved_cleanly']} ({_fmt(bp.get('resolution_rate'))}; "
                    f"valid={bp['resolved_joint_valid']}, invalid={bp['resolved_joint_invalid']}), "
                    f"still_uncertain={bp['still_uncertain']}, pending={bp['pending_tier3']}"
                )
    else:
        lines.append("- Tier 3 (`gpt-6-astra` high) has not been executed yet (`0` slots completed).")

    lines.extend(
        [
            "",
            "## 2b. Tier-4 Pragmatic Resolution (`gpt-6.1-sol high`, relaxed human-like rubric)",
        ]
    )
    if has_t4_slots:
        p4_a_all = (im43.get("all_tier4_judged_slots") or {}).get("joint_status", {})
        p4_a_bin = (im43.get("all_tier4_judged_slots") or {}).get("binary_valid_vs_not", {})
        p4_s_all = (im42.get("all_tier4_judged_slots") or {}).get("joint_status", {})
        p4_s_bin = (im42.get("all_tier4_judged_slots") or {}).get("binary_valid_vs_not", {})
        trans = res4.get("tier3_to_tier4_joint_transitions") or {}
        trans_str = ", ".join(f"`{k}`={v}" for k, v in sorted(trans.items())) if trans else "none"
        lines.extend(
            [
                f"- Tier 4 Pragmatic completed: **{cal.get('tier4_items_completed', 0)}** items / **{cal.get('tier4_slots_completed', 0)}** slots (`mode=tier3_zoom`, blind `STATIC_PRAGMATIC_PROMPT_PREFIX`)",
                (
                    f"- Residual post-Tier-3 slots resolution (`{res4.get('tier4_judged_residual_slots', 0)} / {res4.get('post_tier3_residual_slots', 0)}` judged across `{res4.get('post_tier3_residual_items', 0)}` items): "
                    f"resolved cleanly to `high` confidence = **{res4.get('resolved_cleanly_total', 0)}** ({_fmt(res4.get('resolved_cleanly_rate'))}; "
                    f"`joint_valid`={res4.get('resolved_cleanly_joint_valid', 0)}, `joint_invalid`={res4.get('resolved_cleanly_joint_invalid', 0)}), "
                    f"still unobservable/uncertain = **{res4.get('still_uncertain_total', 0)}** ({_fmt(res4.get('still_uncertain_rate'))}; "
                    f"`unknown` joint={res4.get('still_unknown_joint', 0)}, conf!=high={res4.get('still_low_or_med_conf', 0)}, needs_esc={res4.get('still_needs_escalation', 0)}), "
                    f"pending Tier 4 = **{res4.get('pending_tier4_slots', 0)}**"
                ),
                (
                    f"- Residual post-Tier-4 human queue (`human_escalation_queue_post_tier4_v3.csv`): "
                    f"**{(post4_hq or {}).get('n_total', res4.get('residual_human_queue_post_tier4_total', 0))}** unobservable/pending slots "
                    f"(HIGH=**{(post4_hq or {}).get('n_high', 0)}**, MEDIUM=**{(post4_hq or {}).get('n_medium', 0)}**)"
                ),
                (
                    f"- `Tier-4 Pragmatic Sol` vs `Tier-3 Astra` on residual slots: "
                    f"`joint_status` n={p4_a_all.get('n_slots', 0)}, agree={_fmt(p4_a_all.get('percent_agreement'))}, kappa={_fmt(p4_a_all.get('cohens_kappa'))}; "
                    f"`binary_valid` agree={_fmt(p4_a_bin.get('percent_agreement'))}, kappa={_fmt(p4_a_bin.get('cohens_kappa'))}"
                ),
                (
                    f"- `Tier-4 Pragmatic Sol` vs `Tier-2 Strict Sol` on residual slots: "
                    f"`joint_status` n={p4_s_all.get('n_slots', 0)}, agree={_fmt(p4_s_all.get('percent_agreement'))}, kappa={_fmt(p4_s_all.get('cohens_kappa'))}; "
                    f"`binary_valid` agree={_fmt(p4_s_bin.get('percent_agreement'))}, kappa={_fmt(p4_s_bin.get('cohens_kappa'))}"
                ),
                f"- `Tier-3 -> Tier-4` joint transitions: {trans_str}",
            ]
        )
        for t3_st in ("unknown", "joint_invalid", "joint_valid", "not_run"):
            bt3 = (res4.get("by_tier3_joint_status") or {}).get(t3_st, {})
            if bt3.get("total", 0) > 0:
                lines.append(
                    f"  - Prior Tier-3 `{t3_st}` slots ({bt3['total']}): judged={bt3['judged']}, "
                    f"resolved_cleanly={bt3['resolved_cleanly']} ({_fmt(bt3.get('resolution_rate'))}; "
                    f"valid={bt3['resolved_joint_valid']}, invalid={bt3['resolved_joint_invalid']}), "
                    f"still_uncertain={bt3['still_uncertain']} (unknown_joint={bt3['still_unknown_joint']}), pending={bt3['pending_tier4']}"
                )
    else:
        lines.append("- Tier 4 Pragmatic (`gpt-6.1-sol high`) has not been executed yet (`0` slots completed).")

    lines.extend(
        [
            "",
            "## 3. Suite Audits (VLM-Judge Proxy Diagnostic Only)",
            f"- **E18_V08 (`{e18['n_items']}` items):** GT-noise invalid rate = `{_fmt(e18['gt_noise_invalid_rate'])}`, Hidden FN slot rate = `{_fmt(e18['hidden_fn_slot_rate'])}`, Item any-FN rate = `{_fmt(e18['item_any_hidden_fn_rate'])}`",
            f"- **V05 (`{v05['n_items']}` items):** Pos `joint_valid` rate = `{_fmt(v05['overall_pos_joint_valid_rate'])}`, Neg false-negative rate = `{_fmt(v05['overall_neg_false_negative_rate'])}`",
            f"- **E15 (`{e15['n_items']}` items):** Absent pool FN rate = `{_fmt(e15['absent_fn_rate_unweighted'])}`, Contaminated absent episodes = `{e15['episodes_contaminated_absent_has_valid']}`, Certified absent episodes = `{e15['episodes_certified_all_absent_invalid']}`",
            "",
            "## 4. Dataset-Level GT-Role Breakdown: Clause Satisfaction vs. Preservation vs. Joint Validity",
            "| Dataset | GT Role | Slots | Clause-Only Satisfied | Preservation Satisfied | Joint Valid | Clause OK / Pres Failed |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    by_ds = gt_bd.get("by_dataset") or {}
    by_ds_role = gt_bd.get("by_dataset_and_role") or {}
    for ds, ds_stats in sorted(by_ds.items()):
        lines.append(
            f"| **{ds}** | *(all GT roles)* | {ds_stats['n_slots']} | "
            f"{ds_stats['clause_only_satisfied']} ({_fmt(ds_stats['clause_only_satisfied_rate'])}) | "
            f"{ds_stats['preservation_satisfied']} ({_fmt(ds_stats['preservation_satisfied_rate'])}) | "
            f"{ds_stats['joint_valid']} ({_fmt(ds_stats['joint_valid_rate'])}) | "
            f"{ds_stats['clause_ok_but_pres_failed']} ({_fmt(ds_stats['clause_ok_but_pres_failed_rate'])}) |"
        )
        for role, r_stats in sorted((by_ds_role.get(ds) or {}).items()):
            lines.append(
                f"| {ds} | `{role}` | {r_stats['n_slots']} | "
                f"{r_stats['clause_only_satisfied']} ({_fmt(r_stats['clause_only_satisfied_rate'])}) | "
                f"{r_stats['preservation_satisfied']} ({_fmt(r_stats['preservation_satisfied_rate'])}) | "
                f"{r_stats['joint_valid']} ({_fmt(r_stats['joint_valid_rate'])}) | "
                f"{r_stats['clause_ok_but_pres_failed']} ({_fmt(r_stats['clause_ok_but_pres_failed_rate'])}) |"
            )
    if gt_bd.get("fashioniq_multi_sku_nuance_note"):
        lines.extend(
            [
                "",
                f"> [!NOTE]",
                f"> **FashionIQ Multi-SKU Preservation Nuance:** {gt_bd['fashioniq_multi_sku_nuance_note']}",
            ]
        )

    lines.extend(
        [
            "",
            "## 5. Locked Candidate Banks Diagnostic Summary (`0` GPU Calls)",
            "| Model / Arm | E08 EDIR CondDrop (Point) | E08 FIQ CondDrop (Point) | V04 EDIR SoftMin-Mean | V04 FIQ SoftMin-Mean | F26 BothOK |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mkey, res in sorted((agg_payload.get("locked_banks_aggregation", {}).get("by_model_arm") or {}).items()):
        ed_cd = res.get("e08_edir_test", {}).get("conditional_joint_drop", {}).get("point_verified")
        fq_cd = res.get("e08_fiq_4state", {}).get("conditional_joint_drop", {}).get("point_verified")
        v4_ed = res.get("v04_edir", {}).get("paired_contrasts", {}).get("soft_min_minus_mean", {}).get("delta_exact_all_at1", {}).get("mean")
        v4_fq = res.get("v04_fiq", {}).get("paired_contrasts", {}).get("soft_min_minus_mean", {}).get("delta_exact_all_at1", {}).get("mean")
        f26_tot = res.get("f26_pinpoint", {}).get("n_labeled") or 0
        f26_ok = res.get("f26_pinpoint", {}).get("counts", {}).get("both_ok", 0)
        f26_rate = (f26_ok / f26_tot) if f26_tot else None
        lines.append(f"| `{mkey}` | {_fmt(ed_cd)} | {_fmt(fq_cd)} | {_fmt(v4_ed)} | {_fmt(v4_fq)} | {_fmt(f26_rate)} |")
    return "\n".join(lines) + "\n"


def run_vlm_proxy_aggregation(
    *,
    pack_dir: Path,
    key_path: Path,
    banks_dir: Path,
    out_dir: Path,
    audit_rate: float = 0.10,
    audit_seed: int = CALIBRATION_AUDIT_SEED,
    skip_tier2: bool = False,
) -> Dict[str, Any]:
    """Merge Tier 4 > Tier 3 > Tier 2 > Tier 1 proxy verdicts, run zero-GPU diagnostics, and export residual queue."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blind_items = _load_jsonl(Path(pack_dir) / "items_blind.jsonl")
    blind_by_id = {it["item_id"]: it for it in blind_items}
    uk_raw = json.loads(Path(key_path).read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)

    t1_records = _load_existing_jsonl_by_item(out_dir / "tier1_terra_61_high.jsonl")
    t2_records = _load_existing_jsonl_by_item(out_dir / "tier2_sol_61_high.jsonl")
    t3_path = out_dir / "tier3_astra_6_high.jsonl"
    has_tier3 = t3_path.is_file()
    t3_records = _load_existing_jsonl_by_item(t3_path) if has_tier3 else {}
    t4_path = out_dir / "tier4_sol_61_pragmatic_high.jsonl"
    t4_done = _load_existing_jsonl_by_item(t4_path) if t4_path.is_file() else {}
    has_tier4 = bool(t4_done)

    audit_path = out_dir / "calibration_audit_ids.json"
    if audit_path.is_file():
        audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        audit_doc = compute_calibration_audit_payload(unblind_items, audit_rate=audit_rate, seed=audit_seed)
    audit_ids = set(audit_doc["item_ids"])

    resolved_items: Dict[str, Dict[str, Any]] = {}
    resolved_items_for_audits: Dict[str, Dict[str, Any]] = {}
    tier2_escalation_rows: List[Dict[str, Any]] = []
    post_tier3_escalation_rows: List[Dict[str, Any]] = []
    post_tier4_escalation_rows: List[Dict[str, Any]] = []
    n_slots_resolved = 0
    n_slots_unknown_joint = 0

    for iid, t1_rec in sorted(t1_records.items()):
        if iid not in unblind_items or iid not in blind_by_id:
            continue
        uk_it = unblind_items[iid]
        b_it = blind_by_id[iid]
        pres_prompts = b_it.get("preservation_prompts", [])
        slot_to_cid = uk_it["slot_to_candidate_id"]
        slot_to_role = uk_it.get("slot_to_role_in_v2", {})

        t1_cands = {c["candidate_slot"]: c for c in t1_rec["response"]["candidates"]}
        t2_rec = t2_records.get(iid)
        t2_cands = {c["candidate_slot"]: c for c in t2_rec["response"]["candidates"]} if t2_rec else {}
        t3_rec = t3_records.get(iid)
        t3_cands = {c["candidate_slot"]: c for c in t3_rec["response"]["candidates"]} if t3_rec else {}
        t4_rec = t4_done.get(iid)
        t4_cands = {c["candidate_slot"]: c for c in t4_rec["response"]["candidates"]} if t4_rec else {}

        cands_by_slot: Dict[str, Dict[str, Any]] = {}
        cands_by_id: Dict[str, Dict[str, Any]] = {}
        role_by_cid: Dict[str, str] = {}

        for slot, cid in sorted(slot_to_cid.items()):
            c1 = t1_cands.get(slot)
            if c1 is None:
                continue
            r1 = _verdict_to_v3_slot_record(
                item_id=iid,
                cand_verdict=c1,
                requested_category_change=t1_rec["response"]["requested_category_change"],
                preservation_prompts=pres_prompts,
                judge_model=t1_rec.get("model_slug", "gpt-6.1-terra"),
                judge_tier="tier1_terra_61_high",
                blind_slot_to_cid=slot_to_cid,
            )
            c2 = t2_cands.get(slot) if (t2_rec and not skip_tier2) else None
            r2 = (
                _verdict_to_v3_slot_record(
                    item_id=iid,
                    cand_verdict=c2,
                    requested_category_change=t2_rec["response"]["requested_category_change"],
                    preservation_prompts=pres_prompts,
                    judge_model=t2_rec.get("model_slug", "gpt-6.1-sol"),
                    judge_tier="tier2_sol_61_high",
                    blind_slot_to_cid=slot_to_cid,
                )
                if c2 is not None
                else None
            )
            c3 = t3_cands.get(slot)
            r3 = (
                _verdict_to_v3_slot_record(
                    item_id=iid,
                    cand_verdict=c3,
                    requested_category_change=t3_rec["response"]["requested_category_change"],
                    preservation_prompts=pres_prompts,
                    judge_model=t3_rec.get("model_slug", "gpt-6-astra"),
                    judge_tier="tier3_astra_6_high",
                    blind_slot_to_cid=slot_to_cid,
                )
                if c3 is not None
                else None
            )
            c4 = t4_cands.get(slot)
            r4 = (
                _verdict_to_v3_slot_record(
                    item_id=iid,
                    cand_verdict=c4,
                    requested_category_change=t4_rec["response"]["requested_category_change"],
                    preservation_prompts=pres_prompts,
                    judge_model=t4_rec.get("model_slug", "gpt-6.1-sol"),
                    judge_tier="tier4_sol_61_pragmatic_high",
                    blind_slot_to_cid=slot_to_cid,
                )
                if c4 is not None
                else None
            )

            # Merge precedence: Tier-4 Sol pragmatic > Astra 6 high (Tier 3) > Sol 6.1 high (Tier 2) > Terra 6.1 high (Tier 1)
            if r4 is not None:
                chosen = dict(r4)
                deciding_tier = "tier4_sol_61_pragmatic_high"
            elif r3 is not None:
                chosen = dict(r3)
                deciding_tier = "tier3_astra_6_high"
            elif r2 is not None:
                chosen = dict(r2)
                deciding_tier = "tier2_sol_61_high"
            else:
                chosen = dict(r1)
                deciding_tier = "tier1_terra_61_high"

            chosen["deciding_tier"] = deciding_tier
            chosen["tier1_joint_status"] = r1["joint_status"]
            chosen["tier2_joint_status"] = r2["joint_status"] if r2 is not None else None
            chosen["tier3_joint_status"] = r3["joint_status"] if r3 is not None else None
            chosen["tier4_joint_status"] = r4["joint_status"] if r4 is not None else None
            chosen["candidate_id"] = cid
            chosen["label_source"] = PROXY_LABEL_SOURCE

            n_slots_resolved += 1
            if chosen["joint_status"] == "unknown":
                n_slots_unknown_joint += 1
            cands_by_slot[slot] = chosen
            cands_by_id[cid] = chosen
            role_by_cid[cid] = slot_to_role.get(slot, "")

            esc = classify_tier3_human_escalation(
                c1,
                c2,
                tier1_joint=r1["joint_status"],
                tier2_joint=(r2["joint_status"] if r2 is not None else None),
                tier2_skipped=skip_tier2,
            )
            if esc is not None:
                t1_sum = _summarize_cand_verdict(c1)
                t2_sum = _summarize_cand_verdict(c2) if c2 is not None else "not_run"
                tier2_escalation_rows.append(
                    {
                        "item_id": iid,
                        "candidate_slot": slot,
                        "priority": esc["priority"],
                        "reasons": esc["reasons"],
                        "tier1_joint_status": r1["joint_status"],
                        "tier2_joint_status": r2["joint_status"] if r2 is not None else None,
                        "tier1_summary": t1_sum,
                        "tier2_summary": t2_sum,
                    }
                )
                if has_tier3 or has_tier4:
                    post_t3_row: Optional[Dict[str, Any]] = None
                    if r3 is None or c3 is None:
                        post_t3_row = {
                            "item_id": iid,
                            "candidate_slot": slot,
                            "priority": esc["priority"],
                            "reasons": ["tier3_not_run", *esc["reasons"]],
                            "tier1_joint_status": r1["joint_status"],
                            "tier2_joint_status": r2["joint_status"] if r2 is not None else None,
                            "tier3_joint_status": None,
                            "tier1_summary": t1_sum,
                            "tier2_summary": t2_sum,
                            "tier3_summary": "not_run",
                        }
                    else:
                        t3_uncertain = (
                            (r3["joint_status"] == "unknown")
                            or (c3["overall_confidence"] != "high")
                            or bool(c3["needs_escalation"])
                        )
                        if t3_uncertain:
                            t3_reasons = _slot_uncertainty_reasons(c3) or ["tier3_unknown_joint"]
                            post_t3_row = {
                                "item_id": iid,
                                "candidate_slot": slot,
                                "priority": "HIGH",
                                "reasons": [*t3_reasons, f"tier2_prio={esc['priority']}"],
                                "tier1_joint_status": r1["joint_status"],
                                "tier2_joint_status": r2["joint_status"] if r2 is not None else None,
                                "tier3_joint_status": r3["joint_status"],
                                "tier1_summary": t1_sum,
                                "tier2_summary": t2_sum,
                                "tier3_summary": _summarize_cand_verdict(c3),
                            }
                    if post_t3_row is not None:
                        post_tier3_escalation_rows.append(post_t3_row)
                        if has_tier4:
                            if r4 is None or c4 is None:
                                post_tier4_escalation_rows.append(
                                    {
                                        **post_t3_row,
                                        "reasons": ["tier4_not_run", *post_t3_row["reasons"]],
                                        "tier4_joint_status": None,
                                        "tier4_summary": "not_run",
                                    }
                                )
                            else:
                                t4_uncertain = (
                                    (r4["joint_status"] == "unknown")
                                    or (c4["overall_confidence"] != "high")
                                    or bool(c4["needs_escalation"])
                                )
                                if t4_uncertain:
                                    t4_reasons = _slot_uncertainty_reasons(c4) or ["tier4_unknown_joint"]
                                    post_tier4_escalation_rows.append(
                                        {
                                            **post_t3_row,
                                            "priority": "HIGH",
                                            "reasons": [
                                                *t4_reasons,
                                                f"tier3_joint={post_t3_row['tier3_joint_status'] or 'not_run'}",
                                            ],
                                            "tier4_joint_status": r4["joint_status"],
                                            "tier4_summary": _summarize_cand_verdict(c4),
                                        }
                                    )

        base_entry = {
            "item_id": iid,
            "suite_tags": uk_it["suite_tags"],
            "dataset": uk_it["dataset"],
            "query_id": uk_it["query_id"],
            "ref_id": uk_it["ref_id"],
            "episode_id": uk_it.get("episode_id"),
            "source_group_id": uk_it.get("source_group_id"),
            "combination_id": uk_it.get("combination_id"),
            "sampling_stratum": uk_it.get("sampling_stratum"),
            "inclusion_prob_or_scope": uk_it.get("inclusion_prob_or_scope"),
            "label_source": PROXY_LABEL_SOURCE,
            "candidates_by_id": cands_by_id,
            "candidates_by_slot": cands_by_slot,
        }
        resolved_items[iid] = base_entry
        resolved_items_for_audits[iid] = {**base_entry, "_slot_to_role_by_cid": role_by_cid}

    inter_stats = _compute_inter_model_and_escalation_stats(
        t1_records,
        t2_records,
        blind_by_id,
        audit_ids,
        audit_seed=audit_seed,
        t3_records=t3_records,
        t4_records=t4_done,
        skip_tier2=skip_tier2,
    )
    gt_role_breakdown = _compute_gt_role_clause_vs_preservation_breakdown(resolved_items_for_audits)

    resolved_payload = {
        "protocol_version": V3_PROTOCOL_VERSION,
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_status": PROXY_LABEL_SOURCE,
        "label_source": PROXY_LABEL_SOURCE,
        "n_raters": 4 if t4_done else (3 if t3_records else (2 if t2_records and not skip_tier2 else 1)),
        "n_items_total": len(unblind_items),
        "n_items_labeled": len(resolved_items),
        "n_slots_resolved": n_slots_resolved,
        "n_slots_unknown_joint": n_slots_unknown_joint,
        "inter_model_and_escalation": inter_stats,
        "items": resolved_items,
    }
    write_json_atomic(out_dir / "resolved_vlm_proxy_labels_v3.json", resolved_payload)

    banks_agg = aggregate_all_models_from_banks(Path(key_path), resolved_payload, Path(banks_dir))
    banks_agg["diagnostic_watermark"] = DIAGNOSTIC_WATERMARK
    banks_agg["label_source"] = PROXY_LABEL_SOURCE

    resolver = OriginalImageResolver(pack_dir=pack_dir)
    if has_tier3 or has_tier4:
        # Preserve human_escalation_queue_v3.{csv,html} as immutable Tier-2 -> Tier-3 input!
        if (out_dir / "human_escalation_queue_v3.csv").is_file():
            queue_info = {
                "csv_path": str(out_dir / "human_escalation_queue_v3.csv"),
                "html_path": str(out_dir / "human_escalation_queue_v3.html"),
                "n_total": len(tier2_escalation_rows),
                "n_high": sum(1 for r in tier2_escalation_rows if r["priority"] == "HIGH"),
                "n_medium": sum(1 for r in tier2_escalation_rows if r["priority"] == "MEDIUM"),
                "preserved_unmodified": True,
            }
        else:
            queue_info = _export_human_escalation_queue(
                out_dir, tier2_escalation_rows, blind_by_id, unblind_items, resolver
            )
        # Preserve human_escalation_queue_post_tier3_v3.{csv,html} when Tier-4 is present!
        if has_tier4 and (out_dir / "human_escalation_queue_post_tier3_v3.csv").is_file():
            post_tier3_queue_info = {
                "csv_path": str(out_dir / "human_escalation_queue_post_tier3_v3.csv"),
                "html_path": str(out_dir / "human_escalation_queue_post_tier3_v3.html"),
                "n_total": len(post_tier3_escalation_rows),
                "n_high": sum(1 for r in post_tier3_escalation_rows if r["priority"] == "HIGH"),
                "n_medium": sum(1 for r in post_tier3_escalation_rows if r["priority"] == "MEDIUM"),
                "preserved_unmodified": True,
            }
        else:
            post_tier3_queue_info = _export_human_escalation_queue(
                out_dir,
                post_tier3_escalation_rows,
                blind_by_id,
                unblind_items,
                resolver,
                csv_filename="human_escalation_queue_post_tier3_v3.csv",
                html_filename="human_escalation_queue_post_tier3_v3.html",
                images_subdir="escalation_images_post_tier3",
                include_tier3_columns=True,
                clean_images_dir=True,
            )
    else:
        queue_info = _export_human_escalation_queue(
            out_dir, tier2_escalation_rows, blind_by_id, unblind_items, resolver
        )
        post_tier3_queue_info = None

    post_tier4_queue_info = (
        _export_human_escalation_queue(
            out_dir,
            post_tier4_escalation_rows,
            blind_by_id,
            unblind_items,
            resolver,
            csv_filename="human_escalation_queue_post_tier4_v3.csv",
            html_filename="human_escalation_queue_post_tier4_v3.html",
            images_subdir="escalation_images_post_tier4",
            include_tier3_columns=True,
            include_tier4_columns=True,
            clean_images_dir=True,
        )
        if has_tier4
        else None
    )

    agg_payload = {
        "schema_version": "vlm_proxy_diagnostic_aggregation_v3",
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        "gpu_calls": 0,
        "timestamp": _now_iso(),
        "n_items_labeled": len(resolved_items),
        "n_slots_resolved": n_slots_resolved,
        "n_slots_unknown_joint": n_slots_unknown_joint,
        "inter_model_and_escalation": inter_stats,
        "human_escalation_queue": queue_info,
        "human_escalation_queue_post_tier3": post_tier3_queue_info,
        "human_escalation_queue_post_tier4": post_tier4_queue_info,
        "gt_role_clause_vs_preservation": gt_role_breakdown,
        "suite_audits": {
            "e18_v08": _audit_e18_v08_proxy(resolved_items_for_audits),
            "v05": _audit_v05_proxy(resolved_items_for_audits),
            "e15": _audit_e15_proxy(resolved_items_for_audits),
        },
        "locked_banks_aggregation": banks_agg,
    }
    write_json_atomic(out_dir / "vlm_proxy_diagnostic_aggregation_v3.json", agg_payload)
    (out_dir / "vlm_proxy_diagnostic_report_v3.md").write_text(
        _render_diagnostic_report_md(agg_payload), encoding="utf-8"
    )
    return agg_payload


# ---------------------------------------------------------------------------
# 6. Dry-Run & Zero-Live-Call Self-Test
# ---------------------------------------------------------------------------


def run_dry_run(
    *,
    pack_dir: Path,
    key_path: Path,
    waves: Sequence[str] = WAVE_ORDER,
    pilot: Optional[int] = None,
    tier1_model: str = "gpt-6.1-terra",
    tier2_model: str = "gpt-6.1-sol",
    tier3_model: str = "gpt-6-astra",
    tier4_model: str = "gpt-6.1-sol",
    reasoning_effort: str = "high",
    audit_rate: float = 0.10,
    audit_seed: int = CALIBRATION_AUDIT_SEED,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read-only verification of image resolution, wave schedule, zero-leak prompts, and sample renders."""
    blind_items = _load_jsonl(Path(pack_dir) / "items_blind.jsonl")
    blind_by_id = {it["item_id"]: it for it in blind_items}
    uk_raw = json.loads(Path(key_path).read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)

    resolver = OriginalImageResolver(pack_dir=pack_dir)
    res_audit = resolver.audit_all_items(blind_items, unblind_items)
    wave_sched = build_wave_schedule(blind_items, unblind_items, waves=waves, pilot=pilot)
    audit_doc = compute_calibration_audit_payload(unblind_items, audit_rate=audit_rate, seed=audit_seed)

    sample_item = wave_sched[0][1][0] if wave_sched and wave_sched[0][1] else blind_items[0]
    sample_slots = [c["slot"] for c in sample_item["candidates"]]
    sample_prompt = build_judge_prompt(sample_item, sample_slots)
    prefix_sha256 = hashlib.sha256(STATIC_JUDGE_PROMPT_PREFIX.encode("utf-8")).hexdigest()
    prefix_leak = FORBIDDEN_BLIND_REGEX.search(STATIC_JUDGE_PROMPT_PREFIX)
    pragmatic_prefix_sha256 = hashlib.sha256(STATIC_PRAGMATIC_PROMPT_PREFIX.encode("utf-8")).hexdigest()
    pragmatic_prefix_leak = FORBIDDEN_BLIND_REGEX.search(STATIC_PRAGMATIC_PROMPT_PREFIX)

    def _summarize_queue_dry_run(q_path: Path, done_path: Path) -> Optional[Dict[str, Any]]:
        if not q_path.is_file():
            return None
        jobs, meta = load_escalation_queue_csv(q_path, blind_by_id, unblind_items, waves=waves)
        done = _load_existing_jsonl_by_item(done_path)
        pending = [
            j for j in jobs
            if not (j["item_id"] in done and set(done[j["item_id"]].get("target_slots", [])) >= set(j["target_slots"]))
        ]
        return {
            **meta,
            "scheduled_items_count": len(jobs),
            "scheduled_slots_count": sum(len(j["target_slots"]) for j in jobs),
            "already_completed_items": len(jobs) - len(pending),
            "pending_items": len(pending),
            "first_5_priority_order": [
                {
                    "item_id": j["item_id"],
                    "wave": j["wave"],
                    "has_high_priority": j["has_high_priority"],
                    "target_slots": j["target_slots"],
                }
                for j in jobs[:5]
            ],
            "_first_item": blind_by_id[jobs[0]["item_id"]] if jobs else None,
            "_first_slots": jobs[0]["target_slots"] if jobs else None,
        }

    tier3_queue_summary: Optional[Dict[str, Any]] = None
    tier4_queue_summary: Optional[Dict[str, Any]] = None
    t3_sample_item = sample_item
    t3_sample_slots = sample_slots[: min(len(sample_slots), 4)]
    if out_dir is not None:
        raw_t3 = _summarize_queue_dry_run(
            Path(out_dir) / "human_escalation_queue_v3.csv",
            Path(out_dir) / "tier3_astra_6_high.jsonl",
        )
        if raw_t3 is not None:
            if raw_t3["_first_item"] is not None:
                t3_sample_item = raw_t3["_first_item"]
                t3_sample_slots = raw_t3["_first_slots"]
            tier3_queue_summary = {k: v for k, v in raw_t3.items() if not k.startswith("_")}
        raw_t4 = _summarize_queue_dry_run(
            Path(out_dir) / "human_escalation_queue_post_tier3_v3.csv",
            Path(out_dir) / "tier4_sol_61_pragmatic_high.jsonl",
        )
        if raw_t4 is not None:
            tier4_queue_summary = {k: v for k, v in raw_t4.items() if not k.startswith("_")}

    with tempfile.TemporaryDirectory(prefix="vlm_dryrun_") as tmp_s:
        tmp_p = Path(tmp_s)
        empty_cwd = tmp_p / "empty_cwd"
        empty_cwd.mkdir()
        schema_p = tmp_p / "schema.json"
        with rendered_item_images(
            sample_item,
            unblind_items[sample_item["item_id"]],
            resolver,
            mode="grid",
            target_slots=sample_slots,
            tmp_root=tmp_p,
        ) as img_info:
            sample_cmd = build_codex_exec_command(
                model_slug=tier1_model,
                reasoning_effort=reasoning_effort,
                empty_cwd=empty_cwd,
                schema_path=schema_p,
                out_json_path=img_info["item_dir"] / "codex_out.json",
                image_paths=img_info["image_paths"],
            )
            sample_render_summary = {
                "item_id": sample_item["item_id"],
                "n_images": len(img_info["image_paths"]),
                "image_names": [p.name for p in img_info["image_paths"]],
                "ref_size": list(img_info["ref_size"]),
                "candidate_sizes": {k: list(v) for k, v in img_info["candidate_sizes"].items()},
            }
        with rendered_item_images(
            t3_sample_item,
            unblind_items[t3_sample_item["item_id"]],
            resolver,
            mode="tier3_zoom",
            target_slots=t3_sample_slots,
            tmp_root=tmp_p,
        ) as t3_img_info:
            sample_tier3_cmd = build_codex_exec_command(
                model_slug=tier3_model,
                reasoning_effort=reasoning_effort,
                empty_cwd=empty_cwd,
                schema_path=schema_p,
                out_json_path=t3_img_info["item_dir"] / "codex_out.json",
                image_paths=t3_img_info["image_paths"],
            )
            sample_tier4_cmd = build_codex_exec_command(
                model_slug=tier4_model,
                reasoning_effort=reasoning_effort,
                empty_cwd=empty_cwd,
                schema_path=schema_p,
                out_json_path=t3_img_info["item_dir"] / "codex_out.json",
                image_paths=t3_img_info["image_paths"],
            )
            sample_tier3_render_summary = {
                "item_id": t3_sample_item["item_id"],
                "mode": "tier3_zoom",
                "target_slots": t3_sample_slots,
                "n_images": len(t3_img_info["image_paths"]),
                "image_names": [p.name for p in t3_img_info["image_paths"]],
                "ref_size": list(t3_img_info["ref_size"]),
                "candidate_sizes": {k: list(v) for k, v in t3_img_info["candidate_sizes"].items()},
            }
        cleaned_after = (not (tmp_p / sample_item["item_id"]).exists()) and (
            not (tmp_p / t3_sample_item["item_id"]).exists()
        )

    return {
        "stage": "dry_run",
        "live_codex_calls": 0,
        "diagnostic_watermark": DIAGNOSTIC_WATERMARK,
        "label_source": PROXY_LABEL_SOURCE,
        "tier1_model": tier1_model,
        "tier2_model": tier2_model,
        "tier3_model": tier3_model,
        "tier4_model": tier4_model,
        "reasoning_effort": reasoning_effort,
        "original_image_resolution_audit": res_audit,
        "calibration_audit_summary": {
            "n_audit_items": audit_doc["n_audit_items"],
            "counts_by_wave": audit_doc["counts_by_wave"],
        },
        "scheduled_waves": {w: len(items) for w, items in wave_sched},
        "total_scheduled_items": sum(len(items) for _, items in wave_sched),
        "tier3_queue_summary": tier3_queue_summary,
        "tier4_queue_summary": tier4_queue_summary,
        "prompt_prefix_bytes": len(STATIC_JUDGE_PROMPT_PREFIX.encode("utf-8")),
        "prompt_prefix_sha256": prefix_sha256,
        "prompt_prefix_forbidden_leak": prefix_leak.group(0) if prefix_leak else None,
        "pragmatic_prompt_prefix_bytes": len(STATIC_PRAGMATIC_PROMPT_PREFIX.encode("utf-8")),
        "pragmatic_prompt_prefix_sha256": pragmatic_prefix_sha256,
        "pragmatic_prompt_prefix_forbidden_leak": (
            pragmatic_prefix_leak.group(0) if pragmatic_prefix_leak else None
        ),
        "sample_prompt_bytes": len(sample_prompt.encode("utf-8")),
        "sample_render": sample_render_summary,
        "sample_tier3_render": sample_tier3_render_summary,
        "temp_dir_cleaned_after_context": cleaned_after,
        "sample_codex_cmd": sample_cmd,
        "sample_tier3_cmd": sample_tier3_cmd,
        "sample_tier4_cmd": sample_tier4_cmd,
    }


def _make_mock_verdict(
    item: Dict[str, Any],
    slots: Sequence[str],
    *,
    status_by_slot: Optional[Dict[str, str]] = None,
    conf: str = "high",
    needs_esc: bool = False,
) -> Dict[str, Any]:
    cands = []
    for s in slots:
        st = (status_by_slot or {}).get(s, "satisfied" if s == "A" else "violated")
        cands.append(
            {
                "candidate_slot": s,
                "clause_verdicts": [
                    {"clause_id": cl["clause_id"], "status": st, "confidence": conf, "brief_reason": "mocked verdict"}
                    for cl in item["clauses"]
                ],
                "preservation_verdicts": [
                    {
                        "requirement_idx": i,
                        "status": "satisfied",
                        "confidence": conf,
                        "brief_reason": "mocked preserve",
                    }
                    for i in range(len(item.get("preservation_prompts", [])))
                ],
                "entity_binding_status": "not_applicable",
                "entity_binding_confidence": "high",
                "candidate_matches_requested_category": "not_applicable",
                "overall_confidence": conf,
                "needs_escalation": needs_esc,
                "brief_rationale": "mocked slot rationale",
            }
        )
    return {"item_id": item["item_id"], "requested_category_change": False, "candidates": cands}


def run_selftest(
    *,
    pack_dir: Path = DEFAULT_PACK_DIR,
    key_path: Path = DEFAULT_KEY_PATH,
    banks_dir: Path = DEFAULT_BANKS_DIR,
) -> Dict[str, Any]:
    """Run all 7 offline verification checks in a TemporaryDirectory with zero live Codex calls."""
    blind_items = _load_jsonl(Path(pack_dir) / "items_blind.jsonl")
    blind_by_id = {it["item_id"]: it for it in blind_items}
    uk_raw = json.loads(Path(key_path).read_text(encoding="utf-8"))
    unblind_items = uk_raw.get("items", uk_raw)
    resolver = OriginalImageResolver(pack_dir=pack_dir)

    # 1. Original high-res image resolution rate across ALL 822 items
    res_audit = resolver.audit_all_items(blind_items, unblind_items)
    assert res_audit["n_items"] == 822
    assert res_audit["missing_count"] == 0

    with tempfile.TemporaryDirectory(prefix="vlm_judge_selftest_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # 2. Image rendering check (grid + focused + tier3_zoom <=4 and >4), EXIF=0, zero-leak filenames, dimensions, cleanup
        sample_6 = next(it for it in blind_items if len(it["candidates"]) >= 5)
        sample_12 = next(it for it in blind_items if len(it["candidates"]) >= 12)
        for mode, it, t_slots in [
            ("grid", sample_6, None),
            ("focused", sample_6, [c["slot"] for c in sample_6["candidates"][:3]]),
            ("focused", sample_12, [c["slot"] for c in sample_12["candidates"]]),
            ("tier3_zoom", sample_6, [c["slot"] for c in sample_6["candidates"][:3]]),
            ("tier3_zoom", sample_12, [c["slot"] for c in sample_12["candidates"]]),
        ]:
            expected_dir = tmp_dir / "img_test" / it["item_id"]
            with rendered_item_images(
                it,
                unblind_items[it["item_id"]],
                resolver,
                mode=mode,
                target_slots=t_slots,
                tmp_root=tmp_dir / "img_test",
            ) as info:
                if mode in ("focused", "tier3_zoom") and len(info["slots_covered"]) > 4:
                    assert len(info["image_paths"]) <= 5, f"Expected <=5 images, got {len(info['image_paths'])}"
                for p in info["image_paths"]:
                    assert not FORBIDDEN_BLIND_REGEX.search(p.name), f"Leaked filename: {p.name}"
                    uk = unblind_items[it["item_id"]]
                    for raw_id in (uk["query_id"], uk["ref_id"], *uk["slot_to_candidate_id"].values()):
                        assert str(raw_id) not in p.name, f"ID {raw_id} leaked in {p.name}"
                    with PIL.Image.open(p) as im:
                        assert len(im.getexif()) == 0, f"EXIF not stripped in {p.name}"
                        w, h = im.size
                        if p.name == "IMG_0_REF.jpg":
                            max_body = 768 if mode == "tier3_zoom" else (640 if mode == "focused" else 512)
                            assert h - 36 <= max_body and w <= max(max_body, 320)
                        elif mode == "tier3_zoom" and len(info["slots_covered"]) <= 4:
                            assert p.name.startswith("IMG_CAND_")
                            assert h - 36 <= 640 and w <= max(640, 320)
                        elif mode == "tier3_zoom" and len(info["slots_covered"]) > 4:
                            assert w <= 2 * 512 + 3 * 6
            assert not expected_dir.exists(), "Temp image dir was not cleaned up in finally block!"

        # 3. Escalation logic checks
        audit_ids = {sample_6["item_id"]}
        v_clean = _make_mock_verdict(sample_6, [c["slot"] for c in sample_6["candidates"]], conf="high", needs_esc=False)
        v_clean["candidates"][1]["overall_confidence"] = "medium"
        esc_res = select_slots_for_tier2(v_clean, audit_ids)
        assert len(esc_res["audit_slots"]) == 4
        assert sample_6["candidates"][1]["slot"] in esc_res["uncertain_slots"]

        v_no_audit = select_slots_for_tier2(
            _make_mock_verdict(sample_6, [c["slot"] for c in sample_6["candidates"]], conf="high", needs_esc=False),
            set(),
        )
        assert v_no_audit["target_slots"] == []

        c_t1 = _make_mock_verdict(sample_6, ["A"], status_by_slot={"A": "satisfied"})["candidates"][0]
        c_t2_unc = _make_mock_verdict(sample_6, ["A"], status_by_slot={"A": "unknown"}, conf="low", needs_esc=True)["candidates"][0]
        c_t2_dis = _make_mock_verdict(sample_6, ["A"], status_by_slot={"A": "violated"}, conf="high", needs_esc=False)["candidates"][0]
        c_t2_agr = _make_mock_verdict(sample_6, ["A"], status_by_slot={"A": "satisfied"}, conf="high", needs_esc=False)["candidates"][0]
        assert classify_tier3_human_escalation(c_t1, c_t2_unc, tier1_joint="joint_valid", tier2_joint="unknown")["priority"] == "HIGH"
        assert classify_tier3_human_escalation(c_t1, c_t2_dis, tier1_joint="joint_valid", tier2_joint="joint_invalid")["priority"] == "MEDIUM"
        assert classify_tier3_human_escalation(c_t1, c_t2_agr, tier1_joint="joint_valid", tier2_joint="joint_valid") is None

        # 4. Schema validator negative tests + MINOR-1 benign 429 on rc==0 check
        good = _make_mock_verdict(sample_6, [c["slot"] for c in sample_6["candidates"]])
        for bad_mut in (
            lambda d: d.update({"item_id": "it_wrong"}),
            lambda d: d["candidates"].pop(),
            lambda d: d["candidates"][0]["clause_verdicts"].pop(),
            lambda d: d["candidates"][0]["preservation_verdicts"][0].update({"requirement_idx": 99}),
        ):
            bad = json.loads(json.dumps(good))
            bad_mut(bad)
            try:
                validate_judge_response(
                    bad,
                    expected_item_id=sample_6["item_id"],
                    expected_slots=[c["slot"] for c in sample_6["candidates"]],
                    expected_clause_ids=[c["clause_id"] for c in sample_6["clauses"]],
                    n_preservation_prompts=len(sample_6["preservation_prompts"]),
                )
                raise AssertionError("Expected schema validator rejection!")
            except ValueError:
                pass

        m1_dir = tmp_dir / "minor1_test"
        (m1_dir / "empty_cwd").mkdir(parents=True, exist_ok=True)
        m1_schema = m1_dir / "schema.json"
        m1_schema.write_text(json.dumps(CODEX_RESPONSE_SCHEMA), encoding="utf-8")
        m1_slots = [c["slot"] for c in sample_6["candidates"][:2]]
        m1_resp = _make_mock_verdict(sample_6, m1_slots)
        m1_breaker = QuotaCircuitBreaker(max_consecutive_quota_errors=3, backoff_schedule=(0.01, 0.01))

        def _mock_minor1_rc0_429(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
            out_p = Path(cmd[cmd.index("-o") + 1])
            out_p.write_text(json.dumps(m1_resp), encoding="utf-8")
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": 0, "output_tokens": 10}}),
                stderr="benign diagnostic request_id=429 completed",
            )

        m1_res = invoke_codex_judge_once(
            blind_item=sample_6,
            unblind_meta=unblind_items[sample_6["item_id"]],
            resolver=resolver,
            mode="tier3_zoom",
            target_slots=m1_slots,
            model_slug="gpt-6-astra",
            reasoning_effort="high",
            schema_path=m1_schema,
            empty_cwd=m1_dir / "empty_cwd",
            tmp_root=m1_dir,
            timeout_sec=360,
            breaker=m1_breaker,
            runner=_mock_minor1_rc0_429,
        )
        assert m1_res["status"] == "ok" and m1_breaker.total_quota_errors == 0

        # 2b. Verify blind-pack fallback image resolution & tool-call event detection
        fb_item = blind_items[0]
        fb_uk = dict(unblind_items[fb_item["item_id"]])
        fb_uk["dataset"] = "fashioniq"
        fb_uk["ref_id"] = "NONEXISTENT_REF_ID_FOR_FALLBACK_TEST"
        fb_uk["slot_to_candidate_id"] = {s: f"NONEXISTENT_{s}" for s in fb_uk["slot_to_candidate_id"]}
        with rendered_item_images(fb_item, fb_uk, resolver, mode="grid", tmp_root=tmp_dir / "fb_test") as fb_info:
            assert fb_info["resolution_sources"]["ref"] == "blind_fallback"
            assert all(v == "blind_fallback" for v in fb_info["resolution_sources"]["candidates"].values())

        ev_tool = parse_codex_json_events(
            "\n".join(
                [
                    json.dumps({"type": "item.started", "item": {"id": "tc1", "type": "command_execution"}}),
                    json.dumps({"type": "item.completed", "item": {"id": "tc1", "type": "command_execution"}}),
                    json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 50, "output_tokens": 10}}),
                ]
            )
        )
        assert ev_tool["n_tool_calls"] == 1 and ev_tool["cached_input_tokens"] == 50

        # 5. Mocked 10-item pipeline + prompt-cache prefix invariance + resume + quota circuit breaker
        pipe_out = tmp_dir / "pipe_10"
        prompts_seen: List[str] = []
        cwds_seen: List[Path] = []
        call_counter = {"n": 0}
        first_item_id = build_wave_schedule(blind_items, unblind_items, pilot=10)[0][1][0]["item_id"]

        def _mock_runner_normal(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
            call_counter["n"] += 1
            prompts_seen.append(kwargs["input"])
            c_idx = cmd.index("-C")
            cwd_p = Path(cmd[c_idx + 1])
            cwds_seen.append(cwd_p)
            assert cwd_p.is_dir() and not list(cwd_p.iterdir()), f"empty_cwd not empty: {cwd_p}"
            o_idx = cmd.index("-o")
            out_p = Path(cmd[o_idx + 1])
            payload_str = kwargs["input"].split("--- ITEM INPUT ---\n", 1)[1]
            inp_obj = json.loads(payload_str)
            b_it = blind_by_id[inp_obj["item_id"]]
            slots = inp_obj["slots_to_evaluate"]
            is_t2 = cmd[cmd.index("-m") + 1] == "gpt-6.1-sol"
            st_map = {s: ("satisfied" if s == "A" else "violated") for s in slots}
            resp = _make_mock_verdict(b_it, slots, status_by_slot=st_map, conf="high", needs_esc=False)
            if not is_t2 and b_it["item_id"] == first_item_id and len(resp["candidates"]) >= 2:
                # Trigger Tier 2 on slot B (unknown) and slot A (medium confidence)
                resp["candidates"][0]["overall_confidence"] = "medium"
                resp["candidates"][1]["overall_confidence"] = "medium"
                resp["candidates"][1]["needs_escalation"] = True
                resp["candidates"][1]["clause_verdicts"][0]["status"] = "unknown"
            elif is_t2 and b_it["item_id"] == first_item_id:
                # Slot A -> HIGH-conf disagreement with Tier 1 (MEDIUM human queue)
                # Slot B -> STILL unknown/needs_escalation (HIGH human queue)
                for cand in resp["candidates"]:
                    if cand["candidate_slot"] == "A":
                        cand["clause_verdicts"][0]["status"] = "violated"
                    elif cand["candidate_slot"] == "B":
                        cand["overall_confidence"] = "low"
                        cand["needs_escalation"] = True
                        cand["clause_verdicts"][0]["status"] = "unknown"
            out_p.write_text(json.dumps(resp), encoding="utf-8")
            stdout_ev = "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "mock"}),
                    json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "{}"}}),
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {"input_tokens": 1000, "cached_input_tokens": 700, "output_tokens": 120},
                        }
                    ),
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout_ev, stderr="")

        rc1, st1 = run_vlm_judge_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=pipe_out,
            pilot=10,
            workers=2,
            runner=_mock_runner_normal,
        )
        assert rc1 == 0 and st1["tier1_completed_scheduled"] == 10
        assert len({p.split("\n\n--- ITEM INPUT ---\n", 1)[0] for p in prompts_seen}) == 1
        assert st1["tool_call_warnings_total"] == 0

        # Resume check: calling again should make ZERO additional calls
        calls_before = call_counter["n"]
        rc_res, st_res = run_vlm_judge_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=pipe_out,
            pilot=10,
            workers=2,
            runner=_mock_runner_normal,
        )
        assert rc_res == 0 and call_counter["n"] == calls_before and st_res["session_tier1_new"] == 0

        # Circuit breaker test with 3 quota strings ("usage limit", "HTTP 429", "rate_limit_exceeded")
        cb_out = tmp_dir / "cb_test"
        quota_msgs = [
            "You have hit your usage limit for today",
            "HTTP 429 Too Many Requests",
            '{"type":"turn.failed","error":{"code":"rate_limit_exceeded"}}',
        ]
        q_idx = {"i": 0}
        q_lock = threading.Lock()

        def _mock_quota_runner(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
            with q_lock:
                msg = quota_msgs[q_idx["i"] % len(quota_msgs)]
                q_idx["i"] += 1
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=msg)

        rc_q, st_q = run_vlm_judge_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=cb_out,
            pilot=5,
            workers=3,
            backoff_schedule=(0.01, 0.01),
            runner=_mock_quota_runner,
        )
        assert rc_q == QUOTA_EXIT_CODE and st_q["status"] == "PAUSED_QUOTA_LIMIT"
        assert st_q["quota_circuit_breaker"]["tripped"] is True

        # 6. Zero-GPU Aggregator on mocked 10-item Tier 1+2 outputs (no Tier 3 yet)
        agg = run_vlm_proxy_aggregation(
            pack_dir=pack_dir,
            key_path=key_path,
            banks_dir=banks_dir,
            out_dir=pipe_out,
        )
        res_labels = json.loads((pipe_out / "resolved_vlm_proxy_labels_v3.json").read_text(encoding="utf-8"))
        assert res_labels["label_source"] == PROXY_LABEL_SOURCE
        assert agg["diagnostic_watermark"] == DIAGNOSTIC_WATERMARK
        assert agg["gpu_calls"] == 0
        assert agg["human_escalation_queue_post_tier3"] is None
        assert agg["locked_banks_aggregation"]["n_model_arms"] == 17
        rep_md = (pipe_out / "vlm_proxy_diagnostic_report_v3.md").read_text(encoding="utf-8")
        assert DIAGNOSTIC_WATERMARK in rep_md
        assert "human_blind_" not in (pipe_out / "resolved_vlm_proxy_labels_v3.json").read_text(encoding="utf-8")
        hq_csv_p = Path(agg["human_escalation_queue"]["csv_path"])
        hq_html_p = Path(agg["human_escalation_queue"]["html_path"])
        assert hq_csv_p.is_file() and hq_html_p.is_file()
        assert agg["human_escalation_queue"]["n_high"] >= 1
        assert agg["human_escalation_queue"]["n_medium"] >= 1
        assert not FORBIDDEN_BLIND_REGEX.search(hq_html_p.read_text(encoding="utf-8"))
        for esc_img in (pipe_out / "escalation_images").glob("*.jpg"):
            assert not FORBIDDEN_BLIND_REGEX.search(esc_img.name)
            with PIL.Image.open(esc_img) as eim:
                assert len(eim.getexif()) == 0
        assert not (V3_PROBE_ROOT / "labels/validated_labels_v3.json").exists()

        # 7. Mocked Tier-3 (`--stage run_tier3` + 3-tier `aggregate`) verification in TemporaryDirectory
        t3_pipe_out = tmp_dir / "pipe_tier3"
        t3_pipe_out.mkdir(parents=True, exist_ok=True)
        wave_sched = build_wave_schedule(blind_items, unblind_items)
        item_w1_med = wave_sched[0][1][0]
        item_w1_high_many = next(it for it in wave_sched[0][1][1:] if len(it["candidates"]) >= 6)
        item_w2_high = next(it for it in wave_sched[1][1] if len(it["candidates"]) >= 3)
        selected_t3_items = [item_w1_med, item_w1_high_many, item_w2_high]
        w1_many_slots = [c["slot"] for c in item_w1_high_many["candidates"][:6]]

        t1_records_mock: List[Dict[str, Any]] = []
        t2_records_mock: List[Dict[str, Any]] = []
        for it in selected_t3_items:
            all_slots = [c["slot"] for c in it["candidates"]]
            t1_slot_status = {s: ("satisfied" if s == "A" else "violated") for s in all_slots}
            r1_resp = _make_mock_verdict(it, all_slots, status_by_slot=t1_slot_status, conf="high", needs_esc=False)
            if it["item_id"] == item_w1_med["item_id"]:
                # Slot A -> Tier 1 satisfied (medium conf), Tier 2 violated (high conf) => MEDIUM escalation
                r1_resp["candidates"][0]["overall_confidence"] = "medium"
                t2_slots = ["A"]
                r2_resp = _make_mock_verdict(it, t2_slots, status_by_slot={"A": "violated"}, conf="high", needs_esc=False)
            elif it["item_id"] == item_w1_high_many["item_id"]:
                # 6 slots escalated HIGH to exercise 2x2 tier3_zoom grid + <=5 images
                for cand in r1_resp["candidates"]:
                    if cand["candidate_slot"] in w1_many_slots:
                        cand["overall_confidence"] = "low"
                        cand["needs_escalation"] = True
                        cand["clause_verdicts"][0]["status"] = "unknown"
                t2_slots = list(w1_many_slots)
                r2_resp = _make_mock_verdict(
                    it, t2_slots, status_by_slot={s: "unknown" for s in t2_slots}, conf="low", needs_esc=True
                )
            else:
                # Wave 2 item: Slot B -> HIGH escalation; Slot A -> non-escalated Tier 2 check (agrees with Tier 1)
                r1_resp["candidates"][1]["overall_confidence"] = "medium"
                r1_resp["candidates"][1]["needs_escalation"] = True
                r1_resp["candidates"][1]["clause_verdicts"][0]["status"] = "unknown"
                t2_slots = [all_slots[0], all_slots[1]]
                r2_resp = _make_mock_verdict(
                    it,
                    t2_slots,
                    status_by_slot={all_slots[0]: "satisfied", all_slots[1]: "unknown"},
                    conf="high",
                    needs_esc=False,
                )
                r2_resp["candidates"][1]["overall_confidence"] = "low"
                r2_resp["candidates"][1]["needs_escalation"] = True

            t1_records_mock.append(
                {
                    "item_id": it["item_id"],
                    "wave": assign_wave(unblind_items[it["item_id"]]),
                    "tier": "tier1",
                    "label_source": PROXY_LABEL_SOURCE,
                    "model_slug": "gpt-6.1-terra",
                    "reasoning_effort": "high",
                    "mode": "grid",
                    "target_slots": all_slots,
                    "usage": {"input_tokens": 500, "cached_input_tokens": 300, "output_tokens": 80, "reasoning_output_tokens": 20, "total_tokens": 580},
                    "n_tool_calls": 0,
                    "response": r1_resp,
                }
            )
            t2_records_mock.append(
                {
                    "item_id": it["item_id"],
                    "wave": assign_wave(unblind_items[it["item_id"]]),
                    "tier": "tier2",
                    "label_source": PROXY_LABEL_SOURCE,
                    "model_slug": "gpt-6.1-sol",
                    "reasoning_effort": "high",
                    "mode": "focused",
                    "target_slots": t2_slots,
                    "usage": {"input_tokens": 600, "cached_input_tokens": 350, "output_tokens": 90, "reasoning_output_tokens": 30, "total_tokens": 690},
                    "n_tool_calls": 0,
                    "response": r2_resp,
                }
            )

        (t3_pipe_out / "tier1_terra_61_high.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in t1_records_mock), encoding="utf-8"
        )
        (t3_pipe_out / "tier2_sol_61_high.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in t2_records_mock), encoding="utf-8"
        )
        # First aggregate writes frozen Tier-2 human_escalation_queue_v3.{csv,html}
        agg_pre_t3 = run_vlm_proxy_aggregation(
            pack_dir=pack_dir, key_path=key_path, banks_dir=banks_dir, out_dir=t3_pipe_out
        )
        orig_hq_csv_bytes = (t3_pipe_out / "human_escalation_queue_v3.csv").read_bytes()
        orig_hq_html_bytes = (t3_pipe_out / "human_escalation_queue_v3.html").read_bytes()
        assert agg_pre_t3["human_escalation_queue"]["n_total"] == 8  # 1 MED + 6 HIGH + 1 HIGH

        t3_order_seen: List[str] = []
        t3_calls = {"n": 0}

        def _mock_tier3_runner(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
            t3_calls["n"] += 1
            assert cmd[cmd.index("-m") + 1] == "gpt-6-astra"
            assert 'model_reasoning_effort="high"' in cmd
            i_idx = cmd.index("-i")
            dash_idx = cmd.index("-", i_idx + 1)
            attached_imgs = [Path(p) for p in cmd[i_idx + 1 : dash_idx]]
            assert 2 <= len(attached_imgs) <= 5, f"Tier 3 attached {len(attached_imgs)} images (expected <=5)"
            for img_p in attached_imgs:
                assert not FORBIDDEN_BLIND_REGEX.search(img_p.name)
                with PIL.Image.open(img_p) as im:
                    assert len(im.getexif()) == 0

            prompt_txt = kwargs["input"]
            prefix, payload_str = prompt_txt.split("\n\n--- ITEM INPUT ---\n", 1)
            assert prefix == STATIC_JUDGE_PROMPT_PREFIX
            for forbidden_str in ("Terra", "Sol", "tier1", "tier2", "mocked slot rationale"):
                assert forbidden_str not in prompt_txt, f"Tier 3 prompt leaked {forbidden_str!r}"
            assert not FORBIDDEN_BLIND_REGEX.search(prompt_txt)

            inp_obj = json.loads(payload_str)
            iid = inp_obj["item_id"]
            t3_order_seen.append(iid)
            slots = inp_obj["slots_to_evaluate"]
            b_it = blind_by_id[iid]
            if iid == item_w1_med["item_id"]:
                # Resolve MEDIUM disagreement cleanly in favor of satisfied (joint_valid)
                resp = _make_mock_verdict(b_it, slots, status_by_slot={"A": "satisfied"}, conf="high", needs_esc=False)
            elif iid == item_w2_high["item_id"]:
                # Resolve HIGH escalation cleanly to joint_valid
                resp = _make_mock_verdict(b_it, slots, status_by_slot={slots[0]: "satisfied"}, conf="high", needs_esc=False)
            else:
                # 6-slot item: resolve 5 slots cleanly, keep slot B uncertain -> residual post-Tier-3 queue
                resp = _make_mock_verdict(
                    b_it, slots, status_by_slot={s: ("satisfied" if s == "A" else "violated") for s in slots}, conf="high", needs_esc=False
                )
                for cand in resp["candidates"]:
                    if cand["candidate_slot"] == w1_many_slots[1]:
                        cand["overall_confidence"] = "low"
                        cand["needs_escalation"] = True
                        cand["clause_verdicts"][0]["status"] = "unknown"

            out_p = Path(cmd[cmd.index("-o") + 1])
            out_p.write_text(json.dumps(resp), encoding="utf-8")
            stdout_ev = "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "mock_t3"}),
                    json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "{}"}}),
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {
                                "input_tokens": 1200,
                                "cached_input_tokens": 800,
                                "output_tokens": 150,
                                "reasoning_output_tokens": 60,
                            },
                        }
                    ),
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout_ev, stderr="")

        rc_t3, st_t3 = run_vlm_tier3_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=t3_pipe_out,
            workers=1,
            runner=_mock_tier3_runner,
        )
        assert rc_t3 == 0 and st_t3["tier3_completed_scheduled"] == 3 and st_t3["session_tier3_new"] == 3
        assert t3_order_seen == [
            item_w1_high_many["item_id"],
            item_w2_high["item_id"],
            item_w1_med["item_id"],
        ], f"Unexpected Tier-3 priority schedule order: {t3_order_seen}"
        assert st_t3["usage"]["tier3"]["n_calls"] == 3
        assert st_t3["usage"]["tier3"]["cached_input_tokens"] == 2400

        # Atomic per-item resume check (`delta=0`)
        t3_calls_before = t3_calls["n"]
        rc_t3_res, st_t3_res = run_vlm_tier3_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=t3_pipe_out,
            workers=2,
            runner=_mock_tier3_runner,
        )
        assert rc_t3_res == 0 and t3_calls["n"] - t3_calls_before == 0 and st_t3_res["session_tier3_new"] == 0

        # Tier-3 quota circuit breaker check
        t3_cb_out = tmp_dir / "t3_cb_test"
        t3_cb_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(t3_pipe_out / "human_escalation_queue_v3.csv", t3_cb_out / "human_escalation_queue_v3.csv")
        rc_t3_q, st_t3_q = run_vlm_tier3_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=t3_cb_out,
            workers=2,
            backoff_schedule=(0.01, 0.01),
            runner=_mock_quota_runner,
        )
        assert rc_t3_q == QUOTA_EXIT_CODE and st_t3_q["status"] == "PAUSED_QUOTA_LIMIT"

        # 3-Tier Aggregation (`Astra > Sol > Terra`) + preservation of human_escalation_queue_v3.{csv,html}
        agg_t3 = run_vlm_proxy_aggregation(
            pack_dir=pack_dir, key_path=key_path, banks_dir=banks_dir, out_dir=t3_pipe_out
        )
        assert (t3_pipe_out / "human_escalation_queue_v3.csv").read_bytes() == orig_hq_csv_bytes
        assert (t3_pipe_out / "human_escalation_queue_v3.html").read_bytes() == orig_hq_html_bytes

        post_hq = agg_t3["human_escalation_queue_post_tier3"]
        assert post_hq is not None and post_hq["n_total"] == 1 and post_hq["n_high"] == 1 and post_hq["n_medium"] == 0
        post_csv_p = Path(post_hq["csv_path"])
        post_html_p = Path(post_hq["html_path"])
        assert post_csv_p.name == "human_escalation_queue_post_tier3_v3.csv" and post_csv_p.is_file()
        assert post_html_p.name == "human_escalation_queue_post_tier3_v3.html" and post_html_p.is_file()
        assert not FORBIDDEN_BLIND_REGEX.search(post_html_p.read_text(encoding="utf-8"))
        assert "escalation_images_post_tier3/" in post_html_p.read_text(encoding="utf-8")
        post_imgs = list((t3_pipe_out / "escalation_images_post_tier3").glob("*.jpg"))
        assert len(post_imgs) == 2
        for p_im in post_imgs:
            assert not FORBIDDEN_BLIND_REGEX.search(p_im.name)
            with PIL.Image.open(p_im) as im:
                assert len(im.getexif()) == 0

        res_t3 = json.loads((t3_pipe_out / "resolved_vlm_proxy_labels_v3.json").read_text(encoding="utf-8"))
        assert res_t3["n_raters"] == 3
        med_slot_a = res_t3["items"][item_w1_med["item_id"]]["candidates_by_slot"]["A"]
        assert med_slot_a["deciding_tier"] == "tier3_astra_6_high"
        assert med_slot_a["joint_status"] == "joint_valid"
        assert med_slot_a["tier1_joint_status"] == "joint_valid"
        assert med_slot_a["tier2_joint_status"] == "joint_invalid"
        assert med_slot_a["tier3_joint_status"] == "joint_valid"

        w2_slot_a = res_t3["items"][item_w2_high["item_id"]]["candidates_by_slot"][item_w2_high["candidates"][0]["slot"]]
        assert w2_slot_a["deciding_tier"] == "tier2_sol_61_high"
        w2_slot_c = res_t3["items"][item_w2_high["item_id"]]["candidates_by_slot"][item_w2_high["candidates"][2]["slot"]]
        assert w2_slot_c["deciding_tier"] == "tier1_terra_61_high"

        im_t3 = agg_t3["inter_model_and_escalation"]
        rb3 = im_t3["tier3_resolution_breakdown"]
        assert im_t3["tier3_items_completed"] == 3 and im_t3["tier3_slots_completed"] == 8
        assert rb3["resolved_cleanly_total"] == 7 and rb3["still_uncertain_total"] == 1 and rb3["pending_tier3_slots"] == 0
        assert im_t3["inter_model_astra_vs_sol"]["all_tier3_escalated_slots"]["joint_status"]["n_slots"] == 8
        assert im_t3["inter_model_astra_vs_terra"]["all_tier3_escalated_slots"]["joint_status"]["n_slots"] == 8
        rep_t3_md = (t3_pipe_out / "vlm_proxy_diagnostic_report_v3.md").read_text(encoding="utf-8")
        assert DIAGNOSTIC_WATERMARK in rep_t3_md
        assert "Tier-3 Adjudication" in rep_t3_md
        assert "FashionIQ Multi-SKU Preservation Nuance" in rep_t3_md

        # 8. Mocked Tier-4 Pragmatic Adjudication (`--stage run_tier4_pragmatic` + 4-tier `aggregate`)
        assert not FORBIDDEN_BLIND_REGEX.search(STATIC_PRAGMATIC_PROMPT_PREFIX)
        assert STATIC_PRAGMATIC_PROMPT_PREFIX != STATIC_JUDGE_PROMPT_PREFIX
        assert "practical human" in STATIC_PRAGMATIC_PROMPT_PREFIX
        assert "last resort" in STATIC_PRAGMATIC_PROMPT_PREFIX

        t4_pipe_out = tmp_dir / "pipe_tier4"
        t4_pipe_out.mkdir(parents=True, exist_ok=True)
        t4_t1_mock = list(t1_records_mock)
        t4_t2_mock = list(t2_records_mock)
        t4_t3_mock: List[Dict[str, Any]] = []
        w1_res_slot_valid = w1_many_slots[0]
        w1_res_slot_unk = w1_many_slots[1]
        w2_res_slot_invalid = item_w2_high["candidates"][1]["slot"]
        for it in selected_t3_items:
            slots = [c["slot"] for c in it["candidates"]]
            if it["item_id"] == item_w1_med["item_id"]:
                t3_slots = ["A"]
                t3_resp = _make_mock_verdict(it, t3_slots, status_by_slot={"A": "satisfied"}, conf="high", needs_esc=False)
            elif it["item_id"] == item_w2_high["item_id"]:
                t3_slots = [w2_res_slot_invalid]
                t3_resp = _make_mock_verdict(it, t3_slots, status_by_slot={w2_res_slot_invalid: "violated"}, conf="medium", needs_esc=True)
            else:
                t3_slots = list(w1_many_slots)
                t3_resp = _make_mock_verdict(
                    it, t3_slots, status_by_slot={s: ("satisfied" if s == "A" else "violated") for s in t3_slots}, conf="high", needs_esc=False
                )
                for cand in t3_resp["candidates"]:
                    if cand["candidate_slot"] in (w1_res_slot_valid, w1_res_slot_unk):
                        cand["overall_confidence"] = "low"
                        cand["needs_escalation"] = True
                        cand["clause_verdicts"][0]["status"] = "unknown"
            t4_t3_mock.append(
                {
                    "item_id": it["item_id"],
                    "wave": assign_wave(unblind_items[it["item_id"]]),
                    "tier": "tier3",
                    "label_source": PROXY_LABEL_SOURCE,
                    "model_slug": "gpt-6-astra",
                    "reasoning_effort": "high",
                    "mode": "tier3_zoom",
                    "target_slots": t3_slots,
                    "usage": {"input_tokens": 900, "cached_input_tokens": 500, "output_tokens": 110, "reasoning_output_tokens": 40, "total_tokens": 1010},
                    "n_tool_calls": 0,
                    "response": t3_resp,
                }
            )
        (t4_pipe_out / "tier1_terra_61_high.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in t4_t1_mock), encoding="utf-8"
        )
        (t4_pipe_out / "tier2_sol_61_high.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in t4_t2_mock), encoding="utf-8"
        )
        # Write frozen Tier-2 -> Tier-3 queue first, then Tier-3 results + post-Tier-3 queue
        run_vlm_proxy_aggregation(pack_dir=pack_dir, key_path=key_path, banks_dir=banks_dir, out_dir=t4_pipe_out)
        (t4_pipe_out / "tier3_astra_6_high.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in t4_t3_mock), encoding="utf-8"
        )
        agg_pre_t4 = run_vlm_proxy_aggregation(
            pack_dir=pack_dir, key_path=key_path, banks_dir=banks_dir, out_dir=t4_pipe_out
        )
        assert agg_pre_t4["human_escalation_queue_post_tier3"]["n_total"] == 3
        orig_t4_hq2_csv = (t4_pipe_out / "human_escalation_queue_v3.csv").read_bytes()
        orig_t4_hq2_html = (t4_pipe_out / "human_escalation_queue_v3.html").read_bytes()
        orig_t4_hq3_csv = (t4_pipe_out / "human_escalation_queue_post_tier3_v3.csv").read_bytes()
        orig_t4_hq3_html = (t4_pipe_out / "human_escalation_queue_post_tier3_v3.html").read_bytes()

        t4_prefixes_seen: List[str] = []
        t4_order_seen: List[str] = []
        t4_calls = {"n": 0}

        def _mock_tier4_runner(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess:
            t4_calls["n"] += 1
            assert cmd[cmd.index("-m") + 1] == "gpt-6.1-sol"
            assert 'model_reasoning_effort="high"' in cmd
            i_idx = cmd.index("-i")
            dash_idx = cmd.index("-", i_idx + 1)
            attached_imgs = [Path(p) for p in cmd[i_idx + 1 : dash_idx]]
            assert 2 <= len(attached_imgs) <= 5
            for img_p in attached_imgs:
                assert not FORBIDDEN_BLIND_REGEX.search(img_p.name)
                with PIL.Image.open(img_p) as im:
                    assert len(im.getexif()) == 0
                    w, h = im.size
                    if img_p.name == "IMG_0_REF.jpg":
                        assert h - 36 <= 768 and w <= 768
                    elif img_p.name.startswith("IMG_CAND_"):
                        assert h - 36 <= 640 and w <= 640

            prompt_txt = kwargs["input"]
            prefix, payload_str = prompt_txt.split("\n\n--- ITEM INPUT ---\n", 1)
            assert prefix == STATIC_PRAGMATIC_PROMPT_PREFIX
            t4_prefixes_seen.append(prefix)
            for forbidden_str in ("Terra", "Sol", "Astra", "tier1", "tier2", "tier3", "mocked slot rationale"):
                assert forbidden_str not in prompt_txt, f"Tier 4 prompt leaked {forbidden_str!r}"
            assert not FORBIDDEN_BLIND_REGEX.search(prompt_txt)

            inp_obj = json.loads(payload_str)
            iid = inp_obj["item_id"]
            t4_order_seen.append(iid)
            slots = inp_obj["slots_to_evaluate"]
            b_it = blind_by_id[iid]
            if iid == item_w1_high_many["item_id"]:
                resp = _make_mock_verdict(
                    b_it,
                    slots,
                    status_by_slot={w1_res_slot_valid: "satisfied", w1_res_slot_unk: "unknown"},
                    conf="high",
                    needs_esc=False,
                )
                for cand in resp["candidates"]:
                    if cand["candidate_slot"] == w1_res_slot_unk:
                        cand["overall_confidence"] = "low"
                        cand["needs_escalation"] = True
            else:
                resp = _make_mock_verdict(
                    b_it,
                    slots,
                    status_by_slot={w2_res_slot_invalid: "violated"},
                    conf="high",
                    needs_esc=False,
                )

            out_p = Path(cmd[cmd.index("-o") + 1])
            out_p.write_text(json.dumps(resp), encoding="utf-8")
            stdout_ev = "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "mock_t4"}),
                    json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "{}"}}),
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {
                                "input_tokens": 1100,
                                "cached_input_tokens": 750,
                                "output_tokens": 140,
                                "reasoning_output_tokens": 50,
                            },
                        }
                    ),
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout_ev, stderr="")

        rc_t4, st_t4 = run_vlm_tier4_pragmatic_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=t4_pipe_out,
            workers=1,
            runner=_mock_tier4_runner,
        )
        assert rc_t4 == 0 and st_t4["tier4_completed_scheduled"] == 2 and st_t4["session_tier4_new"] == 2
        assert st_t4["tier4_slots_completed_total"] == 3 and st_t4["rubric"] == "pragmatic_human"
        assert len(set(t4_prefixes_seen)) == 1
        assert t4_order_seen == [item_w1_high_many["item_id"], item_w2_high["item_id"]]
        assert (t4_pipe_out / "tier4_sol_61_pragmatic_high.jsonl").is_file()
        assert (t4_pipe_out / "run_stats_tier4_pragmatic_vlm_proxy.json").is_file()

        # Tier-4 atomic resume (`delta=0`)
        t4_calls_before = t4_calls["n"]
        rc_t4_res, st_t4_res = run_vlm_tier4_pragmatic_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=t4_pipe_out,
            workers=2,
            runner=_mock_tier4_runner,
        )
        assert rc_t4_res == 0 and t4_calls["n"] - t4_calls_before == 0 and st_t4_res["session_tier4_new"] == 0

        # Tier-4 quota circuit breaker check
        t4_cb_out = tmp_dir / "t4_cb_test"
        t4_cb_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(t4_pipe_out / "human_escalation_queue_post_tier3_v3.csv", t4_cb_out / "human_escalation_queue_post_tier3_v3.csv")
        rc_t4_q, st_t4_q = run_vlm_tier4_pragmatic_pipeline(
            pack_dir=pack_dir,
            key_path=key_path,
            out_dir=t4_cb_out,
            workers=2,
            backoff_schedule=(0.01, 0.01),
            runner=_mock_quota_runner,
        )
        assert rc_t4_q == QUOTA_EXIT_CODE and st_t4_q["status"] == "PAUSED_QUOTA_LIMIT"

        # 4-Tier Aggregation (`Tier4 > Tier3 > Tier2 > Tier1`) + preservation of BOTH prior CSV/HTML queues
        agg_t4 = run_vlm_proxy_aggregation(
            pack_dir=pack_dir, key_path=key_path, banks_dir=banks_dir, out_dir=t4_pipe_out
        )
        assert (t4_pipe_out / "human_escalation_queue_v3.csv").read_bytes() == orig_t4_hq2_csv
        assert (t4_pipe_out / "human_escalation_queue_v3.html").read_bytes() == orig_t4_hq2_html
        assert (t4_pipe_out / "human_escalation_queue_post_tier3_v3.csv").read_bytes() == orig_t4_hq3_csv
        assert (t4_pipe_out / "human_escalation_queue_post_tier3_v3.html").read_bytes() == orig_t4_hq3_html

        post4_hq = agg_t4["human_escalation_queue_post_tier4"]
        assert post4_hq is not None and post4_hq["n_total"] == 1 and post4_hq["n_high"] == 1 and post4_hq["n_medium"] == 0
        post4_csv_p = Path(post4_hq["csv_path"])
        post4_html_p = Path(post4_hq["html_path"])
        assert post4_csv_p.name == "human_escalation_queue_post_tier4_v3.csv" and post4_csv_p.is_file()
        assert post4_html_p.name == "human_escalation_queue_post_tier4_v3.html" and post4_html_p.is_file()
        assert not FORBIDDEN_BLIND_REGEX.search(post4_html_p.read_text(encoding="utf-8"))
        assert "escalation_images_post_tier4/" in post4_html_p.read_text(encoding="utf-8")
        post4_imgs = list((t4_pipe_out / "escalation_images_post_tier4").glob("*.jpg"))
        assert len(post4_imgs) == 2
        for p4_im in post4_imgs:
            assert not FORBIDDEN_BLIND_REGEX.search(p4_im.name)
            with PIL.Image.open(p4_im) as im:
                assert len(im.getexif()) == 0

        res_t4 = json.loads((t4_pipe_out / "resolved_vlm_proxy_labels_v3.json").read_text(encoding="utf-8"))
        assert res_t4["n_raters"] == 4
        t4_slot_val = res_t4["items"][item_w1_high_many["item_id"]]["candidates_by_slot"][w1_res_slot_valid]
        assert t4_slot_val["deciding_tier"] == "tier4_sol_61_pragmatic_high"
        assert t4_slot_val["joint_status"] == "joint_valid"
        assert t4_slot_val["tier3_joint_status"] == "unknown"
        assert t4_slot_val["tier4_joint_status"] == "joint_valid"

        im_t4 = agg_t4["inter_model_and_escalation"]
        rb4 = im_t4["tier4_pragmatic_resolution_breakdown"]
        assert im_t4["tier4_items_completed"] == 2 and im_t4["tier4_slots_completed"] == 3
        assert im_t4["deciding_tier_slot_counts"]["tier4_sol_61_pragmatic_high"] == 3
        assert rb4["post_tier3_residual_items"] == 2 and rb4["post_tier3_residual_slots"] == 3
        assert rb4["resolved_cleanly_total"] == 2
        assert rb4["resolved_cleanly_joint_valid"] == 1
        assert rb4["resolved_cleanly_joint_invalid"] == 1
        assert rb4["still_uncertain_total"] == 1 and rb4["still_unknown_joint"] == 1
        assert rb4["pending_tier4_slots"] == 0 and rb4["residual_human_queue_post_tier4_total"] == 1

        rep_t4_md = (t4_pipe_out / "vlm_proxy_diagnostic_report_v3.md").read_text(encoding="utf-8")
        assert DIAGNOSTIC_WATERMARK in rep_t4_md
        assert "## 2b. Tier-4 Pragmatic Resolution" in rep_t4_md

    return {
        "stage": "selftest",
        "passed": True,
        "live_codex_calls": 0,
        "original_image_resolution_audit": res_audit,
        "mocked_10_item_run": {
            "tier1_completed": st1["tier1_completed_scheduled"],
            "tier2_completed": st1["tier2_completed_scheduled"],
            "n_codex_calls_before_resume": calls_before,
            "n_codex_calls_on_resume_delta": call_counter["n"] - calls_before,
            "prompt_prefix_identical": True,
        },
        "mocked_tier3_run": {
            "tier3_items_completed": st_t3["tier3_completed_scheduled"],
            "tier3_slots_completed": st_t3["tier3_slots_completed_total"],
            "priority_order_verified": True,
            "n_codex_calls_on_resume_delta": t3_calls["n"] - t3_calls_before,
            "resolved_cleanly": rb3["resolved_cleanly_total"],
            "still_uncertain_post_tier3": rb3["still_uncertain_total"],
            "tier2_queue_preserved_byte_identical": True,
            "minor1_rc0_bare_429_ignored": True,
        },
        "mocked_tier4_pragmatic_run": {
            "tier4_items_completed": st_t4["tier4_completed_scheduled"],
            "tier4_slots_completed": st_t4["tier4_slots_completed_total"],
            "pragmatic_prompt_prefix_identical": True,
            "n_codex_calls_on_resume_delta": t4_calls["n"] - t4_calls_before,
            "resolved_cleanly": rb4["resolved_cleanly_total"],
            "resolved_joint_valid": rb4["resolved_cleanly_joint_valid"],
            "resolved_joint_invalid": rb4["resolved_cleanly_joint_invalid"],
            "still_unknown_post_tier4": rb4["still_uncertain_total"],
            "tier2_and_post_tier3_queues_preserved_byte_identical": True,
        },
        "circuit_breaker_test": {
            "exit_code": rc_q,
            "status": st_q["status"],
            "tier3_exit_code": rc_t3_q,
            "tier4_exit_code": rc_t4_q,
        },
        "aggregator_test": {
            "gpu_calls": agg["gpu_calls"],
            "n_model_arms": agg["locked_banks_aggregation"]["n_model_arms"],
            "human_queue_counts": {
                "total": agg["human_escalation_queue"]["n_total"],
                "high": agg["human_escalation_queue"]["n_high"],
                "medium": agg["human_escalation_queue"]["n_medium"],
            },
            "post_tier3_queue_counts": {
                "total": post_hq["n_total"],
                "high": post_hq["n_high"],
                "medium": post_hq["n_medium"],
            },
            "post_tier4_queue_counts": {
                "total": post4_hq["n_total"],
                "high": post4_hq["n_high"],
                "medium": post4_hq["n_medium"],
            },
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tiered Zero-Leak VLM Proxy Judge Pipeline (v3)")
    p.add_argument(
        "--stage",
        choices=("run", "run_tier3", "run_tier4_pragmatic", "aggregate", "dry_run", "selftest"),
        required=True,
    )
    p.add_argument("--waves", type=str, default=",".join(WAVE_ORDER))
    p.add_argument("--pilot", type=int, default=None)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    p.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    p.add_argument("--banks-dir", type=Path, default=DEFAULT_BANKS_DIR)
    p.add_argument("--tier1-model", type=str, default="gpt-6.1-terra")
    p.add_argument("--tier2-model", type=str, default="gpt-6.1-sol")
    p.add_argument("--tier3-model", type=str, default="gpt-6-astra")
    p.add_argument("--tier4-model", type=str, default="gpt-6.1-sol")
    p.add_argument("--reasoning-effort", type=str, default="high")
    p.add_argument("--audit-rate", type=float, default=0.10)
    p.add_argument("--audit-seed", type=int, default=CALIBRATION_AUDIT_SEED)
    p.add_argument("--skip-tier2", action="store_true")
    p.add_argument("--timeout-sec", type=int, default=None)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    waves = tuple(w.strip() for w in args.waves.split(",") if w.strip())
    if args.timeout_sec is not None:
        timeout_sec = int(args.timeout_sec)
    elif args.stage == "run_tier3":
        timeout_sec = 360
    elif args.stage == "run_tier4_pragmatic":
        timeout_sec = 300
    else:
        timeout_sec = 240

    if args.stage == "selftest":
        res = run_selftest(pack_dir=args.pack_dir, key_path=args.key_path, banks_dir=args.banks_dir)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res.get("passed") else 1)

    if args.stage == "dry_run":
        res = run_dry_run(
            pack_dir=args.pack_dir,
            key_path=args.key_path,
            waves=waves,
            pilot=args.pilot,
            tier1_model=args.tier1_model,
            tier2_model=args.tier2_model,
            tier3_model=args.tier3_model,
            tier4_model=args.tier4_model,
            reasoning_effort=args.reasoning_effort,
            audit_rate=args.audit_rate,
            audit_seed=args.audit_seed,
            out_dir=args.out_dir,
        )
        print(json.dumps(res, indent=2))
        sys.exit(0)

    if args.stage == "run":
        rc, stats = run_vlm_judge_pipeline(
            pack_dir=args.pack_dir,
            key_path=args.key_path,
            out_dir=args.out_dir,
            waves=waves,
            pilot=args.pilot,
            workers=args.workers,
            tier1_model=args.tier1_model,
            tier2_model=args.tier2_model,
            reasoning_effort=args.reasoning_effort,
            audit_rate=args.audit_rate,
            audit_seed=args.audit_seed,
            skip_tier2=args.skip_tier2,
            timeout_sec=timeout_sec,
        )
        print(json.dumps(stats, indent=2))
        sys.exit(rc)

    if args.stage == "run_tier3":
        rc, stats = run_vlm_tier3_pipeline(
            pack_dir=args.pack_dir,
            key_path=args.key_path,
            out_dir=args.out_dir,
            waves=waves,
            pilot=args.pilot,
            workers=args.workers,
            tier3_model=args.tier3_model,
            reasoning_effort=args.reasoning_effort,
            timeout_sec=timeout_sec,
        )
        print(json.dumps(stats, indent=2))
        sys.exit(rc)

    if args.stage == "run_tier4_pragmatic":
        rc, stats = run_vlm_tier4_pragmatic_pipeline(
            pack_dir=args.pack_dir,
            key_path=args.key_path,
            out_dir=args.out_dir,
            waves=waves,
            pilot=args.pilot,
            workers=args.workers,
            tier4_model=args.tier4_model,
            reasoning_effort=args.reasoning_effort,
            timeout_sec=timeout_sec,
        )
        print(json.dumps(stats, indent=2))
        sys.exit(rc)

    if args.stage == "aggregate":
        res = run_vlm_proxy_aggregation(
            pack_dir=args.pack_dir,
            key_path=args.key_path,
            banks_dir=args.banks_dir,
            out_dir=args.out_dir,
            audit_rate=args.audit_rate,
            audit_seed=args.audit_seed,
            skip_tier2=args.skip_tier2,
        )
        print(
            json.dumps(
                {k: v for k, v in res.items() if k != "locked_banks_aggregation"}
                | {"n_model_arms": res["locked_banks_aggregation"]["n_model_arms"]},
                indent=2,
            )
        )
        sys.exit(0)


if __name__ == "__main__":
    main()

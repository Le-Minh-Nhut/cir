#!/usr/bin/env python3
"""Repaired V05 Compositional Generalization Module (v3).

Implements Prompt v3 Section 6 (6.1 - 6.4):
  1. Explicit Separated Ontology (`color`, `sleeve_length`, `pattern`, `unknown`),
     strictly separating `sleeve_length` from `pattern` (`printed + long_sleeve` is valid for BOTH)
     and treating unmentioned captions as `unknown` (`missing != absent`), tagged `proxy_heuristic`.
  2. Full Leakage Auditor (`audit_v05_split_leakage`): checks `ref`, `pos`, `neg`, `single`, and
     `gallery` pools for held-out combinations via BOTH narrow regexes and expanded synonyms
     (e.g., `"longer sleeves"`, `"dark"`, `"pattern"`), reports `unknown_unannotated_rate`,
     and sets `zero_leakage_certified = False` whenever ANY leak OR unannotated `unknown` exists.
  3. Multi-Positive Masked Atomic Loss (`multi_positive_masked_infonce`) + `build_atomic_relevance_matrix`:
     implements `-log(sum_{p in P_i} exp(s_{i,p}/tau) / sum_{c in P_i U N_i} exp(s_{i,c}/tau))`
     over `{+1: verified_pos, -1: verified_neg, 0: unknown_masked}` without pushing apart
     distinct valid candidate IDs or leaking gradients to `0`-masked entries.
  4. Fixed `combination_id = f"{color}+{attr}"`, Leave-One-Combination-Out (LOO) sensitivity, and
     separate cluster bootstrap CIs by `combination_id` vs `source_group_id`.
  5. Complete Head/Combiner Persistence (`save_v05_head_bundle`, `load_v05_head_bundle`) with
     `init_hash`, `config` mismatch guard, `dev_curve`, and full `per_episode_records`, plus the
     `run_v05_official_unseen_train` gate keeping official unseen retraining at `awaiting_human`
     until verified semantic labels cover the split.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v3.semantic_labels_v3 import ALLOWED_PRODUCTION_LABEL_SOURCES  # noqa: E402

COLOR_VALUES: Tuple[str, ...] = (
    "black",
    "white",
    "red",
    "blue",
    "green",
    "yellow",
    "pink",
    "purple",
    "gray",
    "brown",
    "orange",
)
SLEEVE_VALUES: Tuple[str, ...] = (
    "sleeveless",
    "short_sleeve",
    "three_quarter_sleeve",
    "long_sleeve",
)
PATTERN_VALUES: Tuple[str, ...] = (
    "solid",
    "printed",
    "striped",
    "floral",
    "plaid",
    "polka_dot",
    "graphic",
)

ONTOLOGY_AXES: Dict[str, Tuple[str, ...]] = {
    "color": COLOR_VALUES,
    "sleeve_length": SLEEVE_VALUES,
    "pattern": PATTERN_VALUES,
}

# Narrow v2-compatible patterns vs expanded synonym patterns (catching A04b_synonym_leak!)
NARROW_PATTERNS: Dict[Tuple[str, str], str] = {
    ("color", "black"): r"\bblack\b",
    ("color", "white"): r"\bwhite\b",
    ("color", "red"): r"\b(red|burgundy|maroon|crimson|wine)\b",
    ("color", "blue"): r"\b(blue|navy|teal|denim|turquoise|azure)\b",
    ("color", "green"): r"\b(green|olive|emerald|mint|lime)\b",
    ("color", "yellow"): r"\b(yellow|gold|mustard)\b",
    ("color", "pink"): r"\b(pink|magenta|rose|fuchsia|coral)\b",
    ("color", "purple"): r"\b(purple|violet|lavender|plum)\b",
    ("color", "gray"): r"\b(grey|gray|charcoal|silver)\b",
    ("color", "brown"): r"\b(brown|tan|beige|khaki|chocolate|camel)\b",
    ("color", "orange"): r"\b(orange|peach|tangerine|rust)\b",
    ("sleeve_length", "long_sleeve"): r"\b(long\s*-?\s*sleeves?|full\s*-?\s*sleeves?)\b",
    ("sleeve_length", "short_sleeve"): r"\b(short\s*-?\s*sleeves?|half\s*-?\s*sleeves?)\b",
    ("sleeve_length", "three_quarter_sleeve"): r"\b(three\s*-?\s*quarter\s*-?\s*sleeves?|3/4\s*-?\s*sleeves?)\b",
    ("sleeve_length", "sleeveless"): r"\b(sleeveless|no\s+sleeves?|tank\s+top|spaghetti\s+straps?|strapless)\b",
    ("pattern", "solid"): r"\b(solid|plain|no\s+pattern|no\s+print|no\s+graphic|no\s+logo)\b",
    ("pattern", "printed"): r"\b(print|printed|graphic|logo|text|writing|words|lettering)\b",
    ("pattern", "striped"): r"\b(stripes?|striped)\b",
    ("pattern", "floral"): r"\b(floral|flowers?|blossom)\b",
    ("pattern", "plaid"): r"\b(plaid|tartan|checkered|checked|gingham)\b",
    ("pattern", "polka_dot"): r"\b(polka\s*-?\s*dots?|dotted|dots)\b",
    ("pattern", "graphic"): r"\b(graphic|artwork|illustration)\b",
}

SYNONYM_EXTRA_PATTERNS: Dict[Tuple[str, str], str] = {
    ("color", "black"): r"\b(ebony|jet|onyx|charcoal\s+black|shiny\s+black|dark\b(?!\s+(?:blue|green|red|gray|grey|brown|pink|purple)))\b",
    ("color", "white"): r"\b(ivory|cream|off\s*-?\s*white|snow\s+white)\b",
    ("color", "red"): r"\b(scarlet|cherry|ruby|rust\s+red)\b",
    ("color", "blue"): r"\b(cobalt|royal\s+blue|sky\s+blue|sapphire|indigo)\b",
    ("color", "gray"): r"\b(ash|slate|heather\s+grey|heather\s+gray)\b",
    ("sleeve_length", "long_sleeve"): r"\b(longer\s+sleeves?|long\s*-?\s*sleeved|lengthen(?:ed)?\s+sleeves?|sleeves?\s+(?:are|look)\s+longer|full\s*-?\s*length\s+sleeves?|extended\s+sleeves?)\b",
    ("sleeve_length", "short_sleeve"): r"\b(shorter\s+sleeves?|short\s*-?\s*sleeved|cap\s*-?\s*sleeves?|tee\s+sleeves?)\b",
    ("sleeve_length", "sleeveless"): r"\b(without\s+sleeves?|halter|camisole|no\s+arm\s+coverage|bare\s+shoulders?)\b",
    ("pattern", "printed"): r"\b(pattern(?:ed)?|motif|prints|script|monogram|all\s*-?\s*over\s+design)\b",
    ("pattern", "solid"): r"\b(unpatterned|monochrome|single\s*-?\s*color)\b",
    ("pattern", "striped"): r"\b(pinstripe|pinstriped|chevron)\b",
}

_COMPILED_NARROW = {k: re.compile(v, re.I) for k, v in NARROW_PATTERNS.items()}
_COMPILED_SYNONYM = {k: re.compile(v, re.I) for k, v in SYNONYM_EXTRA_PATTERNS.items()}
_NEG_PRE_RX = re.compile(r"\b(no|not|without|instead\s+of|rather\s+than|less|remove)\b", re.I)


def make_combination_id(color: str, attr_or_style: str) -> str:
    """Canonical combination ID independent of episode_id (`color+attr`)."""
    c = str(color).strip().lower()
    a = str(attr_or_style).strip().lower()
    if a in ("long sleeves", "long_sleeves"):
        a = "long_sleeve"
    elif a in ("short sleeves", "short_sleeves"):
        a = "short_sleeve"
    elif a in ("stripes",):
        a = "striped"
    return f"{c}+{a}"


def normalize_combination_id(raw_key: str) -> str:
    """Normalize v2 `color=black__style=long_sleeve` or `black+long_sleeve` to canonical `black+long_sleeve`."""
    s = str(raw_key).strip().lower()
    m = re.match(r"^color=([a-z_]+)__(?:style|attr)=([a-z0-9_]+)$", s)
    if m:
        return make_combination_id(m.group(1), m.group(2))
    if "+" in s:
        c, a = s.split("+", 1)
        return make_combination_id(c, a)
    return s


def assert_valid_combination_id(combination_id: str, episode_id: Optional[str] = None) -> None:
    """Ensure combination_id does NOT embed episode_id or trailing numeric episode index."""
    if not combination_id or not isinstance(combination_id, str):
        raise ValueError(f"Invalid combination_id={combination_id!r}")
    if episode_id and str(episode_id) in combination_id:
        raise ValueError(f"combination_id={combination_id!r} embeds episode_id={episode_id!r}")
    if re.search(r"_\d+$", combination_id):
        raise ValueError(f"combination_id={combination_id!r} appears to embed trailing episode index")


def extract_axis_values_proxy(
    captions: Union[str, Sequence[str]],
    include_synonyms: bool = True,
) -> Dict[str, Any]:
    """Extract separated axis values from captions WITHOUT conflating sleeve_length and pattern.

    Missing axes remain `'unknown'` (NEVER `'absent'`), and every output carries
    `label_source='proxy_heuristic'` so it can never be mistaken for ground truth.
    """
    cap_list = [captions] if isinstance(captions, str) else [str(c) for c in captions]
    pos_by_axis: Dict[str, set] = {ax: set() for ax in ONTOLOGY_AXES}
    neg_by_axis: Dict[str, set] = {ax: set() for ax in ONTOLOGY_AXES}
    synonym_hits: List[Tuple[str, str, str]] = []
    narrow_hits: List[Tuple[str, str, str]] = []

    def _is_negated(cap: str, start_idx: int, val: str) -> bool:
        if val in ("sleeveless", "solid"):
            return False
        pre = cap[max(0, start_idx - 22) : start_idx]
        # Restrict negation check to after the last clause separator so "no sleeves and is red" does not negate "red"
        local_pre = re.split(r"(?:\band\b|[,;])", pre, flags=re.I)[-1]
        return bool(_NEG_PRE_RX.search(local_pre))

    for cap in cap_list:
        for (ax, val), rx in _COMPILED_NARROW.items():
            for m in rx.finditer(cap):
                if _is_negated(cap, m.start(), val):
                    neg_by_axis[ax].add(val)
                else:
                    pos_by_axis[ax].add(val)
                    narrow_hits.append((ax, val, m.group(0)))
        if include_synonyms:
            for (ax, val), rx in _COMPILED_SYNONYM.items():
                for m in rx.finditer(cap):
                    if _is_negated(cap, m.start(), val):
                        neg_by_axis[ax].add(val)
                    else:
                        pos_by_axis[ax].add(val)
                        synonym_hits.append((ax, val, m.group(0)))

    axes_out: Dict[str, Any] = {}
    for ax in ONTOLOGY_AXES:
        vals = sorted(pos_by_axis[ax])
        axes_out[ax] = tuple(vals) if vals else "unknown"

    return {
        **axes_out,
        "negated": {ax: tuple(sorted(neg_by_axis[ax])) for ax in ONTOLOGY_AXES if neg_by_axis[ax]},
        "narrow_hits": narrow_hits,
        "synonym_hits": synonym_hits,
        "label_source": "proxy_heuristic",
        "proxy_warning": "Caption heuristic only; missing != absent; never use as verified ground truth.",
    }


def is_valid_for_atomic_query(
    cand_truth: Dict[str, Any],
    axis: str,
    value: str,
    preserve_ok: Union[bool, str, None] = True,
    task_mode: str = "reference_conditioned",
) -> Union[bool, str]:
    """Evaluate whether a candidate is valid (`True`), invalid (`False`), or `'unknown'` for an atomic query.

    - `printed + long_sleeve` IS `True` for `('sleeve_length', 'long_sleeve')` AND `True` for `('pattern', 'printed')`.
    - Missing / `'unknown'` axis returns `'unknown'` (NEVER `False`).
    - In `reference_conditioned` mode, `preserve_ok is False` yields `False` even when `axis/value` matches;
      `preserve_ok in ('unknown', None)` yields `'unknown'`.
    """
    if axis not in ONTOLOGY_AXES:
        raise ValueError(f"Unknown ontology axis={axis!r}; valid={tuple(ONTOLOGY_AXES.keys())}")
    if task_mode not in ("reference_conditioned", "attribute_only"):
        raise ValueError(f"Invalid task_mode={task_mode!r}")

    ax_val = cand_truth.get(axis, "unknown")
    if ax_val == "unknown" or ax_val is None:
        return "unknown"

    if isinstance(ax_val, str):
        ax_set = {ax_val}
    else:
        ax_set = set(ax_val)

    if not ax_set:
        return "unknown"

    attr_match = value in ax_set
    if not attr_match:
        return False

    if task_mode == "reference_conditioned":
        if preserve_ok is False:
            return False
        if preserve_ok in ("unknown", None):
            return "unknown"
    return True


# ---------------------------------------------------------------------------
# 2. Full Split Leakage Auditor (ref / pos / neg / single / gallery + synonyms)
# ---------------------------------------------------------------------------


def _extract_image_captions(fiq_captions: Optional[Dict[str, Sequence[str]]], img_id: str) -> List[str]:
    if not fiq_captions:
        return []
    return list(fiq_captions.get(img_id, []))


def audit_v05_split_leakage(
    v05_split: Dict[str, Any],
    fiq_captions: Optional[Dict[str, Sequence[str]]] = None,
    verified_truth_by_img: Optional[Dict[str, Dict[str, Any]]] = None,
    gallery_pool_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Audit V05 train/dev/test/gallery pools for image overlaps, narrow leaks, synonym leaks,
    and unannotated `unknown` attributes.

    `zero_leakage_certified` is True ONLY when image overlaps == 0, narrow leaks == 0,
    synonym leaks == 0, AND `unknown_unannotated_rate == 0.0`.
    """
    unseen_test_combos = {normalize_combination_id(k) for k in v05_split.get("unseen_test_keys", [])}
    unseen_dev_combos = {normalize_combination_id(k) for k in v05_split.get("unseen_dev_keys", [])}
    heldout_combos = unseen_test_combos | unseen_dev_combos

    train_combo = v05_split.get("train_combo", [])
    train_single = v05_split.get("train_single", [])
    dev_eps = v05_split.get("dev_seen", []) + v05_split.get("dev_unseen", [])
    test_eps = v05_split.get("test_seen", []) + v05_split.get("test_unseen", [])

    # 1. Validate combination_id invariance across all episodes
    combo_id_violations: List[str] = []
    for ep in train_combo + dev_eps + test_eps:
        raw_c = ep.get("combination_id") or make_combination_id(ep["color"], ep["style"])
        try:
            assert_valid_combination_id(raw_c, ep.get("episode_id"))
        except ValueError as exc:
            combo_id_violations.append(str(exc))

    # 2. Image overlap audit across splits
    train_slots: List[Tuple[str, str, Optional[str]]] = []
    for e in train_combo:
        for role_k in ("ref_id", "pos_id", "neg_10", "neg_01", "neg_00"):
            if role_k in e and e[role_k]:
                train_slots.append((f"train_combo:{role_k}", str(e[role_k]), e.get("text_AB") if role_k == "pos_id" else None))
    for e in train_single:
        for role_k in ("ref_id", "pos_id", "neg_id"):
            if role_k in e and e[role_k]:
                train_slots.append((f"train_single:{role_k}", str(e[role_k]), e.get("text") if role_k == "pos_id" else None))

    train_imgs = {iid for _, iid, _ in train_slots}
    dev_imgs = {str(x) for e in dev_eps for x in [e.get("ref_id")] + list(e.get("pool_ids", [])) if x}
    test_imgs = {str(x) for e in test_eps for x in [e.get("ref_id")] + list(e.get("pool_ids", [])) if x}

    img_overlaps = {
        "train_dev": len(train_imgs & dev_imgs),
        "train_test": len(train_imgs & test_imgs),
        "dev_test": len(dev_imgs & test_imgs),
    }

    # 3. Check held-out combination leaks (narrow + synonym) and unannotated unknowns across all train pools + optional gallery
    all_check_slots: List[Tuple[str, str, Optional[str]]] = list(train_slots)
    for gid in (gallery_pool_ids or []):
        all_check_slots.append(("gallery_pool", str(gid), None))

    narrow_leaks: List[Dict[str, Any]] = []
    synonym_leaks: List[Dict[str, Any]] = []
    unknown_by_role: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "unknown_any_axis": 0})
    total_slots_checked = 0
    total_unknown_slots = 0

    for role, iid, fallback_txt in all_check_slots:
        total_slots_checked += 1
        unknown_by_role[role]["total"] += 1

        if verified_truth_by_img and iid in verified_truth_by_img:
            vt = verified_truth_by_img[iid]
            cols = vt.get("color", "unknown")
            slvs = vt.get("sleeve_length", "unknown")
            pats = vt.get("pattern", "unknown")
            has_unk = any(v == "unknown" or not v for v in (cols, slvs, pats))
            if has_unk:
                total_unknown_slots += 1
                unknown_by_role[role]["unknown_any_axis"] += 1
            col_set = set() if cols == "unknown" else ({cols} if isinstance(cols, str) else set(cols))
            attr_set = set()
            for v in (slvs, pats):
                if v != "unknown" and v:
                    attr_set.update({v} if isinstance(v, str) else set(v))
            for c in col_set:
                for a in attr_set:
                    ck = make_combination_id(c, a)
                    if ck in heldout_combos:
                        narrow_leaks.append({"role": role, "image_id": iid, "combo": ck, "source": "verified"})
            continue

        caps = _extract_image_captions(fiq_captions, iid)
        if not caps and fallback_txt:
            caps = [fallback_txt]

        if not caps:
            total_unknown_slots += 1
            unknown_by_role[role]["unknown_any_axis"] += 1
            continue

        p_narrow = extract_axis_values_proxy(caps, include_synonyms=False)
        p_syn = extract_axis_values_proxy(caps, include_synonyms=True)

        # Unannotated if color == 'unknown' OR (sleeve_length == 'unknown' AND pattern == 'unknown')
        if p_syn["color"] == "unknown" or (p_syn["sleeve_length"] == "unknown" and p_syn["pattern"] == "unknown"):
            total_unknown_slots += 1
            unknown_by_role[role]["unknown_any_axis"] += 1

        n_cols = set() if p_narrow["color"] == "unknown" else set(p_narrow["color"])
        n_attrs = set()
        for ax in ("sleeve_length", "pattern"):
            if p_narrow[ax] != "unknown":
                n_attrs.update(p_narrow[ax])
        narrow_combos = {make_combination_id(c, a) for c in n_cols for a in n_attrs} & heldout_combos
        for ck in sorted(narrow_combos):
            narrow_leaks.append({"role": role, "image_id": iid, "combo": ck, "source": "narrow_caption"})

        s_cols = set() if p_syn["color"] == "unknown" else set(p_syn["color"])
        s_attrs = set()
        for ax in ("sleeve_length", "pattern"):
            if p_syn[ax] != "unknown":
                s_attrs.update(p_syn[ax])
        syn_only_combos = ({make_combination_id(c, a) for c in s_cols for a in s_attrs} & heldout_combos) - narrow_combos
        for ck in sorted(syn_only_combos):
            synonym_leaks.append(
                {
                    "role": role,
                    "image_id": iid,
                    "combo": ck,
                    "synonym_hits": p_syn["synonym_hits"],
                    "captions": caps[:2],
                }
            )

    unk_rate = total_unknown_slots / max(total_slots_checked, 1)
    zero_leak_cert = (
        sum(img_overlaps.values()) == 0
        and len(combo_id_violations) == 0
        and len(narrow_leaks) == 0
        and len(synonym_leaks) == 0
        and total_unknown_slots == 0
    )

    return {
        "zero_leakage_certified": zero_leak_cert,
        "image_overlaps": img_overlaps,
        "combo_id_violations": combo_id_violations,
        "narrow_leak_count": len(narrow_leaks),
        "synonym_leak_count": len(synonym_leaks),
        "narrow_leaks": narrow_leaks[:50],
        "synonym_leaks": synonym_leaks[:50],
        "total_slots_checked": total_slots_checked,
        "total_unknown_slots": total_unknown_slots,
        "unknown_unannotated_rate": unk_rate,
        "unknown_by_role": dict(sorted(unknown_by_role.items())),
        "label_source": "verified" if verified_truth_by_img else "proxy_heuristic",
    }


# ---------------------------------------------------------------------------
# 3. Multi-Positive Masked Atomic Loss & Relevance Matrix
# ---------------------------------------------------------------------------


def build_atomic_relevance_matrix(
    query_specs: Sequence[Dict[str, Any]],
    candidate_specs: Sequence[Dict[str, Any]],
    task_mode: str = "reference_conditioned",
) -> torch.Tensor:
    """Build relevance matrix `[B, C]` with values in `{+1: verified_pos, -1: verified_neg, 0: unknown_masked}`.

    `query_specs[i]` has `{"axis": ..., "value": ...}` (or `clauses: [(axis, val), ...]` for joint).
    `candidate_specs[j]` has `{"truth": {color, sleeve_length, pattern}, "preserve_ok": True|False|"unknown"}`
    or per-query `preserve_ok_by_query` if preservation depends on the query's reference image!
    """
    B = len(query_specs)
    C = len(candidate_specs)
    mat = torch.zeros((B, C), dtype=torch.long)

    for i, qs in enumerate(query_specs):
        clauses: Sequence[Tuple[str, str]]
        if "clauses" in qs:
            clauses = qs["clauses"]
        else:
            clauses = [(qs["axis"], qs["value"])]
        qid = qs.get("query_id")
        for j, cs in enumerate(candidate_specs):
            truth = cs.get("truth", cs)
            pres = cs.get("preserve_ok", True)
            if isinstance(pres, dict) and qid is not None:
                pres = pres.get(qid, "unknown")

            verdicts = [
                is_valid_for_atomic_query(truth, ax, val, preserve_ok=pres, task_mode=task_mode)
                for ax, val in clauses
            ]
            if any(v is False for v in verdicts):
                mat[i, j] = -1
            elif all(v is True for v in verdicts):
                mat[i, j] = 1
            else:
                mat[i, j] = 0
    return mat


def multi_positive_masked_infonce(
    logits: torch.Tensor,
    relevance_matrix: torch.Tensor,
    tau: float = 0.07,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute numerically stable multi-positive InfoNCE over verified P_i and N_i, masking 0 (`unknown`).

    L_i = -log( sum_{p in P_i} exp(s_{i,p}/tau) / sum_{c in P_i U N_i} exp(s_{i,c}/tau) )
    Rows lacking >=1 verified positive AND >=1 verified negative are skipped safely.
    """
    if logits.shape != relevance_matrix.shape:
        raise ValueError(f"Shape mismatch: logits={tuple(logits.shape)} vs relevance={tuple(relevance_matrix.shape)}")
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")

    pos_mask = relevance_matrix == 1
    neg_mask = relevance_matrix == -1
    valid_mask = pos_mask | neg_mask
    unk_mask = relevance_matrix == 0

    if not bool((pos_mask | neg_mask | unk_mask).all()):
        raise ValueError("relevance_matrix entries must strictly be in {-1, 0, +1}")

    has_pos = pos_mask.any(dim=1)
    has_neg = neg_mask.any(dim=1)
    active_rows = has_pos & has_neg

    n_rows = int(logits.shape[0])
    n_active = int(active_rows.sum().item())
    n_skipped = n_rows - n_active
    total_elems = max(int(relevance_matrix.numel()), 1)
    stats = {
        "n_rows": n_rows,
        "n_active": n_active,
        "n_skipped_no_supervision": n_skipped,
        "frac_pos": float(pos_mask.sum().item()) / total_elems,
        "frac_neg": float(neg_mask.sum().item()) / total_elems,
        "frac_unknown": float(unk_mask.sum().item()) / total_elems,
        "mean_pos_per_active_row": float(pos_mask[active_rows].sum().item() / max(n_active, 1)),
    }

    if n_active == 0:
        return logits.sum() * 0.0, stats

    scaled = logits[active_rows] / float(tau)
    pm = pos_mask[active_rows]
    vm = valid_mask[active_rows]

    # Stable logsumexp WITHOUT inserting -inf into exp/autograd!
    neg_large = torch.finfo(scaled.dtype).min
    den_shift = scaled.masked_fill(~vm, neg_large).max(dim=1, keepdim=True).values.detach()
    den_exp = torch.exp((scaled - den_shift).masked_fill(~vm, 0.0)) * vm.to(scaled.dtype)
    log_den = den_shift.squeeze(1) + torch.log(den_exp.sum(dim=1).clamp_min(1e-30))

    num_shift = scaled.masked_fill(~pm, neg_large).max(dim=1, keepdim=True).values.detach()
    num_exp = torch.exp((scaled - num_shift).masked_fill(~pm, 0.0)) * pm.to(scaled.dtype)
    log_num = num_shift.squeeze(1) + torch.log(num_exp.sum(dim=1).clamp_min(1e-30))

    per_row_loss = -(log_num - log_den)
    return per_row_loss.mean(), stats


# ---------------------------------------------------------------------------
# 4. Fixed combination_id, LOO Sensitivity & Cluster-Correct Bootstrap CIs
# ---------------------------------------------------------------------------


def _cluster_boot(vals: Sequence[float], clusters: Sequence[str], n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    if not vals:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_clusters": 0}
    by_c: Dict[str, List[float]] = defaultdict(list)
    for v, c in zip(vals, clusters):
        by_c[str(c)].append(float(v))
    ckeys = sorted(by_c.keys())
    pt = float(np.mean(vals))
    if len(ckeys) < 2:
        return {"mean": pt, "ci_low": pt, "ci_high": pt, "n": len(vals), "n_clusters": len(ckeys)}
    rng = np.random.default_rng(seed)
    cs = np.array([sum(by_c[k]) for k in ckeys], dtype=np.float64)
    cc = np.array([len(by_c[k]) for k in ckeys], dtype=np.float64)
    idx = rng.integers(0, len(ckeys), size=(n_boot, len(ckeys)))
    bm = cs[idx].sum(axis=1) / np.maximum(cc[idx].sum(axis=1), 1.0)
    return {
        "mean": pt,
        "ci_low": float(np.quantile(bm, 0.025)),
        "ci_high": float(np.quantile(bm, 0.975)),
        "n": len(vals),
        "n_clusters": len(ckeys),
    }


def compute_v05_combo_stats(
    per_episode_records: Sequence[Dict[str, Any]],
    score_key: str = "exact_11",
    seen_records: Optional[Sequence[Dict[str, Any]]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute per-combination, macro-combination, micro-query, LOO sensitivity, and separate
    combination-level vs source-group-level cluster bootstrap CIs.
    """
    if not per_episode_records:
        return {"n_episodes": 0, "n_combinations": 0}

    vals: List[float] = []
    combos: List[str] = []
    src_groups: List[str] = []
    by_combo: Dict[str, List[float]] = defaultdict(list)
    by_combo_groups: Dict[str, set] = defaultdict(set)

    for r in per_episode_records:
        cid = normalize_combination_id(r.get("combination_id") or r.get("combination_key") or "")
        ep_id = r.get("episode_id")
        assert_valid_combination_id(cid, ep_id)
        sg = str(r.get("source_group_id") or r.get("group_id") or ep_id or cid)
        v = float(r[score_key])
        vals.append(v)
        combos.append(cid)
        src_groups.append(sg)
        by_combo[cid].append(v)
        by_combo_groups[cid].add(sg)

    combo_summary = {
        ck: {
            "mean": float(np.mean(vs)),
            "n_episodes": len(vs),
            "n_source_groups": len(by_combo_groups[ck]),
        }
        for ck, vs in sorted(by_combo.items())
    }
    combo_keys = sorted(by_combo.keys())
    combo_means = [combo_summary[ck]["mean"] for ck in combo_keys]
    macro_combo_mean = float(np.mean(combo_means))
    micro_query_mean = float(np.mean(vals))

    # Leave-one-combination-out (LOO) sensitivity across all combinations
    loo_by_drop: Dict[str, float] = {}
    if len(combo_keys) >= 2:
        for drop_ck in combo_keys:
            kept = [combo_summary[ck]["mean"] for ck in combo_keys if ck != drop_ck]
            loo_by_drop[drop_ck] = float(np.mean(kept))
        loo_vals = list(loo_by_drop.values())
        loo_stats = {
            "by_dropped_combination": loo_by_drop,
            "min": float(np.min(loo_vals)),
            "max": float(np.max(loo_vals)),
            "std": float(np.std(loo_vals)),
        }
    else:
        loo_stats = {"by_dropped_combination": {}, "min": macro_combo_mean, "max": macro_combo_mean, "std": 0.0}

    ci_combo = _cluster_boot(vals, combos, n_boot=n_boot, seed=seed)
    ci_source_group = _cluster_boot(vals, src_groups, n_boot=n_boot, seed=seed)

    seen_minus_unseen: Optional[Dict[str, float]] = None
    if seen_records:
        seen_stats = compute_v05_combo_stats(seen_records, score_key=score_key, n_boot=n_boot, seed=seed)
        seen_minus_unseen = {
            "seen_macro_combination": seen_stats["macro_combination_mean"],
            "unseen_macro_combination": macro_combo_mean,
            "gap_macro_combination": seen_stats["macro_combination_mean"] - macro_combo_mean,
            "seen_micro_query": seen_stats["micro_query_mean"],
            "unseen_micro_query": micro_query_mean,
            "gap_micro_query": seen_stats["micro_query_mean"] - micro_query_mean,
        }

    return {
        "n_episodes": len(vals),
        "n_combinations": len(combo_keys),
        "n_source_groups": len(set(src_groups)),
        "by_combination": combo_summary,
        "macro_combination_mean": macro_combo_mean,
        "micro_query_mean": micro_query_mean,
        "leave_one_combination_out": loo_stats,
        "generalization_across_combinations_ci": {
            **ci_combo,
            "small_n_combinations_warning": len(combo_keys) < 10,
        },
        "conditional_on_fixed_combinations_source_group_ci": ci_source_group,
        "seen_minus_unseen": seen_minus_unseen,
    }


# ---------------------------------------------------------------------------
# 5. Model Heads, Persistence (`init_hash`, config check) & Official Gate
# ---------------------------------------------------------------------------


class ResidualCombinerHead(nn.Module):
    """CLIP4Cir-style residual combiner mapping (ref_emb, txt_emb) -> normalized target_emb."""

    def __init__(self, dim: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.img_proj = nn.Linear(dim, hidden)
        self.txt_proj = nn.Linear(dim, hidden)
        self.comb = nn.Linear(hidden * 2, hidden)
        self.out = nn.Linear(hidden, dim)
        self.dyn = nn.Sequential(
            nn.Linear(hidden * 2, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, iv: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
        ip = self.drop(F.relu(self.img_proj(iv)))
        tp = self.drop(F.relu(self.txt_proj(tv)))
        cat = torch.cat([ip, tp], dim=-1)
        res = self.out(self.drop(F.relu(self.comb(cat))))
        alpha = self.dyn(cat)
        comb = res + alpha * tv + (1.0 - alpha) * iv
        return F.normalize(comb, dim=-1)


class LightweightScoreCombiner(nn.Module):
    """Lightweight score combiner operating strictly on atomic scores + symmetric stats."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, s_ab: torch.Tensor) -> torch.Tensor:
        sa = s_ab[..., 0:1]
        sb = s_ab[..., 1:2]
        mn = torch.minimum(sa, sb)
        mx = torch.maximum(sa, sb)
        df = torch.abs(sa - sb)
        feats = torch.cat([sa, sb, mn, mx, df], dim=-1)
        return self.net(feats).squeeze(-1)


def compute_state_dict_hash(module: nn.Module) -> str:
    """Compute deterministic SHA-256 hash of a PyTorch module's ordered parameter tensors."""
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        t_cpu = tensor.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t_cpu.shape)).encode("utf-8"))
        h.update(str(t_cpu.dtype).encode("utf-8"))
        h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


def save_v05_head_bundle(
    path: Path,
    state_dict: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    init_hash: str,
    seed: int,
    dev_curve: Sequence[Dict[str, Any]],
    per_episode_records: Sequence[Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist full V05 head bundle without stripping `per_episode_records`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
    payload = {
        "schema_version": "v05_head_bundle_v3",
        "config": dict(config),
        "init_hash": str(init_hash),
        "seed": int(seed),
        "dev_curve": list(dev_curve),
        "per_episode_records": list(per_episode_records),
        "state_dict": cpu_sd,
        "extra": dict(extra or {}),
    }
    torch.save(payload, path)
    return path


def load_v05_head_bundle(
    path: Path,
    expected_config: Optional[Dict[str, Any]] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Load persisted V05 head bundle and strictly reject mismatched resume/eval configs."""
    bundle = torch.load(path, map_location=map_location, weights_only=False)
    cfg = bundle.get("config", {})
    if expected_config is not None:
        mismatches = []
        for k, exp_v in expected_config.items():
            if cfg.get(k) != exp_v:
                mismatches.append(f"{k}: expected={exp_v!r}, found={cfg.get(k)!r}")
        if mismatches:
            raise ValueError(f"V05 config mismatch on resume/load ({path}): " + "; ".join(mismatches))
    return bundle


def _style_axis_for_value(val: str) -> Optional[str]:
    norm_v = make_combination_id("x", val).split("+", 1)[1]
    if norm_v in SLEEVE_VALUES:
        return "sleeve_length"
    if norm_v in PATTERN_VALUES:
        return "pattern"
    return None


def build_verified_truth_by_img(
    v05_split: Dict[str, Any],
    verified_labels: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Build per-image verified ontology truth table from `verified_labels['items']`."""
    ep_by_id: Dict[str, Dict[str, Any]] = {}
    for sk in ("train_combo", "train_single", "dev_seen", "dev_unseen", "test_seen", "test_unseen"):
        for ep in v05_split.get(sk, []):
            if ep.get("episode_id"):
                ep_by_id[str(ep["episode_id"])] = ep

    axes_by_img: Dict[str, Dict[str, set]] = defaultdict(lambda: {ax: set() for ax in ONTOLOGY_AXES})
    annotated_imgs: set = set()

    for it in (verified_labels.get("items") or {}).values():
        ep = ep_by_id.get(str(it.get("episode_id") or ""))
        comb_id = str(it.get("combination_id") or "")
        for cid, centry in (it.get("candidates_by_id") or {}).items():
            cid_s = str(cid)
            annotated_imgs.add(cid_s)
            if centry.get("status") == "disagreement_unresolved":
                continue

            # 1. Explicit verified axis truth dict if supplied on candidate record
            explicit = centry.get("verified_truth") or centry.get("axis_truth") or centry
            for ax in ONTOLOGY_AXES:
                raw_v = explicit.get(ax) if isinstance(explicit, dict) else None
                if raw_v and raw_v != "unknown":
                    if isinstance(raw_v, str):
                        axes_by_img[cid_s][ax].add(raw_v)
                    else:
                        axes_by_img[cid_s][ax].update(str(v) for v in raw_v if v and v != "unknown")

            # 2. Infer satisfied axis values from clause_status + episode prompt specification
            c_status = centry.get("clause_status") or {}
            if ep is not None and "attr_type" in ep and "attr_val" in ep:
                raw_val = str(ep["attr_val"])
                norm_val = make_combination_id("x", raw_val).split("+", 1)[1]
                ax = "color" if ep["attr_type"] == "color" else _style_axis_for_value(norm_val)
                if ax and c_status.get("c0", {}).get("status") == "satisfied":
                    axes_by_img[cid_s][ax].add(norm_val)
            elif comb_id.startswith("single_") and "=" in comb_id:
                raw_t, raw_v = comb_id[len("single_") :].split("=", 1)
                norm_v = make_combination_id("x", raw_v).split("+", 1)[1]
                ax = "color" if raw_t == "color" else _style_axis_for_value(norm_v)
                if ax and c_status.get("c0", {}).get("status") == "satisfied":
                    axes_by_img[cid_s][ax].add(norm_v)
            else:
                col: Optional[str] = None
                sty: Optional[str] = None
                if ep is not None and "color" in ep and "style" in ep:
                    col = str(ep["color"]).strip().lower()
                    sty = make_combination_id(col, str(ep["style"])).split("+", 1)[1]
                elif "+" in comb_id:
                    norm_c = normalize_combination_id(comb_id)
                    col, sty = norm_c.split("+", 1)
                if col and c_status.get("c0", {}).get("status") == "satisfied":
                    axes_by_img[cid_s]["color"].add(col)
                if sty and c_status.get("c1", {}).get("status") == "satisfied":
                    ax_s = _style_axis_for_value(sty)
                    if ax_s:
                        axes_by_img[cid_s][ax_s].add(sty)

    out: Dict[str, Dict[str, Any]] = {}
    for img_id in sorted(annotated_imgs):
        ax_map = axes_by_img[img_id]
        out[img_id] = {
            ax: (sorted(ax_map[ax]) if ax_map[ax] else "unknown")
            for ax in ONTOLOGY_AXES
        }
    return out


def _compute_train_label_coverage(
    v05_split: Dict[str, Any],
    verified_truth_by_img: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Report verified label coverage across `train_combo` and `train_single` image slots."""
    combo_tot = combo_ann = 0
    single_tot = single_ann = 0
    unannotated_imgs: set = set()

    for ep in v05_split.get("train_combo", []):
        for rk in ("ref_id", "pos_id", "neg_10", "neg_01", "neg_00"):
            iid = ep.get(rk)
            if iid:
                iid_s = str(iid)
                combo_tot += 1
                if iid_s in verified_truth_by_img:
                    combo_ann += 1
                else:
                    unannotated_imgs.add(iid_s)

    for ep in v05_split.get("train_single", []):
        for rk in ("ref_id", "pos_id", "neg_id"):
            iid = ep.get(rk)
            if iid:
                iid_s = str(iid)
                single_tot += 1
                if iid_s in verified_truth_by_img:
                    single_ann += 1
                else:
                    unannotated_imgs.add(iid_s)

    return {
        "n_verified_truth_images": len(verified_truth_by_img),
        "train_combo_slots_total": combo_tot,
        "train_combo_slots_annotated": combo_ann,
        "train_combo_slots_unannotated": combo_tot - combo_ann,
        "train_single_slots_total": single_tot,
        "train_single_slots_annotated": single_ann,
        "train_single_slots_unannotated": single_tot - single_ann,
        "unannotated_train_unique_images": len(unannotated_imgs),
        "sample_unannotated_train_images": sorted(unannotated_imgs)[:20],
    }


def run_v05_official_unseen_train(
    v05_split: Dict[str, Any],
    verified_labels: Optional[Dict[str, Any]] = None,
    fiq_captions: Optional[Dict[str, Sequence[str]]] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Gate official V05 unseen training on verified human semantic labels + certified zero leakage (Mục 3.2 L142)."""
    if not verified_labels or verified_labels.get("label_status") == "awaiting_human":
        res = {
            "status": "awaiting_human",
            "execution_status": "awaiting_human",
            "reason": "Mục 3.2 L142: official V05 unseen training blocked until verified semantic labels validate split/loss",
            "zero_leakage_certified": False,
            "n_labeled_items": 0 if not verified_labels else verified_labels.get("n_items_labeled", 0),
        }
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "v05_official_train_gate_v3.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    # Verify label_source is strictly production-allowed
    items = verified_labels.get("items", {})
    non_prod = [
        iid
        for iid, it in items.items()
        for c in it.get("candidates_by_slot", {}).values()
        if c.get("label_source") not in ALLOWED_PRODUCTION_LABEL_SOURCES
    ]
    if non_prod:
        return {
            "status": "awaiting_human",
            "execution_status": "awaiting_human",
            "reason": f"Non-production label_source detected on {len(non_prod)} items; official V05 training blocked",
            "zero_leakage_certified": False,
        }

    # Check split coverage for test_unseen + dev_seen + dev_unseen + sampled train_single
    required_eps = {
        e["episode_id"]
        for sk in ("test_unseen", "dev_seen", "dev_unseen")
        for e in v05_split.get(sk, [])
    }
    labeled_eps = {it.get("episode_id") for it in items.values() if it.get("episode_id")}
    missing_eps = sorted(required_eps - labeled_eps)
    if missing_eps:
        return {
            "status": "awaiting_human",
            "execution_status": "awaiting_human",
            "reason": (
                f"Mục 3.2 L142: official V05 unseen training blocked — {len(missing_eps)}/{len(required_eps)} "
                f"required dev/unseen episodes still lack verified human labels"
            ),
            "missing_episodes_count": len(missing_eps),
            "zero_leakage_certified": False,
        }

    # Build verified per-image axis truth table from verified_labels & report train coverage explicitly
    verified_truth_by_img = build_verified_truth_by_img(v05_split, verified_labels)
    train_coverage = _compute_train_label_coverage(v05_split, verified_truth_by_img)
    audit = audit_v05_split_leakage(
        v05_split,
        fiq_captions=fiq_captions,
        verified_truth_by_img=verified_truth_by_img,
    )
    if not audit["zero_leakage_certified"]:
        return {
            "status": "blocked_split_leakage",
            "execution_status": "awaiting_human",
            "reason": (
                f"Split leakage or unannotated unknown slots remain in V05 split "
                f"(unannotated train_combo={train_coverage['train_combo_slots_unannotated']}/{train_coverage['train_combo_slots_total']}, "
                f"train_single={train_coverage['train_single_slots_unannotated']}/{train_coverage['train_single_slots_total']}); "
                f"see leakage_audit & train_label_coverage"
            ),
            "train_label_coverage": train_coverage,
            "leakage_audit": audit,
            "zero_leakage_certified": False,
        }

    return {
        "status": "ready_for_official_train",
        "execution_status": "ready",
        "zero_leakage_certified": True,
        "train_label_coverage": train_coverage,
        "leakage_audit": audit,
    }

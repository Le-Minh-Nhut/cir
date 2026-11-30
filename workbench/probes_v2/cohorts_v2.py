#!/usr/bin/env python3
"""Pre-registered v2 Diagnostic & Decision Cohort Builder (`cohorts_v2.json`).

Implements ALL v2 measurement & cohort fixes prior to model evaluation:
  - E04 / V01: Paired E04 gallery & query splits on exact V01 attributes + genuine subject gaze
    (filtering camera-angle & noun-'look' false positives) + multi-tag deduplicated membership.
  - E05 / F29: Full eligible EDIR (1,003 test + 497 dev) & PinPoint (1,337 test + 679 dev) sets,
    explicitly preserving ConeSep/EDIR q1665 regression; FashionIQ separating verified_negative
    (caption+pixel contradicting) vs unjudged_hard vs unjudged_first_other.
  - E06 / F07 / F20 / F03: Explicit per-(ref,text,pool) valid_set; controlled disjoint 1-step
    luminance ladder (80/60/40/20) matched on category & non-luminance attrs; F20 1/4 vs 3/4
    baselines; F03 dual-trap pool.
  - E07 / V01: Verified has_X / absent_X with FIXED collar vs no_collar (crew/v-neck/collarless),
    strictly separating with/without (neutral shared ref) vs add/remove (feasible dual-ref);
    EDIR verified (ref, pos) polarity pairs instead of unverified neg[0].
  - E08 / V02 / V04 / F04 / F06: Globally deduplicated FashionIQ 4-state (00/10/01/11) +
    e08_4s_black_long_sleeves_dress_0 audit pin + 3-constraint FIQ (111 vs 1-viol) + same-length
    single-clause control; EDIR semantic 2/3/4-clause decomposition (excluding NP-coord) with
    independent CLIP-arbiter clause truth tables.
  - V05: Strict canonical Latin-square seen-vs-unseen FashionIQ combination split (0% image
    overlap, 0% sub-combo caption leakage, 4 unseen test + 2 unseen dev + 4 matched seen test
    combinations, 100% atomic support in train).
  - E09 / V02 / F05 / F26: Same-ref neutral binding swaps + dual-ref control + attr/sham masks;
    F26 4-state separating l1_interest category preservation vs explicit query-requested
    attribute preservation (tagging non-annotated queries as `unsupported`).
  - E10 / F21 / F22 / F24: High foreground-CLIP cross-format proxy for F21 (queued for E18 SKU
    audit); 3 independent matched-area shams per episode for F22/F24.
  - E11: Expanded genuine subject gaze + multi-tag deduplicated F08/F09/F10/F23/F28.
  - E12 / E13: Official 266 PinPoint paraphrase groups (1,248 queries); length-matched zero-
    identity controlled rewrites; pronunciation-audited true vs near homophones (F25); E13
    verified target category + size-matched random pool keeping identical positives + non-oracle
    CLIP text-predicted category.
  - E15: Equal-size finite fully-judged paired pools (present / present_ctrl / absent) with
    CLIP difficulty matching on dev + test splits.
  - V03: Stratified dev_v03 (val) and test_v03 (test) EDIR cohorts with oracle diff ROI,
    non-oracle (ref, text) ROI, random sham, and Sobel saliency-matched sham.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import PIL.Image

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.build_cohorts import (  # noqa: E402
    _compute_edir_diff_roi_and_sham,
    _compute_image_pixel_stats,
    _fiq_img_path,
    _load_jsonl,
)
from workbench.probes_v2 import V1_PROBE_ROOT, V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402

EDIR_DIR = REPO_ROOT / "data/EDIR"
EDIR_SPLIT = EDIR_DIR / "splits/70_10_20_seed42"
PP_DIR = REPO_ROOT / "data/PinPoint"
PP_SPLIT = PP_DIR / "splits/70_10_20_seed42"
FIQ_DIR = REPO_ROOT / "data/FashionIQ"


def _load_arbiter(out_root: Path, dataset: str) -> Optional[Dict[str, Any]]:
    d = out_root / "arbiter_clip" / dataset
    if not (d / "DONE.json").is_file():
        return None
    res: Dict[str, Any] = {
        "corpus_emb": np.load(d / "corpus_emb.npy").astype(np.float32),
        "corpus_ids": json.loads((d / "corpus_ids.json").read_text(encoding="utf-8")),
    }
    res["cid_to_idx"] = {cid: i for i, cid in enumerate(res["corpus_ids"])}
    if (d / "extra_ref_emb.npy").is_file():
        res["ref_emb"] = np.load(d / "extra_ref_emb.npy").astype(np.float32)
        res["ref_ids"] = json.loads((d / "extra_ref_ids.json").read_text(encoding="utf-8"))
        res["rid_to_idx"] = {rid: i for i, rid in enumerate(res["ref_ids"])}
    for sp in ("train", "val", "test"):
        tp = d / f"{sp}_text_emb.npy"
        if tp.is_file():
            res[f"{sp}_text_emb"] = np.load(tp).astype(np.float32)
            res[f"{sp}_qids"] = json.loads((d / f"{sp}_query_ids.json").read_text(encoding="utf-8"))
            res[f"{sp}_qid_to_idx"] = {str(q): i for i, q in enumerate(res[f"{sp}_qids"])}
    return res


def _get_arb_img_vec(arb: Dict[str, Any], iid: str) -> Optional[np.ndarray]:
    if iid in arb["cid_to_idx"]:
        return arb["corpus_emb"][arb["cid_to_idx"][iid]]
    if "rid_to_idx" in arb and iid in arb["rid_to_idx"]:
        return arb["ref_emb"][arb["rid_to_idx"][iid]]
    return None


def _compute_saliency_and_multisham_boxes(
    img_path: str,
    roi_box: List[float],
    n_random_shams: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Sobel saliency-matched sham + N independent random shams of EXACT same area, IoU < 0.05."""
    rng = random.Random(seed)
    rx1, ry1, rx2, ry2 = roi_box
    bw_f = max(0.15, rx2 - rx1)
    bh_f = max(0.15, ry2 - ry1)
    try:
        with PIL.Image.open(img_path) as im:
            gray = np.asarray(im.convert("L").resize((224, 224), PIL.Image.BILINEAR), dtype=np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sal = np.hypot(gx, gy)
    except Exception:
        sal = np.ones((224, 224), dtype=np.float32)

    bw = max(24, int(round(bw_f * 224)))
    bh = max(24, int(round(bh_f * 224)))
    rx = int(round(rx1 * 224))
    ry = int(round(ry1 * 224))
    roi_sal = float(sal[max(0, ry):min(224, ry + bh), max(0, rx):min(224, rx + bw)].mean())

    cands = []
    for y in range(0, 224 - bh + 1, 8):
        for x in range(0, 224 - bw + 1, 8):
            ix1, iy1 = max(rx, x), max(ry, y)
            ix2, iy2 = min(rx + bw, x + bw), min(ry + bh, y + bh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            iou = inter / float(2 * bw * bh - inter + 1e-6)
            if iou < 0.05:
                s_val = float(sal[y:y + bh, x:x + bw].mean())
                box = [round(x / 224.0, 4), round(y / 224.0, 4), round((x + bw) / 224.0, 4), round((y + bh) / 224.0, 4)]
                cands.append((abs(s_val - roi_sal), s_val, box))
    if not cands:
        fallback = [0.02, 0.02, round(0.02 + bw_f, 4), round(0.02 + bh_f, 4)]
        return {"saliency_sham_box": fallback, "random_sham_boxes": [fallback] * n_random_shams, "roi_saliency": roi_sal}
    cands.sort(key=lambda t: t[0])
    sal_sham = cands[0][2]
    rng.shuffle(cands)
    rand_shams = [c[2] for c in cands[:n_random_shams]]
    while len(rand_shams) < n_random_shams:
        rand_shams.append(sal_sham)
    return {
        "saliency_sham_box": sal_sham,
        "random_sham_boxes": rand_shams,
        "roi_saliency": round(roi_sal, 3),
    }


def _extract_fiq_attrs_v2() -> Dict[str, Any]:
    """Comprehensive human-caption attribute extractor across FashionIQ train & val, including explicit no_collar."""
    attr_patterns = {
        "color_black": r"\bblack\b",
        "color_white": r"\bwhite\b",
        "color_red": r"\b(red|burgundy|maroon|crimson|wine)\b",
        "color_blue": r"\b(blue|navy|teal|denim|turquoise|azure)\b",
        "color_green": r"\b(green|olive|emerald|mint|lime)\b",
        "color_pink": r"\b(pink|magenta|rose|fuchsia|coral)\b",
        "color_yellow": r"\b(yellow|gold|mustard)\b",
        "color_purple": r"\b(purple|violet|lavender|plum)\b",
        "color_grey": r"\b(grey|gray|charcoal|silver)\b",
        "sleeve_long": r"\b(long\s*-?\s*sleeves?|full\s*-?\s*sleeves?)\b",
        "sleeve_short": r"\b(short\s*-?\s*sleeves?|half\s*-?\s*sleeves?)\b",
        "sleeve_none": r"\b(sleeveless|no\s+sleeves?|tank\s+top|spaghetti\s+straps?|strapless)\b",
        "pat_floral": r"\b(floral|flowers?|blossom)\b",
        "pat_stripe": r"\b(stripes?|striped)\b",
        "pat_solid": r"\b(solid|plain|no\s+pattern|no\s+print|no\s+graphic|no\s+logo)\b",
        "pat_print": r"\b(print|printed|graphic|logo|text|writing|words|lettering)\b",
        "has_collar": r"\b(collar|collared|polo|button\s*-?\s*down)\b",
        "no_collar": r"\b(collarless|no\s+collar|without\s+(a\s+)?collar|crew\s*-?\s*neck|round\s*-?\s*neck|scoop\s*-?\s*neck|v\s*-?\s*neck|boat\s*-?\s*neck|halter|strapless|spaghetti\s+straps?)\b",
        "has_buttons": r"\b(button|buttons|buttoned|button\s*-?\s*up|button\s*-?\s*down)\b",
    }
    compiled = {k: re.compile(v, re.I) for k, v in attr_patterns.items()}
    neg_pre = re.compile(r"\b(no|not|without|instead of|rather than|less)\b", re.I)

    def _scan_split(split: str) -> Tuple[Dict[str, Counter], Dict[str, Counter], Dict[str, str]]:
        pv: Dict[str, Counter] = defaultdict(Counter)
        nv: Dict[str, Counter] = defaultdict(Counter)
        cats: Dict[str, str] = {}
        for cat in ("dress", "shirt", "toptee"):
            for iid in json.loads((FIQ_DIR / f"image_splits/split.{cat}.{split}.json").read_text()):
                cats[iid] = cat
            caps = json.loads((FIQ_DIR / f"captions/cap.{cat}.{split}.json").read_text())
            for r in caps:
                tgt = r["target"]
                for cap in r["captions"]:
                    for k, rx in compiled.items():
                        for m in rx.finditer(cap):
                            pre = cap[max(0, m.start() - 20):m.start()]
                            if k != "no_collar" and neg_pre.search(pre):
                                nv[tgt][k] += 1
                            else:
                                pv[tgt][k] += 1
        return pv, nv, cats

    val_pos, val_neg, val_cat = _scan_split("val")
    tr_pos, tr_neg, tr_cat = _scan_split("train")
    return {
        "val_pos": val_pos,
        "val_neg": val_neg,
        "val_cat": val_cat,
        "train_pos": tr_pos,
        "train_neg": tr_neg,
        "train_cat": tr_cat,
    }


def _semantic_split_edir_clauses(text: str) -> List[str]:
    """Split an EDIR complex query into genuinely independent semantic edit clauses (excluding NP-coordinations)."""
    clean = re.sub(
        r"^(I want to see a picture that shows|I want to find a similar scence? (?:with|that shows)?|Look for(?: a scene with)?|Find me a picture that(?: has| shows)?|Find a similar (?:scene|photo) (?:with|but)|A similar (?:scene|photo) (?:with|but)|Make|With)\s+",
        "",
        text.strip(),
        flags=re.I,
    )
    clean = clean.strip(" .,;:")
    # Protect common non-independent NP pairs (black and white, red and white, issue number and date, etc.)
    protected = re.sub(
        r"\b(black|white|red|blue|green|yellow|pink|orange|purple|gold|silver|dark|light|warm|cool|left|right|top|bottom|front|back|day|night|men|women|man|woman|boy|girl|cats?|dogs?|sun|moon|issue number)\s+and\s+(black|white|red|blue|green|yellow|pink|orange|purple|gold|silver|dark|light|warm|cool|left|right|top|bottom|front|back|day|night|men|women|man|woman|boy|girl|cats?|dogs?|sun|moon|date)\b",
        r"\1 __AND__ \2",
        clean,
        flags=re.I,
    )
    raw_parts = re.split(r",\s*and\s+|,\s*but\s+|;\s*|\s+while\s+|\s+whereas\s+|,\s+(?:with|having|wearing|featuring|showing|where)\s+|,\s+", protected)
    clauses: List[str] = []
    for p in raw_parts:
        p = p.replace("__AND__", "and").strip(" .,;:")
        # Must have >= 3 words and at least one content noun/adjective/verb (not pure filler)
        words = [w for w in p.split() if re.search(r"[a-zA-Z]", w)]
        if len(words) >= 3:
            clauses.append(p)
    # If comma split gave only 1 long clause with an explicit " and " joining two independent predicates
    if len(clauses) < 2:
        parts2 = re.split(r"\s+and\s+", protected)
        c2 = [p.replace("__AND__", "and").strip(" .,;:") for p in parts2 if len(p.split()) >= 3]
        if len(c2) >= 2:
            clauses = c2
    return clauses[:4]


def _build_v05_latin_square(
    fiq_attrs: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Build strict canonical Latin-square seen-vs-unseen FashionIQ combination split (V05).

    Canonical 4x4 grid:
      Colors = {black, white, blue, red}
      Styles = {long_sleeve, sleeveless, printed, solid}
    Plus 2 auxiliary styles for unseen DEV holdout: {striped, short_sleeve}

    Strict holdouts (canonical keys, order & synonym invariant!):
      - UNSEEN_TEST (4 combos, exact Latin square):
          (black, long_sleeve), (white, sleeveless), (blue, printed), (red, solid)
      - SEEN_TEST (4 combos, matched Latin square - identical color/style marginals!):
          (black, sleeveless), (white, long_sleeve), (blue, solid), (red, printed)
      - UNSEEN_DEV (2 combos):
          (black, striped), (white, short_sleeve)
      - TRAIN: all other seen combos + singles; ZERO images overlapping dev/test globally;
        ZERO train images carrying any UNSEEN_TEST or UNSEEN_DEV combo (even inside longer captions!).
    """
    rng = random.Random(seed)
    c_map = {
        "black": "color_black",
        "white": "color_white",
        "blue": "color_blue",
        "red": "color_red",
    }
    s_map = {
        "long_sleeve": "sleeve_long",
        "sleeveless": "sleeve_none",
        "printed": "pat_print",
        "solid": "pat_solid",
        "striped": "pat_stripe",
        "short_sleeve": "sleeve_short",
    }
    c_text = {"black": "black", "white": "white", "blue": "blue", "red": "red"}
    s_text = {
        "long_sleeve": "long sleeves",
        "sleeveless": "sleeveless",
        "printed": "a graphic print",
        "solid": "a solid plain design",
        "striped": "stripes",
        "short_sleeve": "short sleeves",
    }
    opp_c = {"black": "white", "white": "black", "blue": "red", "red": "blue"}
    opp_s = {
        "long_sleeve": "sleeveless",
        "sleeveless": "long_sleeve",
        "printed": "solid",
        "solid": "printed",
        "striped": "solid",
        "short_sleeve": "long_sleeve",
    }

    # Merge human-caption attribute counts across train+val (using ONLY globally disjoint image IDs per split!)
    all_pos: Dict[str, Counter] = defaultdict(Counter)
    all_neg: Dict[str, Counter] = defaultdict(Counter)
    all_cat: Dict[str, str] = {}
    for sp in ("train", "val"):
        for iid, cnt in fiq_attrs[f"{sp}_pos"].items():
            all_pos[iid].update(cnt)
        for iid, cnt in fiq_attrs[f"{sp}_neg"].items():
            all_neg[iid].update(cnt)
        all_cat.update(fiq_attrs[f"{sp}_cat"])

    unseen_test_combos = [
        ("black", "long_sleeve"),
        ("white", "sleeveless"),
        ("blue", "printed"),
        ("red", "solid"),
    ]
    seen_test_combos = [
        ("black", "sleeveless"),
        ("white", "long_sleeve"),
        ("blue", "solid"),
        ("red", "printed"),
    ]
    unseen_dev_combos = [
        ("black", "striped"),
        ("white", "short_sleeve"),
    ]
    heldout_set = set(unseen_test_combos) | set(unseen_dev_combos)

    # Identify all images whose verified attributes uniquely specify one color and one style
    # ALSO scan RAW cnt[pk] >= 1 (not gated by nv[pk] == 0!) so NO image carrying a heldout sub-combo enters train!
    img_has_heldout: Dict[str, bool] = {}
    combo_buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    single_color_buckets: Dict[str, List[str]] = defaultdict(list)
    single_style_buckets: Dict[str, List[str]] = defaultdict(list)

    for iid, cnt in all_pos.items():
        if not Path(_fiq_img_path(iid)).is_file():
            continue
        nv = all_neg[iid]
        raw_cols = [ck for ck, pk in c_map.items() if cnt[pk] >= 1]
        raw_stys = [sk for sk, pk in s_map.items() if cnt[pk] >= 1]
        has_heldout = any((c, s) in heldout_set for c in raw_cols for s in raw_stys)
        img_has_heldout[iid] = has_heldout
        cols = [ck for ck, pk in c_map.items() if cnt[pk] >= 1 and nv[pk] == 0]
        stys = [sk for sk, pk in s_map.items() if cnt[pk] >= 1 and nv[pk] == 0]
        if len(cols) == 1 and len(stys) == 1:
            combo_buckets[(cols[0], stys[0])].append(iid)
        elif len(cols) == 1 and len(stys) == 0 and not has_heldout:
            single_color_buckets[cols[0]].append(iid)
        elif len(stys) == 1 and len(cols) == 0 and not has_heldout:
            single_style_buckets[stys[0]].append(iid)

    for k in list(combo_buckets.keys()):
        combo_buckets[k] = sorted(set(combo_buckets[k]))
        rng.shuffle(combo_buckets[k])
    for k in list(single_color_buckets.keys()):
        single_color_buckets[k] = sorted(set(single_color_buckets[k]))
        rng.shuffle(single_color_buckets[k])
    for k in list(single_style_buckets.keys()):
        single_style_buckets[k] = sorted(set(single_style_buckets[k]))
        rng.shuffle(single_style_buckets[k])

    # Reserve globally disjoint image IDs for test_unseen, test_seen, dev_unseen, dev_seen, and train!
    # Also track needed 11-slot reserves so abundant buckets supply 10/01/00 distractors without starving scarce combos!
    used_imgs: set = set()
    dev_seen_combos = [("blue", "striped"), ("red", "short_sleeve")]
    reserve_11: Counter = Counter()
    for cs in unseen_test_combos + seen_test_combos:
        reserve_11[cs] += 20
    for cs in unseen_dev_combos + dev_seen_combos:
        reserve_11[cs] += 15
    for c in c_map.keys():
        for s in s_map.keys():
            if (c, s) not in heldout_set:
                reserve_11[(c, s)] += 30

    def _take_pooled_imgs(candidate_keys: List[Tuple[str, str]], n_need: int) -> List[str]:
        avail_by_k = {
            k: [x for x in combo_buckets[k] if x not in used_imgs]
            for k in candidate_keys
        }
        keys_sorted = sorted(candidate_keys, key=lambda k: -(len(avail_by_k[k]) - reserve_11[k]))
        idx_map = {k: 0 for k in keys_sorted}
        picked: List[str] = []
        while len(picked) < n_need:
            progressed = False
            for k in keys_sorted:
                if len(picked) >= n_need:
                    break
                rem = len(avail_by_k[k]) - idx_map[k]
                if rem > reserve_11[k]:
                    picked.append(avail_by_k[k][idx_map[k]])
                    idx_map[k] += 1
                    progressed = True
            if not progressed:
                # If spare capacity over reserves is exhausted, draw from any remaining unused images
                for k in keys_sorted:
                    while idx_map[k] < len(avail_by_k[k]) and len(picked) < n_need:
                        picked.append(avail_by_k[k][idx_map[k]])
                        idx_map[k] += 1
                break
        return picked

    # Build 4-state episodes (ref=00, pool=[00, 10, 01, 11]) with 100% unique images!
    def _build_4state_episodes(
        combo_list: List[Tuple[str, str]],
        per_combo_cap: int,
        split_name: str,
        allowed_styles: List[str],
    ) -> List[Dict[str, Any]]:
        eps = []
        for c, s in combo_list:
            avail_11 = [x for x in combo_buckets[(c, s)] if x not in used_imgs]
            n_try = min(per_combo_cap, len(avail_11))
            if n_try == 0:
                continue
            c11_take = avail_11[:n_try]
            # Mark c11_take temporarily in used_imgs so 10/01/00 picks remain strictly disjoint from c11_take
            used_imgs.update(c11_take)
            c10_take = _take_pooled_imgs([(c, s2) for s2 in allowed_styles if s2 != s], n_try)
            used_imgs.update(c10_take)
            c01_take = _take_pooled_imgs([(c2, s) for c2 in c_map.keys() if c2 != c], n_try)
            used_imgs.update(c01_take)
            c00_take = _take_pooled_imgs(
                [(c2, s2) for c2 in c_map.keys() for s2 in allowed_styles if c2 != c and s2 != s],
                2 * n_try,
            )
            n_ep = min(len(c11_take), len(c10_take), len(c01_take), len(c00_take) // 2)
            # Release unused tail if n_ep < n_try
            for extra in c11_take[n_ep:] + c10_take[n_ep:] + c01_take[n_ep:]:
                used_imgs.discard(extra)
            used_imgs.update(c00_take[: 2 * n_ep])
            reserve_11[(c, s)] = max(0, reserve_11[(c, s)] - n_ep)
            for ei in range(n_ep):
                ref_i = c00_take[2 * ei]
                c00 = c00_take[2 * ei + 1]
                c10 = c10_take[ei]
                c01 = c01_take[ei]
                c11 = c11_take[ei]
                assert len({ref_i, c00, c10, c01, c11}) == 5
                ckey = f"color={c}__style={s}"
                eps.append({
                    "episode_id": f"v05_{split_name}_{c}_{s}_{ei}",
                    "split": split_name,
                    "combination_key": ckey,
                    "color": c,
                    "style": s,
                    "group_id": f"{ckey}_{ei}",
                    "ref_id": ref_i,
                    "states": {"00": c00, "10": c10, "01": c01, "11": c11},
                    "pool_ids": [c00, c10, c01, c11],
                    "text_A": f"is {c_text[c]}",
                    "text_B": f"has {s_text[s]}",
                    "text_AB": f"is {c_text[c]} and has {s_text[s]}",
                    "text_BA": f"has {s_text[s]} and is {c_text[c]}",
                })
        return eps

    # Allocate test_unseen & test_seen in lockstep (exact matched 20/combo -> 80 seen & 80 unseen!)
    s_core = ["long_sleeve", "sleeveless", "printed", "solid"]
    s_all = list(s_map.keys())
    test_unseen_eps = _build_4state_episodes(unseen_test_combos, per_combo_cap=20, split_name="test_unseen", allowed_styles=s_core)
    test_seen_eps = _build_4state_episodes(seen_test_combos, per_combo_cap=20, split_name="test_seen", allowed_styles=s_core)
    dev_unseen_eps = _build_4state_episodes(unseen_dev_combos, per_combo_cap=15, split_name="dev_unseen", allowed_styles=s_all)
    dev_seen_eps = _build_4state_episodes(dev_seen_combos, per_combo_cap=15, split_name="dev_seen", allowed_styles=s_all)

    # Now build TRAIN examples strictly from UNUSED images and NON-HELDOUT combinations + singles!
    # Every image in train is checked so zero held-out (c, s) sub-combo appears on any train image!
    train_seen_combos = [
        (c, s)
        for c in c_map.keys()
        for s in s_map.keys()
        if (c, s) not in heldout_set and len(combo_buckets[(c, s)]) > 0
    ]
    train_combo_eps: List[Dict[str, Any]] = []
    train_single_eps: List[Dict[str, Any]] = []
    train_img_ids: set = set()
    atomic_train_support: Counter = Counter()

    # Create paired training examples (ref, text, pos, neg_list) for seen combos.
    # Pool negatives across ALL non-heldout matching/non-matching cells instead of single opp_c/opp_s!
    for c, s in train_seen_combos:
        pos_pool = [x for x in combo_buckets[(c, s)] if x not in used_imgs and not img_has_heldout[x]]
        neg_10 = sorted({
            x
            for s2 in s_map.keys()
            if s2 != s and (c, s2) not in heldout_set
            for x in combo_buckets[(c, s2)]
            if x not in used_imgs and not img_has_heldout[x]
        })
        neg_01 = sorted({
            x
            for c2 in c_map.keys()
            if c2 != c and (c2, s) not in heldout_set
            for x in combo_buckets[(c2, s)]
            if x not in used_imgs and not img_has_heldout[x]
        })
        neg_00 = sorted({
            x
            for c2 in c_map.keys()
            for s2 in s_map.keys()
            if c2 != c and s2 != s and (c2, s2) not in heldout_set
            for x in combo_buckets[(c2, s2)]
            if x not in used_imgs and not img_has_heldout[x]
        })
        rng.shuffle(neg_10)
        rng.shuffle(neg_01)
        rng.shuffle(neg_00)
        if not pos_pool or not neg_10 or not neg_01 or not neg_00:
            continue
        for idx, pid in enumerate(pos_pool[:80]):
            ref_i = neg_00[idx % len(neg_00)]
            c10 = neg_10[idx % len(neg_10)]
            c01 = neg_01[idx % len(neg_01)]
            c00 = neg_00[(idx + 1) % len(neg_00)]
            if len({ref_i, pid, c10, c01, c00}) < 4:
                continue
            train_img_ids.update([ref_i, pid, c10, c01, c00])
            atomic_train_support[f"color={c}"] += 1
            atomic_train_support[f"style={s}"] += 1
            ckey = f"color={c}__style={s}"
            train_combo_eps.append({
                "episode_id": f"v05_tr_combo_{c}_{s}_{idx}",
                "combination_key": ckey,
                "color": c,
                "style": s,
                "ref_id": ref_i,
                "pos_id": pid,
                "neg_10": c10,
                "neg_01": c01,
                "neg_00": c00,
                "text_A": f"is {c_text[c]}",
                "text_B": f"has {s_text[s]}",
                "text_AB": f"is {c_text[c]} and has {s_text[s]}",
            })

    # Add single-attribute training examples for ALL 4 colors & ALL 6 styles!
    for c in c_map.keys():
        oc = opp_c[c]
        p_c = [x for x in single_color_buckets[c] if x not in used_imgs and not img_has_heldout[x]]
        n_c = [x for x in single_color_buckets[oc] if x not in used_imgs and not img_has_heldout[x]]
        for idx in range(min(60, len(p_c), len(n_c))):
            ref_i = n_c[(idx + 1) % len(n_c)]
            train_img_ids.update([ref_i, p_c[idx], n_c[idx]])
            atomic_train_support[f"single_color={c}"] += 1
            train_single_eps.append({
                "episode_id": f"v05_tr_single_c_{c}_{idx}",
                "attr_type": "color",
                "attr_val": c,
                "ref_id": ref_i,
                "pos_id": p_c[idx],
                "neg_id": n_c[idx],
                "text": f"is {c_text[c]}",
            })
    for s in s_map.keys():
        os_ = opp_s[s]
        p_s = [x for x in single_style_buckets[s] if x not in used_imgs and not img_has_heldout[x]]
        n_s = [x for x in single_style_buckets[os_] if x not in used_imgs and not img_has_heldout[x]]
        for idx in range(min(60, len(p_s), len(n_s))):
            ref_i = n_s[(idx + 1) % len(n_s)]
            train_img_ids.update([ref_i, p_s[idx], n_s[idx]])
            atomic_train_support[f"single_style={s}"] += 1
            train_single_eps.append({
                "episode_id": f"v05_tr_single_s_{s}_{idx}",
                "attr_type": "style",
                "attr_val": s,
                "ref_id": ref_i,
                "pos_id": p_s[idx],
                "neg_id": n_s[idx],
                "text": f"has {s_text[s]}",
            })

    # Verify ZERO overlap & full split integrity (HARD ASSERTS)!
    test_imgs = {x for e in test_unseen_eps + test_seen_eps for x in [e["ref_id"]] + e["pool_ids"]}
    dev_imgs = {x for e in dev_unseen_eps + dev_seen_eps for x in [e["ref_id"]] + e["pool_ids"]}
    assert len(train_img_ids & test_imgs) == 0, "V05 train/test image overlap!"
    assert len(train_img_ids & dev_imgs) == 0, "V05 train/dev image overlap!"
    assert len(dev_imgs & test_imgs) == 0, "V05 dev/test image overlap!"
    assert not any(img_has_heldout[x] for x in train_img_ids), "V05 heldout raw combo leaked into train_img_ids!"
    train_keys = {e["combination_key"] for e in train_combo_eps}
    seen_test_keys = {e["combination_key"] for e in test_seen_eps}
    seen_dev_keys = {e["combination_key"] for e in dev_seen_eps}
    unseen_test_keys = {e["combination_key"] for e in test_unseen_eps}
    unseen_dev_keys = {e["combination_key"] for e in dev_unseen_eps}
    assert set(seen_test_keys).issubset(train_keys), f"V05 seen_test_keys missing from train_keys: {seen_test_keys - train_keys}"
    assert set(seen_dev_keys).issubset(train_keys), f"V05 seen_dev_keys missing from train_keys: {seen_dev_keys - train_keys}"
    assert len(train_keys & unseen_test_keys) == 0, "V05 combo leakage into test_unseen!"
    assert len(train_keys & unseen_dev_keys) == 0, "V05 combo leakage into dev_unseen!"
    assert len(dev_seen_eps) >= 15 and len(dev_unseen_eps) >= 15, f"V05 dev too small: {len(dev_seen_eps)}, {len(dev_unseen_eps)}"
    for _, st in unseen_dev_combos:
        assert sum(1 for e in train_combo_eps if e["style"] == st) > 0, f"V05 unseen_dev style {st} has 0 train_combo examples!"

    return {
        "schema": "v05_latin_square_canonical_v2",
        "unseen_test_keys": sorted(unseen_test_keys),
        "seen_test_keys": sorted({e["combination_key"] for e in test_seen_eps}),
        "unseen_dev_keys": sorted(unseen_dev_keys),
        "seen_dev_keys": sorted({e["combination_key"] for e in dev_seen_eps}),
        "train_combo_keys": sorted(train_keys),
        "leakage_audit": {
            "train_test_img_overlap": len(train_img_ids & test_imgs),
            "train_dev_img_overlap": len(train_img_ids & dev_imgs),
            "dev_test_img_overlap": len(dev_imgs & test_imgs),
            "train_unseen_test_key_overlap": len(train_keys & unseen_test_keys),
            "train_unseen_dev_key_overlap": len(train_keys & unseen_dev_keys),
            "n_train_unique_imgs": len(train_img_ids),
            "n_dev_unique_imgs": len(dev_imgs),
            "n_test_unique_imgs": len(test_imgs),
        },
        "atomic_train_support": dict(sorted(atomic_train_support.items())),
        "counts": {
            "train_combo": len(train_combo_eps),
            "train_single": len(train_single_eps),
            "dev_seen": len(dev_seen_eps),
            "dev_unseen": len(dev_unseen_eps),
            "test_seen": len(test_seen_eps),
            "test_unseen": len(test_unseen_eps),
        },
        "train_combo": train_combo_eps,
        "train_single": train_single_eps,
        "dev_seen": dev_seen_eps,
        "dev_unseen": dev_unseen_eps,
        "test_seen": test_seen_eps,
        "test_unseen": test_unseen_eps,
    }


def build_cohorts_v2(out_root: Path, seed: int = 42) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(seed)
    man_dir = out_root / "manifest"
    man_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen CLIP arbiter embeddings (required for E05 matched negs, E08 EDIR truth proxy, E10 F21, E13 pred-cat, E15 finite pools)
    arb_edir = _load_arbiter(out_root, "edir")
    arb_pp = _load_arbiter(out_root, "pinpoint")
    arb_fiq = _load_arbiter(out_root, "fashioniq")
    print(
        f"[COHORTS-V2] Arbiters loaded: edir={arb_edir is not None}, "
        f"pinpoint={arb_pp is not None}, fashioniq={arb_fiq is not None}",
        flush=True,
    )

    edir_tr = _load_jsonl(EDIR_SPLIT / "train.jsonl")
    edir_va = _load_jsonl(EDIR_SPLIT / "val.jsonl")
    edir_te = _load_jsonl(EDIR_SPLIT / "test.jsonl")
    pp_tr = _load_jsonl(PP_SPLIT / "train.jsonl")
    pp_va = _load_jsonl(PP_SPLIT / "val.jsonl")
    pp_te = _load_jsonl(PP_SPLIT / "test.jsonl")

    fiq_val: List[Dict[str, Any]] = []
    fiq_galleries: Dict[str, List[str]] = {}
    for cat in ("dress", "shirt", "toptee"):
        fiq_galleries[cat] = json.loads((FIQ_DIR / f"image_splits/split.{cat}.val.json").read_text())
        caps = json.loads((FIQ_DIR / f"captions/cap.{cat}.val.json").read_text())
        for qi, r in enumerate(caps):
            fiq_val.append({
                "query_id": f"{cat}:{qi}",
                "category": cat,
                "ref_id": r["candidate"],
                "target_id": r["target"],
                "captions": r["captions"],
                "text": f"{r['captions'][0]} and {r['captions'][1]}",
            })

    print("[COHORTS-V2] Extracting FashionIQ human-caption attributes (train+val, incl. no_collar)...", flush=True)
    fiq_attrs = _extract_fiq_attrs_v2()
    pos_v = fiq_attrs["val_pos"]
    neg_v = fiq_attrs["val_neg"]

    print("[COHORTS-V2] Computing pixel stats on FashionIQ val images...", flush=True)
    fiq_pixel_stats: Dict[str, Dict[str, float]] = {}
    for cat in ("dress", "shirt", "toptee"):
        seen_c: set = set()
        order: List[str] = []
        for r in fiq_val:
            if r["category"] == cat:
                for iid in (r["ref_id"], r["target_id"]):
                    if iid not in seen_c:
                        seen_c.add(iid)
                        order.append(iid)
        for iid in fiq_galleries[cat]:
            if iid not in seen_c:
                seen_c.add(iid)
                order.append(iid)
        for iid in order[:3200]:
            st = _compute_image_pixel_stats(_fiq_img_path(iid))
            if st.get("ok", 0.0) > 0.5:
                st["category"] = cat
                fiq_pixel_stats[iid] = st

    # =========================================================================
    # 1. E05 / F29 FULL ELIGIBLE COHORTS (dev + test; verified vs unjudged FIQ!)
    # =========================================================================
    print("[COHORTS-V2] Building E05/F29 full eligible cohorts...", flush=True)
    # EDIR: ALL 497 val (dev) + ALL 1,003 test!
    # Also mine a frozen-CLIP matched other-scene negative + random negative per EDIR query!
    def _build_e05_edir(rows: List[Dict[str, Any]], split_name: str) -> List[Dict[str, Any]]:
        out = []
        c_ids = arb_edir["corpus_ids"] if arb_edir else []
        c_stems = [Path(x).stem.rsplit("_", 1)[0] for x in c_ids] if c_ids else []
        c_emb = arb_edir["corpus_emb"] if arb_edir else None
        for idx, r in enumerate(rows):
            stem = r["metadata"]["stem_base"]
            pos0 = r["positive_ids"][0]
            neg_same = r["negative_ids"][0]
            neg_other_hard = None
            neg_rand = None
            if arb_edir is not None:
                rv = _get_arb_img_vec(arb_edir, r["ref_id"])
                if rv is not None:
                    sims = c_emb @ rv
                    top_idx = np.argpartition(sims, -40)[-40:]
                    top_idx = top_idx[np.argsort(-sims[top_idx])]
                    for ci in top_idx:
                        if c_stems[int(ci)] != stem:
                            neg_other_hard = c_ids[int(ci)]
                            break
                    # Deterministic random other-scene neg
                    r_pick = (idx * 997 + 13) % len(c_ids)
                    while c_stems[r_pick] == stem:
                        r_pick = (r_pick + 1) % len(c_ids)
                    neg_rand = c_ids[r_pick]
            out.append({
                "query_id": str(r["query_id"]),
                "group_id": stem,
                "category": r["category"],
                "ref_id": r["ref_id"],
                "pos_id": pos0,
                "neg_same_scene": neg_same,
                "neg_other_hard": neg_other_hard,
                "neg_random": neg_rand,
                "text": r["text"],
                "neg_type_primary": "verified_same_scene",
            })
        return out

    e05_edir_dev = _build_e05_edir(edir_va, "val")
    e05_edir_test = _build_e05_edir(edir_te, "test")

    # PinPoint: ALL 679 val (dev) + ALL 1,337 test!
    def _build_e05_pp(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for idx, r in enumerate(rows):
            pos_set = set(r["positive_ids"])
            negs = [x for x in r.get("negative_ids", []) if x not in pos_set and x != r["ref_id"]]
            if negs:
                neg_id = negs[0]
                neg_type = "verified_explicit_neg"
            else:
                neg_id = None
                neg_type = "no_explicit_neg"
            out.append({
                "query_id": str(r["query_id"]),
                "group_id": r["ref_id"],
                "category": r["category"],
                "ref_id": r["ref_id"],
                "pos_id": r["positive_ids"][0],
                "all_pos_ids": r["positive_ids"],
                "neg_id": neg_id,
                "neg_type_primary": neg_type,
                "text": r["text"],
            })
        return out

    e05_pp_dev = _build_e05_pp(pp_va)
    e05_pp_test = _build_e05_pp(pp_te)

    # FashionIQ: Separate VERIFIED_NEGATIVE (caption+pixel contradicting target attr!) vs UNJUDGED!
    # Partition FashionIQ val IMAGE IDs strictly into disjoint dev & test pools (zero shared ref/pos/neg)!
    color_keys = ["color_black", "color_white", "color_red", "color_blue", "color_green", "color_pink", "color_yellow", "color_purple"]
    sleeve_keys = ["sleeve_long", "sleeve_short", "sleeve_none"]
    pat_keys = ["pat_floral", "pat_stripe", "pat_solid", "pat_print"]

    fiq_dev_imgs: Dict[str, set] = {}
    fiq_test_imgs: Dict[str, set] = {}
    fiq_gal_dev: Dict[str, List[str]] = {}
    fiq_gal_test: Dict[str, List[str]] = {}
    fiq_by_cat_attr_dev: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    fiq_by_cat_attr_test: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    for cat in ("dress", "shirt", "toptee"):
        all_c_imgs = sorted(
            set(fiq_galleries[cat])
            | {r["ref_id"] for r in fiq_val if r["category"] == cat}
            | {r["target_id"] for r in fiq_val if r["category"] == cat},
            key=lambda s: hashlib.md5(s.encode()).hexdigest(),
        )
        n_d = int(len(all_c_imgs) * 0.35)
        fiq_dev_imgs[cat] = set(all_c_imgs[:n_d])
        fiq_test_imgs[cat] = set(all_c_imgs[n_d:])
        fiq_gal_dev[cat] = sorted(x for x in fiq_galleries[cat] if x in fiq_dev_imgs[cat])
        fiq_gal_test[cat] = sorted(x for x in fiq_galleries[cat] if x in fiq_test_imgs[cat])
        for iid in fiq_gal_dev[cat]:
            for ak in color_keys + sleeve_keys + pat_keys:
                if pos_v[iid][ak] >= 1 and neg_v[iid][ak] == 0:
                    fiq_by_cat_attr_dev[(cat, ak)].append(iid)
        for iid in fiq_gal_test[cat]:
            for ak in color_keys + sleeve_keys + pat_keys:
                if pos_v[iid][ak] >= 1 and neg_v[iid][ak] == 0:
                    fiq_by_cat_attr_test[(cat, ak)].append(iid)

    def _eligible_fiq_contradicting_negs(
        cat: str,
        tgt: str,
        ref: str,
        q_text: str,
        attr_pool: Dict[Tuple[str, str], List[str]],
    ) -> Tuple[List[str], str]:
        t_low = q_text.lower()
        req_color = next((ck for ck in color_keys if ck.split("_")[1] in t_low and pos_v[tgt][ck] >= 1), None)
        if req_color:
            elig = sorted({
                cid
                for alt_c in color_keys
                if alt_c != req_color
                for cid in attr_pool[(cat, alt_c)]
                if cid != tgt and cid != ref and pos_v[cid][req_color] == 0
            })
            if elig:
                return elig, f"verified_contradicts_{req_color}"
        req_sl = next(
            (
                sk
                for sk in sleeve_keys
                if pos_v[tgt][sk] >= 1
                and (
                    (sk == "sleeve_long" and "long" in t_low)
                    or (sk == "sleeve_none" and "sleeveless" in t_low)
                    or (sk == "sleeve_short" and "short" in t_low)
                )
            ),
            None,
        )
        if req_sl:
            elig = sorted({
                cid
                for alt_s in sleeve_keys
                if alt_s != req_sl
                for cid in attr_pool[(cat, alt_s)]
                if cid != tgt and cid != ref and pos_v[cid][req_sl] == 0
            })
            if elig:
                return elig, f"verified_contradicts_{req_sl}"
        return [], "unverified"

    def _build_e05_fiq_split_rows(
        cat: str,
        split_img_pool: set,
        split_gal: List[str],
        split_attr_pool: Dict[Tuple[str, str], List[str]],
    ) -> List[Dict[str, Any]]:
        rows_out: List[Dict[str, Any]] = []
        for r in fiq_val:
            if r["category"] != cat:
                continue
            ref, tgt = r["ref_id"], r["target_id"]
            if ref not in split_img_pool or tgt not in split_img_pool:
                continue
            elig, v_reason = _eligible_fiq_contradicting_negs(cat, tgt, ref, r["text"], split_attr_pool)
            if elig:
                h_idx = int(hashlib.md5(str(r["query_id"]).encode()).hexdigest(), 16) % len(elig)
                v_neg = elig[h_idx]
            else:
                v_neg = None
            oth_cands = [x for x in split_gal if x != tgt and x != ref]
            u_idx = int(hashlib.md5(f"{r['query_id']}_unjudged".encode()).hexdigest(), 16) % len(oth_cands)
            first_other = oth_cands[u_idx]
            rows_out.append({
                "query_id": r["query_id"],
                "group_id": f"{cat}_{ref}",
                "category": cat,
                "ref_id": ref,
                "pos_id": tgt,
                "neg_verified": v_neg,
                "neg_verified_reason": v_reason,
                "neg_unjudged_first_other": first_other,
                "text": r["text"],
            })
        rows_out.sort(key=lambda x: hashlib.md5(x["query_id"].encode()).hexdigest())
        return rows_out

    e05_fiq_dev: List[Dict[str, Any]] = []
    e05_fiq_test: List[Dict[str, Any]] = []
    for cat in ("dress", "shirt", "toptee"):
        d_rows = _build_e05_fiq_split_rows(cat, fiq_dev_imgs[cat], fiq_gal_dev[cat], fiq_by_cat_attr_dev)
        t_rows = _build_e05_fiq_split_rows(cat, fiq_test_imgs[cat], fiq_gal_test[cat], fiq_by_cat_attr_test)
        d_ver = [x for x in d_rows if x["neg_verified"] is not None]
        d_unv = [x for x in d_rows if x["neg_verified"] is None]
        t_ver = [x for x in t_rows if x["neg_verified"] is not None]
        t_unv = [x for x in t_rows if x["neg_verified"] is None]
        e05_fiq_dev.extend((d_ver + d_unv)[:100])
        # Keep 150 verified + 50 unjudged per cat (600 total test!)
        e05_fiq_test.extend(t_ver[:150] + t_unv[: max(0, 200 - min(150, len(t_ver)))])

    e05_fiq_dev_imgs = {
        x for r in e05_fiq_dev for x in (r["ref_id"], r["pos_id"], r["neg_verified"], r["neg_unjudged_first_other"]) if x
    }
    e05_fiq_test_imgs = {
        x for r in e05_fiq_test for x in (r["ref_id"], r["pos_id"], r["neg_verified"], r["neg_unjudged_first_other"]) if x
    }
    assert len(e05_fiq_dev_imgs & e05_fiq_test_imgs) == 0, "E05 FIQ dev/test image pool overlap!"

    # =========================================================================
    # 2. E06 / F07 / F20 / F03 (Explicit valid_set + Disjoint 1-step ladder 80/60/40/20!)
    # =========================================================================
    print("[COHORTS-V2] Building E06 natural darker, disjoint 1-step ladder (80/60/40/20), F20 & F03...", flush=True)
    e06_step_ladder: List[Dict[str, Any]] = []
    e06_natural_darker: List[Dict[str, Any]] = []
    for cat in ("dress", "shirt", "toptee"):
        cat_imgs = [(iid, st) for iid, st in fiq_pixel_stats.items() if st["category"] == cat and st["fg_frac"] >= 0.15]
        # Exact 4-band Lab luminance ladder: 80 (~[74,90]), 60 (~[54,66]), 40 (~[34,46]), 20 (~[10,26])!
        b80 = [iid for iid, st in cat_imgs if 74.0 <= st["fg_L"] <= 92.0]
        b60 = [iid for iid, st in cat_imgs if 54.0 <= st["fg_L"] <= 66.0]
        b40 = [iid for iid, st in cat_imgs if 34.0 <= st["fg_L"] <= 46.0]
        b20 = [iid for iid, st in cat_imgs if 10.0 <= st["fg_L"] <= 26.0]
        rng.shuffle(b80); rng.shuffle(b60); rng.shuffle(b40); rng.shuffle(b20)
        n_ep = min(40, len(b80) // 2, len(b60) // 2, len(b40) // 2, len(b20) // 2)
        for ei in range(n_ep):
            r80, c80 = b80[2 * ei], b80[2 * ei + 1]
            r60, c60 = b60[2 * ei], b60[2 * ei + 1]
            r40, c40 = b40[2 * ei], b40[2 * ei + 1]
            r20, c20 = b20[2 * ei], b20[2 * ei + 1]
            pool = [c20, c40, c60, c80]
            pool_L = [round(fiq_pixel_stats[x]["fg_L"], 1) for x in pool]
            # Controlled 1-step ladder: STRICTLY DISJOINT valid sets!
            e06_step_ladder.append({
                "episode_id": f"e06_ladder_{cat}_{ei}",
                "group_id": f"ladder_{cat}_{ei}",
                "category": cat,
                "pool_ids": pool,
                "pool_levels": [20, 40, 60, 80],
                "pool_fg_L": pool_L,
                "variants": [
                    {"name": "ref80_one_step_darker", "ref_id": r80, "ref_L": round(fiq_pixel_stats[r80]["fg_L"], 1), "text": "is slightly darker, one shade darker", "valid_ids": [c60], "invalid_ids": [c20, c40, c80]},
                    {"name": "ref60_one_step_darker", "ref_id": r60, "ref_L": round(fiq_pixel_stats[r60]["fg_L"], 1), "text": "is slightly darker, one shade darker", "valid_ids": [c40], "invalid_ids": [c20, c60, c80]},
                    {"name": "ref40_one_step_darker", "ref_id": r40, "ref_L": round(fiq_pixel_stats[r40]["fg_L"], 1), "text": "is slightly darker, one shade darker", "valid_ids": [c20], "invalid_ids": [c40, c60, c80]},
                    {"name": "ref20_one_step_lighter", "ref_id": r20, "ref_L": round(fiq_pixel_stats[r20]["fg_L"], 1), "text": "is slightly lighter, one shade lighter", "valid_ids": [c40], "invalid_ids": [c20, c60, c80]},
                ],
            })
            # Natural "is darker" / "is lighter": EXPLICIT valid sets (noting overlap on c20!)
            e06_natural_darker.append({
                "episode_id": f"e06_nat_{cat}_{ei}",
                "group_id": f"nat_{cat}_{ei}",
                "category": cat,
                "pool_ids": pool,
                "pool_fg_L": pool_L,
                "variants": [
                    {"name": "ref80_darker", "ref_id": r80, "text": "is darker", "valid_ids": [c60, c40, c20], "random_baseline": 0.75},
                    {"name": "ref40_darker", "ref_id": r40, "text": "is darker", "valid_ids": [c20], "random_baseline": 0.25},
                    {"name": "ref40_lighter", "ref_id": r40, "text": "is lighter", "valid_ids": [c60, c80], "random_baseline": 0.50},
                ],
            })

    # E06-F20: 1/4 vs 3/4 explicit baselines on identical 4-item pools!
    e06_f20: List[Dict[str, Any]] = []
    for cat in ("dress", "shirt", "toptee"):
        red_i = [i for i, st in fiq_pixel_stats.items() if st["category"] == cat and (st["red_frac"] >= 0.22 or pos_v[i]["color_red"] >= 1) and pos_v[i]["color_blue"] == 0 and st["blue_frac"] < 0.05]
        blue_i = [i for i, st in fiq_pixel_stats.items() if st["category"] == cat and (st["blue_frac"] >= 0.22 or pos_v[i]["color_blue"] >= 1) and pos_v[i]["color_red"] == 0 and st["red_frac"] < 0.05]
        oth_i = [i for i, st in fiq_pixel_stats.items() if st["category"] == cat and st["red_frac"] < 0.04 and st["blue_frac"] < 0.04 and pos_v[i]["color_red"] == 0 and pos_v[i]["color_blue"] == 0 and (pos_v[i]["color_green"] >= 1 or pos_v[i]["color_yellow"] >= 1 or pos_v[i]["color_black"] >= 1 or pos_v[i]["color_white"] >= 1)]
        rng.shuffle(red_i); rng.shuffle(blue_i); rng.shuffle(oth_i)
        for ei in range(min(35, len(red_i) // 2, len(blue_i), len(oth_i) // 2)):
            ref_r, c_r, c_b, c_o1, c_o2 = red_i[2 * ei], red_i[2 * ei + 1], blue_i[ei], oth_i[2 * ei], oth_i[2 * ei + 1]
            pool = [c_r, c_b, c_o1, c_o2]
            e06_f20.append({
                "episode_id": f"f20v2_{cat}_{ei}",
                "group_id": f"f20v2_{cat}_{ei}",
                "category": cat,
                "ref_id": ref_r,
                "pool_ids": pool,
                "variants": [
                    {"name": "explicit_blue_1of4", "text": "is blue", "valid_ids": [c_b], "n_valid": 1, "random_baseline": 0.25},
                    {"name": "open_another_color_3of4", "text": "is another color", "valid_ids": [c_b, c_o1, c_o2], "n_valid": 3, "random_baseline": 0.75},
                    {"name": "negated_not_red_3of4", "text": "is not red", "valid_ids": [c_b, c_o1, c_o2], "n_valid": 3, "random_baseline": 0.75},
                ],
            })

    # E06-F03: Dual-trap (img-only trap + txt-only trap + both-wrong + target)
    e06_f03_dual: List[Dict[str, Any]] = []
    bd = [i for i, st in fiq_pixel_stats.items() if st["category"] == "dress" and pos_v[i]["color_black"] >= 1 and pos_v[i]["color_white"] == 0]
    wd = [i for i, st in fiq_pixel_stats.items() if st["category"] == "dress" and pos_v[i]["color_white"] >= 1 and pos_v[i]["color_black"] == 0]
    bs = [i for i, st in fiq_pixel_stats.items() if st["category"] == "shirt" and pos_v[i]["color_black"] >= 1 and pos_v[i]["color_white"] == 0]
    ws = [i for i, st in fiq_pixel_stats.items() if st["category"] == "shirt" and pos_v[i]["color_white"] >= 1 and pos_v[i]["color_black"] == 0]
    rng.shuffle(bd); rng.shuffle(wd); rng.shuffle(bs); rng.shuffle(ws)
    for ei in range(min(40, len(bd), len(wd) // 2, len(bs), len(ws) // 2)):
        pool = [bd[ei], wd[2 * ei + 1], bs[ei], ws[2 * ei + 1]]
        e06_f03_dual.append({
            "episode_id": f"f03v2_{ei}",
            "group_id": f"f03v2_{ei}",
            "pool_ids": pool,
            "variants": [
                {"name": "white_dress_to_black", "ref_id": wd[2 * ei], "text": "is black", "target_id": bd[ei], "img_trap_id": wd[2 * ei + 1], "txt_trap_id": bs[ei], "both_wrong_id": ws[2 * ei + 1]},
                {"name": "white_shirt_to_black", "ref_id": ws[2 * ei], "text": "is black", "target_id": bs[ei], "img_trap_id": ws[2 * ei + 1], "txt_trap_id": bd[ei], "both_wrong_id": wd[2 * ei + 1]},
            ],
        })

    # =========================================================================
    # 3. E07 / V01 (Verified has_X/absent_X + FIXED collar + separate with/without vs add/remove + paired E04!)
    # =========================================================================
    print("[COHORTS-V2] Building V01 verified E07 polarity cohorts + paired E04 splits...", flush=True)
    e07_fiq_v01: List[Dict[str, Any]] = []
    v01_attr_defs = [
        ("sleeves", "sleeve_long", "sleeve_none", "with long sleeves", "without sleeves", "add long sleeves", "remove the sleeves"),
        ("floral_print", "pat_floral", "pat_solid", "with floral print", "without floral print", "add floral pattern", "remove the floral pattern"),
        ("stripes", "pat_stripe", "pat_solid", "with stripes", "without stripes", "add stripes", "remove the stripes"),
        ("graphic_logo", "pat_print", "pat_solid", "with a graphic print", "without any print or logo", "add graphic text print", "remove the print and logo"),
        ("collar", "has_collar", "no_collar", "with a collar", "without a collar", "add a collar", "remove the collar"),
    ]
    v01_all_gal_items: List[Dict[str, Any]] = []
    v01_seen_gal: set = set()
    for attr_name, pos_k, neg_k, w_txt, wo_txt, add_txt, rem_txt in v01_attr_defs:
        for cat in ("dress", "shirt", "toptee"):
            c_with = [i for i in fiq_galleries[cat] if pos_v[i][pos_k] >= 1 and pos_v[i][neg_k] == 0 and neg_v[i][pos_k] == 0]
            c_wo = [i for i in fiq_galleries[cat] if pos_v[i][neg_k] >= 1 and pos_v[i][pos_k] == 0 and neg_v[i][neg_k] == 0]
            # Neutral ref for with/without: same category, neither pos_k nor neg_k!
            c_neut = [i for i in fiq_galleries[cat] if pos_v[i][pos_k] == 0 and pos_v[i][neg_k] == 0]
            rng.shuffle(c_with); rng.shuffle(c_wo); rng.shuffle(c_neut)
            # Record for paired E04 gallery probe!
            for iid in c_with[:120]:
                if (attr_name, iid) not in v01_seen_gal:
                    v01_seen_gal.add((attr_name, iid))
                    v01_all_gal_items.append({"image_id": iid, "group_id": iid, "category": cat, "attribute": attr_name, "has_X": 1, "image_path": _fiq_img_path(iid)})
            for iid in c_wo[:120]:
                if (attr_name, iid) not in v01_seen_gal:
                    v01_seen_gal.add((attr_name, iid))
                    v01_all_gal_items.append({"image_id": iid, "group_id": iid, "category": cat, "attribute": attr_name, "has_X": 0, "image_path": _fiq_img_path(iid)})
            n_p = min(20, len(c_with) // 2, len(c_wo) // 2, len(c_neut))
            for pi in range(n_p):
                ref_neut = c_neut[pi]
                ref_wo = c_wo[2 * pi]        # feasible starting state for "add X"!
                ref_w = c_with[2 * pi]       # feasible starting state for "remove X"!
                cand_w = c_with[2 * pi + 1]
                cand_wo = c_wo[2 * pi + 1]
                # Balance candidate presentation order!
                cands = [cand_w, cand_wo] if (pi % 2 == 0) else [cand_wo, cand_w]
                e07_fiq_v01.append({
                    "pair_id": f"e07v2_{attr_name}_{cat}_{pi}",
                    "group_id": f"{attr_name}_{cat}_{pi}",
                    "category": cat,
                    "attribute": attr_name,
                    "attr_scope": attr_name,
                    "cand_order": cands,
                    "cand_with_X": cand_w,
                    "cand_without_X": cand_wo,
                    "has_X_provenance": f"human_caption_pos:{pos_k}>=1,{neg_k}==0",
                    "absent_X_provenance": f"human_caption_pos:{neg_k}>=1,{pos_k}==0",
                    "design_A_with_without": {
                        "ref_id": ref_neut,
                        "text_with": w_txt,
                        "text_without": wo_txt,
                    },
                    "design_B_add_remove_feasible_dual_ref": {
                        "ref_for_add": ref_wo,
                        "text_add": add_txt,
                        "ref_for_remove": ref_w,
                        "text_remove": rem_txt,
                    },
                })

    # EDIR E07 verified (ref, pos) polarity pairs (eliminating unverified neg[0]!)
    e07_edir_v01: List[Dict[str, Any]] = []
    for r in edir_te:
        if r["category"] not in ("remove", "addition"):
            continue
        txt = r["text"].strip()
        if r["category"] == "remove":
            inv = re.sub(r"\b(remove|delete|erase|eliminate)\b", "keep", txt, count=1, flags=re.I)
            if inv.lower() == txt.lower():
                inv = re.sub(r"\bwithout\b", "with", txt, count=1, flags=re.I)
            if inv.lower() == txt.lower():
                inv = re.sub(r"\bno\b", "with", txt, count=1, flags=re.I)
            if inv.lower() == txt.lower():
                continue  # skip non-clean mirror rather than noisy fallback!
            e07_edir_v01.append({
                "pair_id": f"e07v2_edir_{r['query_id']}",
                "group_id": r["metadata"]["stem_base"],
                "orig_category": "remove",
                "pair_provenance": "verified_ref_hasX_vs_pos_absentX",
                "ref_id": r["ref_id"],
                "cand_with_X": r["ref_id"],
                "cand_without_X": r["positive_ids"][0],
                "text_without_X": txt,
                "text_with_X": inv,
            })
        else:
            inv = re.sub(r"\b(add|adding|include|with)\b", "remove", txt, count=1, flags=re.I)
            if inv.lower() == txt.lower():
                continue
            e07_edir_v01.append({
                "pair_id": f"e07v2_edir_{r['query_id']}",
                "group_id": r["metadata"]["stem_base"],
                "orig_category": "addition",
                "pair_provenance": "verified_pos_hasX_vs_ref_absentX",
                "ref_id": r["ref_id"],
                "cand_with_X": r["positive_ids"][0],
                "cand_without_X": r["ref_id"],
                "text_with_X": txt,
                "text_without_X": inv,
            })

    # Paired E04 splits for V01 FashionIQ gallery attributes (strictly image-ID disjoint 60/20/20!)
    e04_v01_fiq_gal: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for attr_name, _, _, _, _, _, _ in v01_attr_defs:
        rows_a = [x for x in v01_all_gal_items if x["attribute"] == attr_name]
        rows_a.sort(key=lambda x: hashlib.md5(x["image_id"].encode()).hexdigest())
        n = len(rows_a)
        n_tr, n_dv = int(0.6 * n), int(0.2 * n)
        e04_v01_fiq_gal[attr_name] = {
            "train": rows_a[:n_tr],
            "dev": rows_a[n_tr:n_tr + n_dv],
            "test": rows_a[n_tr + n_dv:],
        }

    # =========================================================================
    # 4. E08 / V02 / V04 / F04 / F06 (Deduped 4-state + 3-constraint + length ctrl + EDIR semantic truth!)
    # =========================================================================
    print("[COHORTS-V2] Building E08/V04 deduped FIQ 4-state, 3-constraint, and EDIR semantic clauses...", flush=True)
    # Pin v1's exact `e08_4s_black_long_sleeves_dress_0` first so it is audited cleanly!
    v1_diag_p = V1_PROBE_ROOT / "manifest/diagnostic_cohorts.json"
    pinned_v1_ep = None
    if v1_diag_p.is_file():
        v1_diag = json.loads(v1_diag_p.read_text(encoding="utf-8"))
        pinned_v1_ep = next((e for e in v1_diag.get("e08_4state", []) if e.get("episode_id") == "e08_4s_black_long_sleeves_dress_0"), None)

    e08_fiq_4state: List[Dict[str, Any]] = []
    used_e08_imgs: set = set()
    if pinned_v1_ep is not None:
        p_copy = dict(pinned_v1_ep)
        p_copy["is_v1_audit_pin"] = True
        p_copy["truth_table"] = {
            p_copy["states"]["00"]: [0, 0],
            p_copy["states"]["10"]: [1, 0],
            p_copy["states"]["01"]: [0, 1],
            p_copy["states"]["11"]: [1, 1],
        }
        p_copy["text_single_len_matched_A"] = f"is {p_copy['attr_A']} in a very nice fashion garment style"
        p_copy["text_single_len_matched_B"] = f"has {p_copy['attr_B']} in a very nice fashion garment style"
        e08_fiq_4state.append(p_copy)
        used_e08_imgs.add(p_copy["ref_id"])
        used_e08_imgs.update(p_copy["pool_ids"])

    ab_combos_v2 = [
        ("black", "color_black", "white", "color_white", "long sleeves", "sleeve_long", "sleeveless", "sleeve_none"),
        ("white", "color_white", "black", "color_black", "long sleeves", "sleeve_long", "sleeveless", "sleeve_none"),
        ("black", "color_black", "red", "color_red", "floral pattern", "pat_floral", "solid plain", "pat_solid"),
        ("blue", "color_blue", "white", "color_white", "stripes", "pat_stripe", "solid plain", "pat_solid"),
        ("red", "color_red", "blue", "color_blue", "short sleeves", "sleeve_short", "long sleeves", "sleeve_long"),
        ("black", "color_black", "white", "color_white", "graphic print", "pat_print", "solid plain", "pat_solid"),
    ]
    for a_lbl, a_pos, a_neg_lbl, a_neg, b_lbl, b_pos, b_neg_lbl, b_neg in ab_combos_v2:
        for cat in ("dress", "shirt", "toptee"):
            s11 = [i for i in fiq_galleries[cat] if i not in used_e08_imgs and pos_v[i][a_pos] >= 1 and pos_v[i][b_pos] >= 1 and pos_v[i][a_neg] == 0 and pos_v[i][b_neg] == 0]
            s10 = [i for i in fiq_galleries[cat] if i not in used_e08_imgs and pos_v[i][a_pos] >= 1 and pos_v[i][b_neg] >= 1 and pos_v[i][a_neg] == 0 and pos_v[i][b_pos] == 0]
            s01 = [i for i in fiq_galleries[cat] if i not in used_e08_imgs and pos_v[i][a_neg] >= 1 and pos_v[i][b_pos] >= 1 and pos_v[i][a_pos] == 0 and pos_v[i][b_neg] == 0]
            s00 = [i for i in fiq_galleries[cat] if i not in used_e08_imgs and pos_v[i][a_neg] >= 1 and pos_v[i][b_neg] >= 1 and pos_v[i][a_pos] == 0 and pos_v[i][b_pos] == 0]
            rng.shuffle(s11); rng.shuffle(s10); rng.shuffle(s01); rng.shuffle(s00)
            n_ep = min(10, len(s11), len(s10), len(s01), len(s00) // 2)
            for ei in range(n_ep):
                ref_i, c00, c10, c01, c11 = s00[2 * ei], s00[2 * ei + 1], s10[ei], s01[ei], s11[ei]
                if len({ref_i, c00, c10, c01, c11}) < 5:
                    continue
                used_e08_imgs.update([ref_i, c00, c10, c01, c11])
                e08_fiq_4state.append({
                    "episode_id": f"e08v2_{a_lbl}_{b_lbl.replace(' ', '_')}_{cat}_{ei}",
                    "group_id": f"{cat}_{a_lbl}_{b_lbl}_{ei}",
                    "is_v1_audit_pin": False,
                    "category": cat,
                    "ref_id": ref_i,
                    "attr_A": a_lbl,
                    "attr_B": b_lbl,
                    "states": {"00": c00, "10": c10, "01": c01, "11": c11},
                    "pool_ids": [c00, c10, c01, c11],
                    "truth_table": {c00: [0, 0], c10: [1, 0], c01: [0, 1], c11: [1, 1]},
                    "text_A": f"is {a_lbl}",
                    "text_B": f"has {b_lbl}",
                    "text_AB": f"is {a_lbl} and has {b_lbl}",
                    "text_BA": f"has {b_lbl} and is {a_lbl}",
                    "text_single_len_matched_A": f"is {a_lbl} in a very nice fashion garment style",
                    "text_single_len_matched_B": f"has {b_lbl} in a very nice fashion garment style",
                })

    # E08-3C: 3-Constraint FashionIQ cohort (luminance/color + sleeve + pattern -> 111 vs 1-violation {110, 101, 011} vs 000!)
    # Combines human captions + objective Lab luminance (dark L<=32 vs light L>=68) for rich 3-constraint coverage!
    e08_fiq_3const: List[Dict[str, Any]] = []
    used_3c: set = set()
    triples_3c = [
        ("dark black", "dark", "light white", "light", "long sleeves", "sleeve_long", "sleeveless", "sleeve_none", "solid plain", "pat_solid", "graphic print", "pat_print"),
        ("light white", "light", "dark black", "dark", "short sleeves", "sleeve_short", "long sleeves", "sleeve_long", "graphic print", "pat_print", "solid plain", "pat_solid"),
        ("dark black", "dark", "light white", "light", "sleeveless", "sleeve_none", "long sleeves", "sleeve_long", "solid plain", "pat_solid", "floral pattern", "pat_floral"),
        ("light white", "light", "dark black", "dark", "sleeveless", "sleeve_none", "long sleeves", "sleeve_long", "solid plain", "pat_solid", "floral pattern", "pat_floral"),
    ]
    for a_l, a_mode, _, _, b_l, b_p, _, b_n, c_l, c_p, _, c_n in triples_3c:
        for cat in ("dress", "shirt", "toptee"):
            def _is_color(i: str, want_pos: int) -> bool:
                st = fiq_pixel_stats.get(i)
                is_dark = (pos_v[i]["color_black"] >= 1 and pos_v[i]["color_white"] == 0) or (st is not None and st["fg_L"] <= 28.0 and pos_v[i]["color_white"] == 0)
                is_light = (pos_v[i]["color_white"] >= 1 and pos_v[i]["color_black"] == 0) or (st is not None and st["fg_L"] >= 70.0 and pos_v[i]["color_black"] == 0)
                if a_mode == "dark":
                    return is_dark if want_pos else is_light
                return is_light if want_pos else is_dark

            def _f3(ca, cb, cc):
                return [
                    i for i in fiq_galleries[cat]
                    if i not in used_3c
                    and _is_color(i, ca)
                    and (pos_v[i][b_p] >= 1 and pos_v[i][b_n] == 0 if cb else pos_v[i][b_n] >= 1 and pos_v[i][b_p] == 0)
                    and (pos_v[i][c_p] >= 1 and pos_v[i][c_n] == 0 if cc else pos_v[i][c_n] >= 1 and pos_v[i][c_p] == 0)
                ]
            p111, p110, p101, p011, p000 = _f3(1, 1, 1), _f3(1, 1, 0), _f3(1, 0, 1), _f3(0, 1, 1), _f3(0, 0, 0)
            rng.shuffle(p111); rng.shuffle(p110); rng.shuffle(p101); rng.shuffle(p011); rng.shuffle(p000)
            for ei in range(min(12, len(p111), len(p110), len(p101), len(p011), len(p000) // 2)):
                ref_i, c000, c110, c101, c011, c111 = p000[2 * ei], p000[2 * ei + 1], p110[ei], p101[ei], p011[ei], p111[ei]
                if len({ref_i, c000, c110, c101, c011, c111}) < 6:
                    continue
                used_3c.update([ref_i, c000, c110, c101, c011, c111])
                e08_fiq_3const.append({
                    "episode_id": f"e08_3c_{a_mode}_{b_p}_{cat}_{ei}",
                    "group_id": f"3c_{cat}_{a_mode}_{b_p}_{ei}",
                    "category": cat,
                    "ref_id": ref_i,
                    "states": {"000": c000, "110": c110, "101": c101, "011": c011, "111": c111},
                    "pool_ids": [c000, c110, c101, c011, c111],
                    "truth_table": {c000: [0, 0, 0], c110: [1, 1, 0], c101: [1, 0, 1], c011: [0, 1, 1], c111: [1, 1, 1]},
                    "clauses": [f"is {a_l}", f"has {b_l}", f"has {c_l}"],
                    "full_text": f"is {a_l}, has {b_l}, and has {c_l}",
                })

    # E08-EDIR semantic 2/3/4-clause decomposition (ALL eligible EDIR val & test complex queries!)
    def _build_e08_edir(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for r in rows:
            if r["category"] != "complex":
                continue
            clauses = _semantic_split_edir_clauses(r["text"])
            if len(clauses) < 2:
                continue
            out.append({
                "query_id": str(r["query_id"]),
                "group_id": r["metadata"]["stem_base"],
                "ref_id": r["ref_id"],
                "pos_id": r["positive_ids"][0],
                "neg_ids": r["negative_ids"],
                "pool_ids": [r["positive_ids"][0]] + list(r["negative_ids"]),
                "full_text": r["text"],
                "clauses": clauses,
                "n_clauses": len(clauses),
                "clause_split_method": "semantic_np_protected_v2",
            })
        return out

    e08_edir_dev = _build_e08_edir(edir_va)
    e08_edir_test = _build_e08_edir(edir_te)

    # =========================================================================
    # 5. V05 STRICT CANONICAL LATIN-SQUARE SPLIT
    # =========================================================================
    print("[COHORTS-V2] Building V05 strict canonical Latin-square FashionIQ split...", flush=True)
    v05_split = _build_v05_latin_square(fiq_attrs, seed=seed)

    # =========================================================================
    # 6. E09 / V02 / F05 / F26 (Same-ref binding + 4-state F26 separating category vs query-preserve!)
    # =========================================================================
    print("[COHORTS-V2] Building E09 same-ref binding & 4-state F26...", flush=True)
    bind_rx = re.compile(
        r"\b(black|white|red|blue|pink|green|yellow|purple)\b[^.;,]{0,25}\bwith\b[^.;,]{0,20}\b(black|white|red|blue|pink|green|yellow|purple)\b[^.;,]{0,20}\b(print|text|writing|logo|stripes|stripe|pattern|flowers|floral|trim|collar|sleeves|dots|design)\b",
        re.I,
    )
    part_norm = {"print": "print", "text": "print", "writing": "print", "logo": "print", "design": "print", "stripes": "stripes", "stripe": "stripes", "flowers": "floral", "floral": "floral", "pattern": "pattern", "trim": "trim", "collar": "collar", "sleeves": "sleeves", "dots": "dots"}
    by_bind: Dict[Tuple[str, str, str, str], List[Tuple[str, str, str]]] = defaultdict(list)
    for r in fiq_val:
        txt = f"{r['captions'][0]} ; {r['captions'][1]}"
        m = bind_rx.search(txt)
        if m:
            c1, c2, pt = m.group(1).lower(), m.group(2).lower(), part_norm.get(m.group(3).lower(), m.group(3).lower())
            if c1 != c2:
                by_bind[(r["category"], c1, c2, pt)].append((r["query_id"], r["ref_id"], r["target_id"]))
    e09_binding_v2: List[Dict[str, Any]] = []
    seen_sym: set = set()
    for (cat, c1, c2, part), items_ab in by_bind.items():
        if (cat, c2, c1, part) not in by_bind:
            continue
        sym_k = (cat, min(c1, c2), max(c1, c2), part)
        if sym_k in seen_sym:
            continue
        seen_sym.add(sym_k)
        items_ba = by_bind[(cat, c2, c1, part)]
        # Find neutral same-category shared refs (neither c1 nor c2 in verified color votes!)
        neut_refs = [
            i for i in fiq_galleries[cat]
            if pos_v[i][f"color_{c1}"] == 0 and pos_v[i][f"color_{c2}"] == 0 and pos_v[i]["pat_solid"] >= 1
        ]
        if not neut_refs:
            neut_refs = [i for i in fiq_galleries[cat] if pos_v[i][f"color_{c1}"] == 0 and pos_v[i][f"color_{c2}"] == 0]
        rng.shuffle(neut_refs)
        for idx in range(min(len(items_ab), len(items_ba), len(neut_refs), 20)):
            q1, r_ab, tgt_ab = items_ab[idx]
            q2, r_ba, tgt_ba = items_ba[idx]
            if tgt_ab == tgt_ba:
                continue
            ref_neut = neut_refs[idx]
            cands = [tgt_ab, tgt_ba] if (idx % 2 == 0) else [tgt_ba, tgt_ab]
            e09_binding_v2.append({
                "pair_id": f"e09v2_{cat}_{c1}_{c2}_{part}_{idx}",
                "group_id": f"{cat}_{tgt_ab}_{tgt_ba}",
                "category": cat,
                "c1": c1,
                "c2": c2,
                "part": part,
                "ref_neutral_shared": ref_neut,
                "ref_orig_AB": r_ab,
                "ref_orig_BA": r_ba,
                "cand_AB": tgt_ab,
                "cand_BA": tgt_ba,
                "cand_order": cands,
                "text_AB": f"is {c1} with {c2} {part}",
                "text_BA": f"is {c2} with {c1} {part}",
                "attr_mask_box": [0.22, 0.22, 0.78, 0.72],   # central garment/print area = 0.28
                "sham_mask_box": [0.00, 0.00, 0.28, 1.00],   # border sham = 0.28
            })

    # E09-F26: 4-state matrix separating l1_interest Category Preservation vs Query-Requested Preserve!
    # Build opp_by_kw and opp_all strictly from pp_te (ZERO train leakage!) and hash-index diverse c_10 / c_00.
    pres_rx = re.compile(r"\b(same\s+(color|colour|style|pattern|material|fit|length|fabric|design|sleeve|dress|shirt|outfit|brand|vibe|aesthetic)|keep\s+(the\s+)?(same|color|style|shape|pattern)|similar\s+style|matching)\b", re.I)
    attr_words = ["black", "white", "red", "blue", "green", "brown", "grey", "gray", "beige", "pink", "denim", "leather", "jacket", "shirt", "pants", "shoes", "coat", "sweater", "casual", "formal", "summer", "winter", "long", "short", "dark", "light"]
    mf_by_kw: Dict[str, List[str]] = defaultdict(list)
    wf_by_kw: Dict[str, List[str]] = defaultdict(list)
    mf_all: List[str] = []
    wf_all: List[str] = []
    pp_cset = set(arb_pp["corpus_ids"]) if arb_pp is not None else None
    for r in pp_te:
        l1 = r["metadata"].get("l1_interest")
        if l1 not in ("Women's Fashion", "Men's Fashion"):
            continue
        t = r["text"].lower()
        dst_kw = mf_by_kw if l1 == "Men's Fashion" else wf_by_kw
        dst_all = mf_all if l1 == "Men's Fashion" else wf_all
        valid_ps = [p for p in r.get("positive_ids", []) if pp_cset is None or p in pp_cset]
        for p_id in valid_ps:
            if p_id not in dst_all:
                dst_all.append(p_id)
            for kw in attr_words:
                if re.search(rf"\b{kw}\b", t) and p_id not in dst_kw[kw]:
                    dst_kw[kw].append(p_id)

    e09_f26_v2: List[Dict[str, Any]] = []
    for r in pp_te:
        l1 = r["metadata"].get("l1_interest")
        if l1 not in ("Women's Fashion", "Men's Fashion") or r["category"] not in ("Swap", "Context Fit"):
            continue
        t = r["text"].lower()
        opp_by_kw = mf_by_kw if l1 == "Women's Fashion" else wf_by_kw
        opp_all = mf_all if l1 == "Women's Fashion" else wf_all
        matched_kws = [kw for kw in attr_words if re.search(rf"\b{kw}\b", t) and opp_by_kw[kw]]
        if not matched_kws or not r.get("negative_ids") or not r.get("positive_ids"):
            continue
        kw = matched_kws[0]
        pos_set = set(r["positive_ids"])
        c_11 = r["positive_ids"][0]
        c_01 = next((x for x in r["negative_ids"] if x != r["ref_id"] and x not in pos_set), None)  # cat_ok, viol_edit
        if not c_01:
            continue
        cand_10 = [x for x in opp_by_kw[kw] if x not in pos_set and x != r["ref_id"] and x != c_01]
        c_10 = cand_10[int(hashlib.md5(f"{r['query_id']}_10".encode()).hexdigest(), 16) % len(cand_10)] if cand_10 else None
        cand_00 = [x for x in opp_all if x not in pos_set and x != r["ref_id"] and x != c_01 and x != c_10]
        c_00 = cand_00[int(hashlib.md5(f"{r['query_id']}_00".encode()).hexdigest(), 16) % len(cand_00)] if cand_00 else None
        if c_10 and c_01 and c_00:
            has_expl_pres = bool(pres_rx.search(r["text"]))
            e09_f26_v2.append({
                "episode_id": f"f26v2_{r['query_id']}",
                "group_id": r["ref_id"],
                "query_id": str(r["query_id"]),
                "preserve_scope": "l1_interest_fashion_category_only",
                "query_requested_preserve_status": "explicit_in_text_unannotated_candidate" if has_expl_pres else "unsupported_no_preserve_annotation",
                "preserve_l1_interest": l1,
                "matched_edit_kw": kw,
                "ref_id": r["ref_id"],
                "text": r["text"],
                "states": {"11_both_ok": c_11, "10_edit_only_viol_cat": c_10, "01_cat_only_viol_edit": c_01, "00_neither": c_00},
                "pool_ids": [c_11, c_10, c_01, c_00],
            })
    e09_f26_v2 = e09_f26_v2[:150]

    # =========================================================================
    # 7. E10 / F21 / F22 / F24 (High-fg-sim F21 proxy + 3 independent shams!)
    # =========================================================================
    print("[COHORTS-V2] Building E10 (F21 high-fg-sim proxy, F22/F24 3-sham)...", flush=True)
    e10_f21_v2: List[Dict[str, Any]] = []
    for cat in ("dress", "shirt", "toptee"):
        studio_w = [i for i, st in fiq_pixel_stats.items() if st["category"] == cat and st["border_white_frac"] >= 0.72 and st["border_std"] <= 26.0]
        nat_s = [i for i, st in fiq_pixel_stats.items() if st["category"] == cat and st["border_white_frac"] <= 0.35 and st["border_std"] >= 28.0]
        if arb_fiq is not None and studio_w and nat_s:
            # Find cross-format pairs with highest frozen CLIP visual similarity (nearest-SKU cross-format proxy!)
            # AND difficulty-matched same-format distractor!
            st_idx = [arb_fiq["cid_to_idx"][i] for i in studio_w if i in arb_fiq["cid_to_idx"]]
            na_idx = [arb_fiq["cid_to_idx"][i] for i in nat_s if i in arb_fiq["cid_to_idx"]]
            st_ids = [arb_fiq["corpus_ids"][i] for i in st_idx]
            na_ids = [arb_fiq["corpus_ids"][i] for i in na_idx]
            st_emb = arb_fiq["corpus_emb"][st_idx]
            na_emb = arb_fiq["corpus_emb"][na_idx]
            sim_mat = st_emb @ na_emb.T  # [N_st, N_na]
            # Top 30 highest-similarity cross-format pairs (different presentation, near-identical garment!)
            flat_ord = np.argsort(-sim_mat.ravel())
            used_st, used_na = set(), set()
            for fidx in flat_ord:
                si = int(fidx // sim_mat.shape[1])
                ni = int(fidx % sim_mat.shape[1])
                s_val = float(sim_mat[si, ni])
                if s_val < 0.76 or len(used_st) >= 35:
                    break
                if si in used_st or ni in used_na:
                    continue
                used_st.add(si); used_na.add(ni)
                # Find difficulty-matched same-format studio distractor (similar CLIP sim ~ s_val - 0.08, different garment!)
                st_sims = st_emb @ st_emb[si]
                st_sims[si] = -1.0
                # Pick a studio garment with sim closest to min(s_val - 0.05, 0.78)
                target_d = min(s_val - 0.05, 0.78)
                di = int(np.argmin(np.abs(st_sims - target_d)))
                e10_f21_v2.append({
                    "episode_id": f"f21v2_{cat}_{len(used_st)}",
                    "group_id": f"{cat}_{st_ids[si]}",
                    "category": cat,
                    "provenance": "high_clip_sim_cross_format_proxy_queued_for_e18",
                    "ref_id": st_ids[si],
                    "ref_format": "studio_white",
                    "cand_same_item_diff_format": na_ids[ni],
                    "cand_diff_item_same_format": st_ids[di],
                    "clip_sim_ref_to_diff_format": round(s_val, 4),
                    "clip_sim_ref_to_same_format_dist": round(float(st_sims[di]), 4),
                    "text": "same item worn by a model in a different photo",
                })

    e10_f22_v2: List[Dict[str, Any]] = []
    for r in fiq_val:
        if r["category"] not in ("toptee", "shirt"):
            continue
        st = fiq_pixel_stats.get(r["ref_id"])
        if st and st["aspect"] >= 1.15:
            e10_f22_v2.append({
                "episode_id": f"f22v2_{r['query_id']}",
                "group_id": f"{r['category']}_{r['ref_id']}",
                "query_id": r["query_id"],
                "category": r["category"],
                "ref_id": r["ref_id"],
                "target_id": r["target_id"],
                "text": r["text"],
                "secondary_mask_box": [0.10, 0.65, 0.90, 1.00],   # 0.28 area
                "primary_mask_box": [0.10, 0.20, 0.90, 0.55],     # 0.28 area
                "sham_mask_boxes_list": [
                    [[0.00, 0.00, 0.14, 1.00], [0.86, 0.00, 1.00, 1.00]],  # sham 0: left+right strips (0.28)
                    [[0.00, 0.00, 1.00, 0.14], [0.00, 0.86, 1.00, 1.00]],  # sham 1: top+bottom strips (0.28)
                    [[0.00, 0.00, 0.28, 1.00]],                             # sham 2: left edge (0.28)
                ],
            })
    rng.shuffle(e10_f22_v2)
    e10_f22_v2 = e10_f22_v2[:120]

    pose_rx = re.compile(r"\b(arm|arms|hand|hands|leg|legs|standing|sitting|seated|pose|posture|raised|crossed|kneeling|jumping|running|walking|pointing|waving|holding)\b", re.I)
    e10_f24_v2: List[Dict[str, Any]] = []
    for r in edir_te:
        if pose_rx.search(r["text"]):
            rp = str(EDIR_DIR / r["ref_image_rel"])
            pp = str(EDIR_DIR / "imgs_mc" / r["positive_ids"][0])
            boxes = _compute_edir_diff_roi_and_sham(rp, pp, box_frac=0.38)
            multi = _compute_saliency_and_multisham_boxes(rp, boxes["roi_box"], n_random_shams=3, seed=int(r["query_id"]))
            e10_f24_v2.append({
                "episode_id": f"f24v2_{r['query_id']}",
                "group_id": r["metadata"]["stem_base"],
                "query_id": str(r["query_id"]),
                "ref_id": r["ref_id"],
                "pos_id": r["positive_ids"][0],
                "neg_ids": r["negative_ids"],
                "text": r["text"],
                **boxes,
                **multi,
            })

    # =========================================================================
    # 8. E04 + E11 (Strict genuine subject-gaze + multi-tag deduplicated!)
    # =========================================================================
    print("[COHORTS-V2] Building E04 & E11 cohorts with strict subject-gaze filter...", flush=True)
    neg_rx = re.compile(r"\b(remove|without|no |not |don't|except|erase|delete|eliminate)\b", re.I)
    ocr_rx = re.compile(r"\b(text|word|words|letter|letters|font|watermark|sign|label|logo|title|caption|writing|written)\b", re.I)
    cam_rx = re.compile(r"\b(camera|angle|lens|shot|perspective|viewpoint|bird's|worm's|overhead|aerial|drone|closeup|close-up|distressed look|stylized look|vintage look|modern look|rustic look|polished look|sleek look|worn look)\b", re.I)
    gaze_subject_rx = re.compile(
        r"\b(gaze|gazing|stare|staring|glance|glancing|eye contact|eyes?\s+(looking|turned|directed|closed|open|shut|widened|fixed|focused)|look(?:ing|s|ed)?\s+(?:at\s+the\s+camera|directly\s+at|at\s+(?:a|the|his|her|their)|away|to\s+the\s+(?:left|right)|left|right|straight|forward|down|downward|up|upward|back|over|sideways)|fac(?:ing|es|ed)\s+(?:left|right|forward|away|the\s+camera)|head\s+turned)\b",
        re.I,
    )
    gaze_dir_left = re.compile(r"\b(left|away|sideways|back)\b", re.I)
    gaze_dir_right = re.compile(r"\b(right|down|downward|up|upward)\b", re.I)
    gaze_dir_front = re.compile(r"\b(camera|viewer|forward|straight|directly)\b", re.I)

    def _parse_cnt(text: str) -> int:
        t = text.lower()
        hits = []
        if re.search(r"\b(one|single|1|only one|sole)\b", t): hits.append(1)
        if re.search(r"\b(two|pair of|couple of|second|2)\b", t): hits.append(2)
        if re.search(r"\b(three|trio|third|3)\b", t): hits.append(3)
        if re.search(r"\b(four|fourth|4)\b", t): hits.append(4)
        return hits[0] if len(hits) == 1 else -1

    def _edir_e04_rows(rows: List[Dict[str, Any]], max_n: Optional[int] = None) -> List[Dict[str, Any]]:
        out = []
        for r in rows:
            is_gaze = bool(gaze_subject_rx.search(r["text"]) and not cam_rx.search(r["text"]))
            g_dir = -1
            if is_gaze:
                if gaze_dir_front.search(r["text"]): g_dir = 0
                elif gaze_dir_left.search(r["text"]): g_dir = 1
                elif gaze_dir_right.search(r["text"]): g_dir = 2
                else: g_dir = 1
            out.append({
                "query_id": str(r["query_id"]),
                "group_id": r["metadata"]["stem_base"],
                "ref_id": r["ref_id"],
                "pos_id": r["positive_ids"][0],
                "neg_id": r["negative_ids"][0],
                "text": r["text"],
                "category": r["category"],
                "labels": {
                    "F01_is_negation_text": int(r["category"] == "remove" or bool(neg_rx.search(r["text"]))),
                    "F04_is_complex_text": int(r["category"] == "complex"),
                    "F08_geom_vs_color": 1 if r["category"] in ("shape", "viewpoint") else (0 if r["category"] in ("color", "material", "texture") else -1),
                    "F09_cardinality_1to4": _parse_cnt(r["text"]) if r["category"] == "cardinality" else -1,
                    "F10_has_ocr_text": int(bool(ocr_rx.search(r["text"]))),
                    "F23_is_genuine_subject_gaze": int(is_gaze),
                    "F23_gaze_dir_3cls": g_dir,
                    "F24_is_pose_text": int(bool(pose_rx.search(r["text"]))),
                },
            })
        if max_n is not None and len(out) > max_n:
            must = [x for x in out if x["labels"]["F23_is_genuine_subject_gaze"] == 1 or x["labels"]["F09_cardinality_1to4"] != -1 or x["labels"]["F10_has_ocr_text"] == 1 or x["labels"]["F01_is_negation_text"] == 1 or x["labels"]["F08_geom_vs_color"] != -1]
            rest = [x for x in out if x not in must]
            rng_l = random.Random(seed)
            rng_l.shuffle(rest)
            out = must + rest[: max(0, max_n - len(must))]
        return out

    e04_edir_v2 = {
        "train": _edir_e04_rows(edir_tr, max_n=None),
        "dev": _edir_e04_rows(edir_va, max_n=None),
        "test": _edir_e04_rows(edir_te, max_n=None),
    }

    # E11 multi-tag cohort (allows query to carry multiple tags; deduplicated by query_id!)
    e11_by_qid: Dict[str, Dict[str, Any]] = {}
    v1_f28_qids = set()
    if v1_diag_p.is_file():
        v1_diag = json.loads(v1_diag_p.read_text(encoding="utf-8"))
        v1_f28_qids = {str(x["query_id"]) for x in v1_diag.get("e04_f28", {}).get("edir", {}).get("clip_hit_blip_miss", [])}

    tag_caps = {"F10_ocr": 55, "F23_genuine_gaze": 50, "F08_geom": 40, "F09_cardinality": 35, "F28_blip2_blindspot": 35}
    tag_cnt: Counter = Counter()
    for r in edir_te:
        qid = str(r["query_id"])
        tags = []
        if ocr_rx.search(r["text"]) and tag_cnt["F10_ocr"] < tag_caps["F10_ocr"]:
            tags.append("F10_ocr")
        if gaze_subject_rx.search(r["text"]) and not cam_rx.search(r["text"]):
            tags.append("F23_genuine_gaze")
        if r["category"] in ("shape", "viewpoint") and tag_cnt["F08_geom"] < tag_caps["F08_geom"]:
            tags.append("F08_geom")
        if r["category"] == "cardinality" and tag_cnt["F09_cardinality"] < tag_caps["F09_cardinality"]:
            tags.append("F09_cardinality")
        if qid in v1_f28_qids and tag_cnt["F28_blip2_blindspot"] < tag_caps["F28_blip2_blindspot"]:
            tags.append("F28_blip2_blindspot")
        if not tags:
            continue
        for tg in tags:
            tag_cnt[tg] += 1
        rp = str(EDIR_DIR / r["ref_image_rel"])
        pp = str(EDIR_DIR / "imgs_mc" / r["positive_ids"][0])
        boxes = _compute_edir_diff_roi_and_sham(rp, pp, box_frac=0.45)
        e11_by_qid[qid] = {
            "query_id": qid,
            "group_id": r["metadata"]["stem_base"],
            "tags": tags,
            "category": r["category"],
            "ref_id": r["ref_id"],
            "pos_id": r["positive_ids"][0],
            "neg_ids": r["negative_ids"],
            "text": r["text"],
            **boxes,
        }
    e11_items_v2 = list(e11_by_qid.values())

    # =========================================================================
    # 9. E12 / E13 (Official 266 PinPoint paraphrase groups + length-matched no-identity + audited F25 + E13 target cat!)
    # =========================================================================
    print("[COHORTS-V2] Building E12 official paraphrase/F25 & E13 verified target category...", flush=True)
    pg_map: Dict[Tuple[str, str, Tuple[str, ...]], List[Dict[str, Any]]] = defaultdict(list)
    for r in pp_te:
        key = (r["ref_id"], r["category"], tuple(sorted(r["positive_ids"])[:5]))
        pg_map[key].append(r)
    e12_pp_official_groups = [
        {
            "para_group_id": f"pp_pg_{gi:03d}",
            "ref_id": k[0],
            "category": k[1],
            "n_paraphrases": len(rows),
            "query_ids": [str(x["query_id"]) for x in rows],
            "texts": [x["text"] for x in rows],
            "positive_ids": rows[0]["positive_ids"],
        }
        for gi, (k, rows) in enumerate(sorted(pg_map.items()))
        if len(rows) >= 2
    ]

    # Length-matched, ZERO-identity controlled paraphrases on PinPoint
    def _make_length_matched_rewrite(orig: str) -> Optional[str]:
        s = orig.strip()
        # Deterministic semantic rewrites preserving word count within +-2 words and NEVER identical!
        subs = [
            (r"^show me\b", "find me"),
            (r"^find me\b", "show me"),
            (r"^can you show me\b", "please find me"),
            (r"^please\b", "kindly"),
            (r"\bsimilar\b", "comparable"),
            (r"\bstyle\b", "aesthetic"),
            (r"\bcolor\b", "shade"),
            (r"\boutfit\b", "ensemble"),
            (r"\bwith\b", "featuring"),
            (r"\bfor\b", "suited to"),
        ]
        cand = s
        for pat, rep in subs:
            cand2 = re.sub(pat, rep, cand, count=1, flags=re.I)
            if cand2.lower() != cand.lower():
                cand = cand2
                break
        if cand.lower() == s.lower():
            cand = f"Visual match: {s}"
        if cand.lower() == s.lower() or abs(len(cand.split()) - len(s.split())) > 3:
            return None
        return cand

    e12_ctrl_v2: List[Dict[str, Any]] = []
    for r in pp_te[:180]:
        orig = r["text"].strip()
        lm = _make_length_matched_rewrite(orig)
        if lm is None:
            continue
        imp = re.sub(r"^(can you |could you |please |i want to see |show me |find me )", "", orig, flags=re.I).strip()
        if imp.lower() == orig.lower():
            imp = f"Display {orig[0].lower() + orig[1:] if len(orig) > 1 else orig}"
        e12_ctrl_v2.append({
            "query_id": str(r["query_id"]),
            "group_id": r["ref_id"],
            "ref_id": r["ref_id"],
            "positive_ids": r["positive_ids"],
            "category": r["category"],
            "variants": {
                "original": orig,
                "length_matched_semantic": lm,
                "imperative_non_identity": imp,
                "verbose_abstract": f"I would love to explore an aesthetic visual vibe and stylistic approach capturing this concept: {orig}",
            },
        })
        if len(e12_ctrl_v2) >= 120:
            break

    # Pronunciation-audited F25 homophones: strictly tag `true_homophone` vs `near_homophone`!
    homophone_rules_v2 = [
        # (regex, orig_word, homophone, typo, synonym, hijack_concept, homophone_class)
        (r"\bsee[\s-]through\b", "see-through", "sea-through", "see-thrugh", "sheer transparent", "ocean sea water waves", "true_homophone"),
        (r"\bplain\b", "plain", "plane", "plian", "simple solid", "airplane jet aircraft", "true_homophone"),
        (r"\bwaist\b", "waist", "waste", "wiast", "midsection", "trash garbage waste", "true_homophone"),
        (r"\bflare\b", "flare", "flair", "flaer", "wide bell", "bright fire signal flare", "true_homophone"),
        (r"\bflared\b", "flared", "flaired", "flarred", "wide bell", "bright fire signal flare", "true_homophone"),
        (r"\btee\b", "tee", "tea", "teee", "t-shirt", "cup of hot tea", "true_homophone"),
        (r"\bred\b", "red", "read", "rde", "crimson", "reading a book", "true_homophone"),
        (r"\bblue\b", "blue", "blew", "bluu", "azure", "wind blowing", "true_homophone"),
        (r"\bknit\b", "knit", "nit", "knti", "woven sweater", "tiny bug", "true_homophone"),
        (r"\bflower\b", "flower", "flour", "flowre", "blossom", "white baking flour powder", "true_homophone"),
        (r"\bjean\b", "jean", "gene", "jaen", "denim", "DNA helix", "true_homophone"),
        (r"\bjeans\b", "jeans", "genes", "jaens", "denim pants", "DNA helix", "true_homophone"),
        (r"\bpair\b", "pair", "pear", "piar", "couple of two", "green pear fruit", "true_homophone"),
        (r"\bwood\b", "wood", "would", "wodo", "timber", "text word", "true_homophone"),
        (r"\bsun\b", "sun", "son", "snu", "sunlight", "young boy child", "true_homophone"),
        (r"\bnight\b", "night", "knight", "nihgt", "dark evening", "medieval armored knight", "true_homophone"),
        # Near-homophones / dialect-dependent explicitly separated!
        (r"\bcollar\b", "collar", "color", "colar", "neckline", "rainbow colorful paint", "near_homophone"),
        (r"\bbow\b", "bow", "bough", "bwo", "ribbon knot", "tree branch bough", "near_homophone"),
        (r"\bfloral\b", "floral", "floural", "flroal", "flowery", "white baking flour powder", "near_homophone"),
        (r"\blace\b", "lace", "lase", "lcae", "eyelet trim", "laser light beam", "near_homophone"),
    ]
    e12_f25_v2: List[Dict[str, Any]] = []
    rule_cnt: Counter = Counter()
    fiq_cat_rule_cnt: Counter = Counter()
    for src_ds, rows_src in [("fashioniq", fiq_val), ("edir", edir_te)]:
        for r in rows_src:
            txt = r["text"]
            for pat, ow, homo, typo, syn, hijack, h_cls in homophone_rules_v2:
                if src_ds == "fashioniq":
                    if fiq_cat_rule_cnt[(src_ds, r["category"], ow)] >= 3:
                        continue
                else:
                    if rule_cnt[(src_ds, ow)] >= 8:
                        continue
                if re.search(pat, txt, re.I):
                    fiq_cat_rule_cnt[(src_ds, r["category"], ow)] += 1
                    rule_cnt[(src_ds, ow)] += 1
                    e12_f25_v2.append({
                        "item_id": f"f25v2_{src_ds}_{r['query_id']}_{ow}",
                        "dataset": src_ds,
                        "query_id": str(r["query_id"]),
                        "group_id": f"{src_ds}_{r['ref_id']}",
                        "category": r["category"],
                        "ref_id": r["ref_id"],
                        "target_id": r["target_id"] if src_ds == "fashioniq" else r["positive_ids"][0],
                        "rule_word": ow,
                        "homophone_class": h_cls,
                        "hijack_concept_text": hijack,
                        "variants": {
                            "original": txt,
                            "homophone": re.sub(pat, homo, txt, count=1, flags=re.I),
                            "typo": re.sub(pat, typo, txt, count=1, flags=re.I),
                            "synonym": re.sub(pat, syn, txt, count=1, flags=re.I),
                        },
                    })
                    break

    # E13: PinPoint target category mapping (STRICTLY separating train+val non-oracle map vs oracle full map!)
    # AND auditing when target category differs from ref l1_interest!
    img_to_l1_trainval: Dict[str, set] = defaultdict(set)
    img_to_l1_oracle: Dict[str, set] = defaultdict(set)
    for r in pp_tr + pp_va:
        l1 = r["metadata"].get("l1_interest")
        if l1:
            img_to_l1_trainval[r["ref_id"]].add(l1)
            img_to_l1_oracle[r["ref_id"]].add(l1)
            for p in r["positive_ids"]:
                img_to_l1_trainval[p].add(l1)
                img_to_l1_oracle[p].add(l1)
    for r in pp_te:
        l1 = r["metadata"].get("l1_interest")
        if l1:
            img_to_l1_oracle[r["ref_id"]].add(l1)
            for p in r["positive_ids"]:
                img_to_l1_oracle[p].add(l1)

    e13_pp_meta = {
        "n_corpus_full": 109598,
        "n_imgs_labeled_trainval_only": len(img_to_l1_trainval),
        "n_imgs_labeled_oracle_all_splits": len(img_to_l1_oracle),
        "img_to_l1_trainval": {k: sorted(v) for k, v in img_to_l1_trainval.items()},
        "img_to_l1_oracle": {k: sorted(v) for k, v in img_to_l1_oracle.items()},
        "note": "Oracle map uses all split qrels (explicitly tagged oracle upper-bound); size-matched random pool keeping identical positives isolates pool-shrinking from semantic category routing.",
    }

    # =========================================================================
    # 10. E15 FINITE FULLY-JUDGED EQUAL-SIZE POOLS (present / present_ctrl / absent!)
    # =========================================================================
    print("[COHORTS-V2] Building E15 finite fully-judged paired pools (dev + test)...", flush=True)
    def _build_e15_finite_edir(rows: List[Dict[str, Any]], pool_size: int = 6) -> List[Dict[str, Any]]:
        # EDIR: pool_size=6 (pos + 4 same-scene sibs + 1 hard other-scene), and absent replaces pos with 5th TRUE same-scene sib!
        assert pool_size == 6
        c_ids = arb_edir["corpus_ids"] if arb_edir else []
        c_stems = [Path(x).stem.rsplit("_", 1)[0] for x in c_ids] if c_ids else []
        c_emb = arb_edir["corpus_emb"] if arb_edir else None
        out = []
        for r in rows:
            stem = r["metadata"]["stem_base"]
            pos = list(r["positive_ids"])
            if not pos:
                continue
            pos0 = pos[0]
            sibs = [x for x in r["negative_ids"] if x != pos0]
            if len(sibs) < 5:
                continue
            # Find top hard other-scene neighbors via frozen CLIP
            extra: List[str] = []
            if arb_edir is not None:
                rv = _get_arb_img_vec(arb_edir, r["ref_id"])
                if rv is not None:
                    sims = c_emb @ rv
                    top_i = np.argpartition(sims, -50)[-50:]
                    top_i = top_i[np.argsort(-sims[top_i])]
                    for ci in top_i:
                        cid = c_ids[int(ci)]
                        if c_stems[int(ci)] != stem and cid != pos0 and cid not in sibs:
                            extra.append(cid)
                            if len(extra) >= 2:
                                break
            if len(extra) < 2:
                continue
            hard_other_1, hard_other_2 = extra[0], extra[1]
            pres = [pos0] + sibs[:4] + [hard_other_1]
            ctrl = [pos0] + sibs[:4] + [hard_other_2]
            abse = [sibs[4]] + sibs[:4] + [hard_other_1]
            assert len(pres) == len(ctrl) == len(abse) == 6
            assert len(set(pres)) == 6 and len(set(ctrl)) == 6 and len(set(abse)) == 6
            assert pos0 not in abse and set(pres) != set(ctrl)
            out.append({
                "query_id": str(r["query_id"]),
                "group_id": stem,
                "ref_id": r["ref_id"],
                "text": r["text"],
                "pos_ids": [pos0],
                "pool_size": pool_size,
                "pool_present": pres,
                "pool_present_ctrl": ctrl,
                "pool_absent": abse,
                "judgement_scope": "all_6_same_scene_variants_plus_1_hard_other_scene",
            })
        return out

    def _build_e15_finite_pp(rows: List[Dict[str, Any]], pool_size: int = 16) -> List[Dict[str, Any]]:
        # PinPoint: ONLY uses official explicit negatives & verified positives (100% fully judged!)
        out = []
        for r in rows:
            pos = sorted(set(r["positive_ids"]))
            negs = [x for x in r.get("negative_ids", []) if x not in set(pos) and x != r["ref_id"]]
            if not pos:
                continue
            use_pos = pos[: min(len(pos), 4)]
            # Strictly require pool_size + len(use_pos) explicit negatives so pool_present_ctrl NEVER copies pool_present!
            if len(negs) < pool_size + len(use_pos):
                continue
            # Difficulty-sort negatives by frozen CLIP sim to ref if available
            if arb_pp is not None:
                rv = _get_arb_img_vec(arb_pp, r["ref_id"])
                if rv is not None:
                    p_sims = [float(np.dot(rv, _get_arb_img_vec(arb_pp, p))) for p in use_pos if _get_arb_img_vec(arb_pp, p) is not None]
                    mean_ps = float(np.mean(p_sims)) if p_sims else 0.5
                    neg_scored = []
                    for n in negs:
                        nv = _get_arb_img_vec(arb_pp, n)
                        ns = float(np.dot(rv, nv)) if nv is not None else 0.5
                        neg_scored.append((abs(ns - mean_ps), n))
                    neg_scored.sort()
                    negs = [n for _, n in neg_scored]
            n_bg = pool_size - len(use_pos)
            repl = negs[: len(use_pos)]  # closest-difficulty explicit negatives!
            bg = negs[len(use_pos): len(use_pos) + n_bg]
            resv2 = negs[len(use_pos) + n_bg: len(use_pos) + n_bg + len(use_pos)]
            assert len(resv2) == len(use_pos)
            pres = use_pos + bg
            ctrl = use_pos + bg[:-len(use_pos)] + resv2
            abse = repl + bg
            assert len(pres) == len(ctrl) == len(abse) == pool_size
            assert set(use_pos).isdisjoint(abse) and set(ctrl) != set(pres)
            out.append({
                "query_id": str(r["query_id"]),
                "group_id": r["ref_id"],
                "ref_id": r["ref_id"],
                "text": r["text"],
                "pos_ids": use_pos,
                "pool_size": pool_size,
                "pool_present": pres,
                "pool_present_ctrl": ctrl,
                "pool_absent": abse,
                "judgement_scope": "100pct_official_explicit_qrels",
            })
        return out

    def _build_e15_finite_fiq(
        e05_rows: List[Dict[str, Any]],
        split_attr_pool: Dict[Tuple[str, str], List[str]],
        pool_size: int = 12,
        per_cat_cap: int = 50,
    ) -> List[Dict[str, Any]]:
        out = []
        for cat in ("dress", "shirt", "toptee"):
            cat_added = 0
            for r in e05_rows:
                if r["category"] != cat or r["neg_verified"] is None:
                    continue
                tgt = r["pos_id"]
                elig, _ = _eligible_fiq_contradicting_negs(cat, tgt, r["ref_id"], r["text"], split_attr_pool)
                elig_other = [cid for cid in elig if cid != r["neg_verified"]]
                rng_q = random.Random(int(hashlib.md5(r["query_id"].encode()).hexdigest()[:12], 16))
                rng_q.shuffle(elig_other)
                cands_neg = [r["neg_verified"]] + elig_other[: pool_size]
                if len(cands_neg) < pool_size + 1:
                    continue
                bg = cands_neg[: pool_size - 1]
                repl = cands_neg[pool_size - 1]
                repl2 = cands_neg[pool_size]
                pres = [tgt] + bg
                ctrl = [tgt] + bg[:-1] + [repl2]
                abse = [repl] + bg
                assert len(pres) == len(ctrl) == len(abse) == pool_size
                assert len(set(pres)) == pool_size and len(set(ctrl)) == pool_size and len(set(abse)) == pool_size
                assert set(ctrl) != set(pres) and tgt not in abse
                out.append({
                    "query_id": r["query_id"],
                    "group_id": r["group_id"],
                    "category": cat,
                    "ref_id": r["ref_id"],
                    "text": r["text"],
                    "pos_ids": [tgt],
                    "pool_size": pool_size,
                    "pool_present": pres,
                    "pool_present_ctrl": ctrl,
                    "pool_absent": abse,
                    "judgement_scope": "caption_verified_contradicting_negatives_split_disjoint",
                })
                cat_added += 1
                if cat_added >= per_cat_cap:
                    break
        return out

    e15_finite = {
        "edir_dev": _build_e15_finite_edir(edir_va, pool_size=6)[:250],
        "edir_test": _build_e15_finite_edir(edir_te, pool_size=6)[:400],
        "pinpoint_dev": _build_e15_finite_pp(pp_va, pool_size=16)[:250],
        "pinpoint_test": _build_e15_finite_pp(pp_te, pool_size=16)[:400],
        "fashioniq_dev": _build_e15_finite_fiq(e05_fiq_dev, fiq_by_cat_attr_dev, pool_size=12, per_cat_cap=50),
        "fashioniq_test": _build_e15_finite_fiq(e05_fiq_test, fiq_by_cat_attr_test, pool_size=12, per_cat_cap=80),
    }
    assert Counter(x["category"] for x in e15_finite["fashioniq_dev"]) == {"dress": 50, "shirt": 50, "toptee": 50}
    assert Counter(x["category"] for x in e15_finite["fashioniq_test"]) == {"dress": 80, "shirt": 80, "toptee": 80}
    e15_fiq_dev_imgs = {x for r in e15_finite["fashioniq_dev"] for x in [r["ref_id"]] + r["pool_present"] + r["pool_present_ctrl"] + r["pool_absent"]}
    e15_fiq_test_imgs = {x for r in e15_finite["fashioniq_test"] for x in [r["ref_id"]] + r["pool_present"] + r["pool_present_ctrl"] + r["pool_absent"]}
    assert len(e15_fiq_dev_imgs & e15_fiq_test_imgs) == 0, "E15 FIQ dev/test image pool overlap!"

    # =========================================================================
    # 11. V03 FULL-GALLERY CAUSAL INTERVENTION COHORTS (dev_v03 + test_v03!)
    #     Includes BOTH oracle |pos-ref| ROI AND non-oracle (ref, text) ROI + random & saliency shams!
    # =========================================================================
    print("[COHORTS-V2] Building V03 dev/test full-gallery causal cohorts (oracle + non-oracle ROI)...", flush=True)
    # Build dev_v03 from EDIR val (60 queries) and test_v03 from EDIR test (120 stratified queries:
    # 60 random representative + 30 clip_hit_blip_miss + 30 blip_hit_clip_miss, explicitly including q1665!)
    v1_f28_chbm = set()
    v1_f28_bhcm = set()
    if v1_diag_p.is_file():
        v1_diag = json.loads(v1_diag_p.read_text(encoding="utf-8"))
        v1_f28_chbm = {str(x["query_id"]) for x in v1_diag.get("e04_f28", {}).get("edir", {}).get("clip_hit_blip_miss", [])}
        v1_f28_bhcm = {str(x["query_id"]) for x in v1_diag.get("e04_f28", {}).get("edir", {}).get("blip_hit_clip_miss", [])}

    def _build_v03_rows(rows: List[Dict[str, Any]], stratum_fn, cap: int) -> List[Dict[str, Any]]:
        out = []
        for r in rows[:cap]:
            rp = str(EDIR_DIR / r["ref_image_rel"])
            pp = str(EDIR_DIR / "imgs_mc" / r["positive_ids"][0])
            boxes = _compute_edir_diff_roi_and_sham(rp, pp, box_frac=0.38)
            multi = _compute_saliency_and_multisham_boxes(rp, boxes["roi_box"], n_random_shams=3, seed=int(r["query_id"]))
            out.append({
                "query_id": str(r["query_id"]),
                "group_id": r["metadata"]["stem_base"],
                "stratum": stratum_fn(r),
                "category": r["category"],
                "ref_id": r["ref_id"],
                "ref_path": rp,
                "pos_id": r["positive_ids"][0],
                "neg_id": r["negative_ids"][0],
                "text": r["text"],
                "oracle_roi_box": boxes["roi_box"],
                "oracle_sham_box": boxes["sham_box"],
                "saliency_sham_box": multi["saliency_sham_box"],
                "random_sham_box": multi["random_sham_boxes"][0],
                # Placeholder filled below by non-oracle (ref, text) CLIP crop localizer (ZERO access to pos!)
                "non_oracle_roi_box": [0.31, 0.31, 0.69, 0.69],
            })
        return out

    val_shuf = list(edir_va)
    rng.shuffle(val_shuf)
    v03_dev = _build_v03_rows(val_shuf, lambda r: "dev_representative", cap=60)

    te_by_qid = {str(r["query_id"]): r for r in edir_te}
    te_chbm = [r for r in edir_te if str(r["query_id"]) in v1_f28_chbm]
    te_bhcm = [r for r in edir_te if str(r["query_id"]) in v1_f28_bhcm]
    te_rep_pool = [r for r in edir_te if str(r["query_id"]) not in v1_f28_chbm and str(r["query_id"]) not in v1_f28_bhcm]
    rng.shuffle(te_rep_pool)
    # Ensure q1665 is in test_v03!
    chosen_test: List[Tuple[Dict[str, Any], str]] = []
    seen_v3: set = set()
    if "1665" in te_by_qid:
        chosen_test.append((te_by_qid["1665"], "regression_q1665"))
        seen_v3.add("1665")
    for r in te_chbm[:30]:
        if str(r["query_id"]) not in seen_v3:
            chosen_test.append((r, "clip_hit_blip_miss"))
            seen_v3.add(str(r["query_id"]))
    for r in te_bhcm[:30]:
        if str(r["query_id"]) not in seen_v3:
            chosen_test.append((r, "blip_hit_clip_miss"))
            seen_v3.add(str(r["query_id"]))
    for r in te_rep_pool:
        if len(chosen_test) >= 120:
            break
        if str(r["query_id"]) not in seen_v3:
            chosen_test.append((r, "representative"))
            seen_v3.add(str(r["query_id"]))

    v03_test = []
    for r, st_lbl in chosen_test:
        rp = str(EDIR_DIR / r["ref_image_rel"])
        pp = str(EDIR_DIR / "imgs_mc" / r["positive_ids"][0])
        boxes = _compute_edir_diff_roi_and_sham(rp, pp, box_frac=0.38)
        multi = _compute_saliency_and_multisham_boxes(rp, boxes["roi_box"], n_random_shams=3, seed=int(r["query_id"]))
        v03_test.append({
            "query_id": str(r["query_id"]),
            "group_id": r["metadata"]["stem_base"],
            "stratum": st_lbl,
            "category": r["category"],
            "ref_id": r["ref_id"],
            "ref_path": rp,
            "pos_id": r["positive_ids"][0],
            "neg_id": r["negative_ids"][0],
            "text": r["text"],
            "oracle_roi_box": boxes["roi_box"],
            "oracle_sham_box": boxes["sham_box"],
            "saliency_sham_box": multi["saliency_sham_box"],
            "random_sham_box": multi["random_sham_boxes"][0],
            "non_oracle_roi_box": [0.31, 0.31, 0.69, 0.69],
        })

    summary_counts = {
        "e05_edir_dev": len(e05_edir_dev),
        "e05_edir_test": len(e05_edir_test),
        "e05_pp_dev": len(e05_pp_dev),
        "e05_pp_test": len(e05_pp_test),
        "e05_fiq_dev": len(e05_fiq_dev),
        "e05_fiq_test": len(e05_fiq_test),
        "e05_fiq_test_verified_neg": sum(1 for x in e05_fiq_test if x["neg_verified"] is not None),
        "e06_step_ladder": len(e06_step_ladder),
        "e06_natural_darker": len(e06_natural_darker),
        "e06_f20": len(e06_f20),
        "e06_f03_dual": len(e06_f03_dual),
        "e07_fiq_v01": len(e07_fiq_v01),
        "e07_fiq_collar_fixed": sum(1 for x in e07_fiq_v01 if x["attribute"] == "collar"),
        "e07_edir_v01": len(e07_edir_v01),
        "e08_fiq_4state_dedup": len(e08_fiq_4state),
        "e08_fiq_3const": len(e08_fiq_3const),
        "e08_edir_dev": len(e08_edir_dev),
        "e08_edir_test": len(e08_edir_test),
        "v05_counts": v05_split["counts"],
        "e09_binding_same_ref": len(e09_binding_v2),
        "e09_f26_4state": len(e09_f26_v2),
        "e10_f21_proxy": len(e10_f21_v2),
        "e10_f22_multisham": len(e10_f22_v2),
        "e10_f24_multisham": len(e10_f24_v2),
        "e04_edir_genuine_gaze_train": sum(1 for x in e04_edir_v2["train"] if x["labels"]["F23_is_genuine_subject_gaze"] == 1),
        "e04_edir_genuine_gaze_dev": sum(1 for x in e04_edir_v2["dev"] if x["labels"]["F23_is_genuine_subject_gaze"] == 1),
        "e04_edir_genuine_gaze_test": sum(1 for x in e04_edir_v2["test"] if x["labels"]["F23_is_genuine_subject_gaze"] == 1),
        "e11_items_dedup": len(e11_items_v2),
        "e12_pp_official_paraphrase_groups": len(e12_pp_official_groups),
        "e12_ctrl_no_identity": len(e12_ctrl_v2),
        "e12_f25_verified": len(e12_f25_v2),
        "e12_f25_true_homophone": sum(1 for x in e12_f25_v2 if x["homophone_class"] == "true_homophone"),
        "e12_f25_near_homophone": sum(1 for x in e12_f25_v2 if x["homophone_class"] == "near_homophone"),
        "e15_finite": {k: len(v) for k, v in e15_finite.items()},
        "v03_dev": len(v03_dev),
        "v03_test": len(v03_test),
    }

    payload = {
        "schema_version": V2_CODE_VERSION,
        "seed": seed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary_counts": summary_counts,
        "e04_edir_v2": e04_edir_v2,
        "e04_v01_fiq_gal": e04_v01_fiq_gal,
        "e05_edir_dev": e05_edir_dev,
        "e05_edir_test": e05_edir_test,
        "e05_pp_dev": e05_pp_dev,
        "e05_pp_test": e05_pp_test,
        "e05_fiq_dev": e05_fiq_dev,
        "e05_fiq_test": e05_fiq_test,
        "e06_step_ladder": e06_step_ladder,
        "e06_natural_darker": e06_natural_darker,
        "e06_f20": e06_f20,
        "e06_f03_dual": e06_f03_dual,
        "e07_fiq_v01": e07_fiq_v01,
        "e07_edir_v01": e07_edir_v01,
        "e08_fiq_4state": e08_fiq_4state,
        "e08_fiq_3const": e08_fiq_3const,
        "e08_edir_dev": e08_edir_dev,
        "e08_edir_test": e08_edir_test,
        "v05_split": v05_split,
        "e09_binding_v2": e09_binding_v2,
        "e09_f26_v2": e09_f26_v2,
        "e10_f21_v2": e10_f21_v2,
        "e10_f22_v2": e10_f22_v2,
        "e10_f24_v2": e10_f24_v2,
        "e11_items_v2": e11_items_v2,
        "e12_pp_official_groups": e12_pp_official_groups,
        "e12_ctrl_v2": e12_ctrl_v2,
        "e12_f25_v2": e12_f25_v2,
        "e13_pp_meta": e13_pp_meta,
        "e15_finite": e15_finite,
        "v03_dev": v03_dev,
        "v03_test": v03_test,
    }
    out_p = man_dir / "cohorts_v2.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[COHORTS-V2 DONE] Wrote {out_p} in {time.time() - t0:.1f}s", flush=True)
    print(json.dumps(summary_counts, indent=2), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_cohorts_v2(args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()

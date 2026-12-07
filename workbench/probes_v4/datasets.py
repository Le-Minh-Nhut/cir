"""Deterministic dataset and cohort loading helpers for CIR One-Run v4."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from workbench.probes_v4 import (
    EDIR_DIR,
    EDIR_SPLIT,
    FIQ_DIR,
    PP_DIR,
    PP_SPLIT,
    V2_ROOT,
    read_json,
    read_jsonl,
)


def fiq_image_path(img_id: str) -> str:
    """Resolve FashionIQ image path checking .png and .jpg."""
    p_png = FIQ_DIR / "images" / f"{img_id}.png"
    if p_png.is_file():
        return str(p_png)
    p_jpg = FIQ_DIR / "images" / f"{img_id}.jpg"
    return str(p_jpg)


def load_edir_bundle() -> Dict[str, Any]:
    """Load EDIR 70/10/20 splits and corpus path lookup."""
    corpus_full = read_jsonl(EDIR_SPLIT / "corpus_full.jsonl")
    c_ids = [str(r["image_id"]) for r in corpus_full]
    c_map = {str(r["image_id"]): str(EDIR_DIR / r["image_rel"]) for r in corpus_full}
    return {
        "train": read_jsonl(EDIR_SPLIT / "train.jsonl"),
        "val": read_jsonl(EDIR_SPLIT / "val.jsonl"),
        "test": read_jsonl(EDIR_SPLIT / "test.jsonl"),
        "corpus_ids": c_ids,
        "corpus_paths": [c_map[i] for i in c_ids],
        "img_path_map": c_map,
        "corpus_train_ids": [str(r["image_id"]) for r in read_jsonl(EDIR_SPLIT / "corpus_train.jsonl")],
        "corpus_val_ids": [str(r["image_id"]) for r in read_jsonl(EDIR_SPLIT / "corpus_val.jsonl")],
        "corpus_test_ids": [str(r["image_id"]) for r in read_jsonl(EDIR_SPLIT / "corpus_test.jsonl")],
    }


def load_pinpoint_bundle() -> Dict[str, Any]:
    """Load PinPoint 70/10/20 splits and corpus path lookup."""
    corpus_full = read_jsonl(PP_SPLIT / "corpus_full.jsonl")
    c_ids = [str(r["image_id"]) for r in corpus_full]
    c_map = {str(r["image_id"]): str(PP_DIR / r["image_rel"]) for r in corpus_full}
    return {
        "train": read_jsonl(PP_SPLIT / "train.jsonl"),
        "val": read_jsonl(PP_SPLIT / "val.jsonl"),
        "test": read_jsonl(PP_SPLIT / "test.jsonl"),
        "corpus_ids": c_ids,
        "corpus_paths": [c_map[i] for i in c_ids],
        "img_path_map": c_map,
        "corpus_train_ids": [str(r["image_id"]) for r in read_jsonl(PP_SPLIT / "corpus_train.jsonl")],
        "corpus_val_ids": [str(r["image_id"]) for r in read_jsonl(PP_SPLIT / "corpus_val.jsonl")],
        "corpus_test_ids": [str(r["image_id"]) for r in read_jsonl(PP_SPLIT / "corpus_test.jsonl")],
    }


def load_cohorts_v2() -> Dict[str, Any]:
    """Load frozen v2 cohorts manifest read-only."""
    return read_json(V2_ROOT / "manifest/cohorts_v2.json")


__all__ = [
    "fiq_image_path",
    "load_edir_bundle",
    "load_pinpoint_bundle",
    "load_cohorts_v2",
]

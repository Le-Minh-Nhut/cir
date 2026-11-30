#!/usr/bin/env python3
"""Single-pass per-environment v2 GPU diagnostic worker (All 16 CIR models x 3 datasets).

Runs ONE isolated model per subprocess inside that model's exact pinned virtualenv + PYTHONPATH
and exact per-category checkpoints for `limn`/`clvcnet` on FashionIQ (eliminating cross-model
module collisions such as `sys.modules['lavis']` and cross-model ViT state leaks).

Completion stamp `DONE_V2.json` hashes code version, code SHA, checkpoint SHA, cohort SHA,
protocol, and exact `suites_run`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_BY_KEY, resolve_checkpoint_for  # noqa: E402
from workbench.probes.model_adapter import ModelHandle  # noqa: E402
from workbench.probes.worker_eval import _load_dataset_spec  # noqa: E402
from workbench.probes_v2 import V2_CODE_VERSION, V2_PROBE_ROOT  # noqa: E402
from workbench.probes_v2.suites_core_v2 import (  # noqa: E402
    run_e01_v2,
    run_e03_v2,
    run_e05_v2,
    run_e08_v04_v2,
    run_parity_v2,
    run_v03_full_gallery_causal,
)
from workbench.probes_v2.suites_extra_v2 import (  # noqa: E402
    run_e06_v2,
    run_e07_v01_v2,
    run_e09_v02_v2,
    run_e10_v2,
    run_e11_v2,
    run_e12_v2,
    run_e13_v2,
    run_e14_v2,
    run_e15_v2,
)


def _write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _write_jsonl(p: Path, rows: List[Dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def _cohort_sha(coh_path: Path) -> str:
    return hashlib.sha256(coh_path.read_bytes()).hexdigest()[:16]


def _compute_code_sha() -> str:
    h = hashlib.sha256()
    files = sorted((REPO_ROOT / "workbench/probes_v2").glob("*.py")) + [
        REPO_ROOT / "workbench/probes/model_adapter.py",
        REPO_ROOT / "workbench/probes/worker_eval.py",
        REPO_ROOT / "workbench/probes/stats_utils.py",
        REPO_ROOT / "workbench/probes/cohort.py",
    ]
    for fp in files:
        if fp.is_file():
            h.update(str(fp.relative_to(REPO_ROOT)).encode("utf-8"))
            h.update(b"\0")
            h.update(fp.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:16]


def _compute_ckpt_sha(ckpt_info: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    ckpts = sorted(str(p) for p in ckpt_info.get("ckpts", []))
    chunk = 2 * 1024 * 1024
    for p_str in ckpts:
        p = Path(p_str)
        h.update(p_str.encode("utf-8"))
        h.update(b"\0")
        if p.is_file():
            sz = p.stat().st_size
            h.update(str(sz).encode("utf-8"))
            with p.open("rb") as f:
                h.update(f.read(min(sz, chunk)))
                if sz > chunk:
                    f.seek(max(0, sz - chunk))
                    h.update(f.read(chunk))
        else:
            h.update(b"MISSING")
        h.update(b"\0")
    return h.hexdigest()[:16]


ALL_SUITES_BY_DS = {
    "edir": {"E05", "V03", "E08", "E01", "E03", "E07", "E10", "E11", "E12", "E14", "E15", "E04"},
    "fashioniq": {"E05", "E08", "E01", "E03", "E06", "E07", "E09", "E10", "E12", "E13", "E14", "E15", "E04"},
    "pinpoint": {"E05", "E01", "E03", "E07", "E09", "E12", "E13", "E14", "E15"},
}
ALL_SUITES_PERCAT_FIQ = {"E05", "E08", "E01", "E03", "E06", "E07", "E09", "E10", "E12", "E14", "E15", "E04"}


def _extract_e04_v2(
    handle: ModelHandle,
    dataset: str,
    coh: Dict[str, Any],
    out_dir: Path,
    bs: int = 48,
    num_workers: int = 6,
) -> Dict[str, Any]:
    """Extract train, dev, AND test layer representations for dev-locked E04 linear probing!"""
    t0 = time.time()
    e04_dir = out_dir / "e04_reps"
    e04_dir.mkdir(parents=True, exist_ok=True)
    ed_mc = Path("/home/heheboiz/data/cir/data/EDIR/imgs_mc")
    fiq_img = Path("/home/heheboiz/data/cir/data/FashionIQ/images")

    def _fimg(iid: str) -> str:
        p = fiq_img / f"{iid}.png"
        return str(p) if p.is_file() else str(fiq_img / f"{iid}.jpg")

    saved = {}
    if dataset == "edir":
        for sp in ("train", "dev", "test"):
            rows = coh["e04_edir_v2"][sp]
            rpaths = [str(ed_mc / r["ref_id"]) for r in rows]
            txts = [r["text"] for r in rows]
            reps = handle.extract_layer_reps_query(rpaths, txts, bs=bs, num_workers=num_workers)
            # Save fp16 compact npz!
            np.savez_compressed(
                e04_dir / f"edir_query_{sp}.npz",
                **{k: v.astype(np.float16) for k, v in reps.items()},
            )
            saved[f"edir_query_{sp}"] = {k: list(v.shape) for k, v in reps.items()}
        # Also extract paired gallery reps on EDIR F09 cardinality positives (pre/post pooling!)
        for sp in ("train", "dev", "test"):
            c_rows = [r for r in coh["e04_edir_v2"][sp] if r["labels"]["F09_cardinality_1to4"] != -1]
            if not c_rows:
                continue
            ppaths = [str(ed_mc / r["pos_id"]) for r in c_rows]
            greps = handle.extract_layer_reps_gallery(ppaths, bs=bs, num_workers=num_workers)
            np.savez_compressed(
                e04_dir / f"edir_f09_gal_{sp}.npz",
                **{k: v.astype(np.float16) for k, v in greps.items()},
            )
            saved[f"edir_f09_gal_{sp}"] = {k: list(v.shape) for k, v in greps.items()}

    elif dataset == "fashioniq":
        # Paired V01 FashionIQ gallery attribute reps (strictly image-disjoint train/dev/test!)
        cat_f = handle.fiq_category
        suffix = f"_{cat_f}" if cat_f else ""
        # Collect unique images across all 5 V01 attributes per split to encode ONCE!
        for sp in ("train", "dev", "test"):
            u_ids = sorted({
                r["image_id"]
                for attr_dict in coh["e04_v01_fiq_gal"].values()
                for r in attr_dict[sp]
                if (cat_f is None or r["category"] == cat_f)
            })
            if not u_ids:
                continue
            greps = handle.extract_layer_reps_gallery([_fimg(iid) for iid in u_ids], bs=bs, num_workers=num_workers)
            np.savez_compressed(
                e04_dir / f"fiq_v01_gal_{sp}{suffix}.npz",
                image_ids=np.array(u_ids),
                **{k: v.astype(np.float16) for k, v in greps.items()},
            )
            saved[f"fiq_v01_gal_{sp}{suffix}"] = {"n_imgs": len(u_ids), "layers": {k: list(v.shape) for k, v in greps.items()}}

    return {"suite": "E04_extract_v2", "dataset": dataset, "model": handle.model_key, "saved": saved, "elapsed_sec": round(time.time() - t0, 2)}


def _run_single_model_dataset(
    model_key: str,
    dataset: str,
    out_root: Path,
    coh: Dict[str, Any],
    coh_hash: str,
    code_sha: str,
    device: torch.device,
    num_workers: int = 6,
    force: bool = False,
    suites_filter: Optional[set] = None,
) -> None:
    out_dir = out_root / "models" / dataset / model_key
    done_p = out_dir / "DONE_V2.json"
    ckpt_info = resolve_checkpoint_for(model_key, dataset)
    ckpt_sha = _compute_ckpt_sha(ckpt_info)

    is_percat_fiq = (dataset == "fashioniq" and model_key in ("limn", "clvcnet"))
    applicable_suites = ALL_SUITES_PERCAT_FIQ if is_percat_fiq else ALL_SUITES_BY_DS[dataset]
    needed_suites = set(applicable_suites) if suites_filter is None else (suites_filter & applicable_suites)

    matching_prev_suites: set = set()
    if done_p.is_file() and not force:
        try:
            d = json.loads(done_p.read_text(encoding="utf-8"))
            sha_ok = (
                d.get("status") == "ok"
                and d.get("code_version") == V2_CODE_VERSION
                and d.get("code_sha") == code_sha
                and d.get("ckpt_sha") == ckpt_sha
                and d.get("cohort_sha") == coh_hash
            )
            if sha_ok:
                raw_sr = d.get("suites_run")
                if raw_sr == "ALL":
                    matching_prev_suites = set(applicable_suites)
                elif isinstance(raw_sr, list):
                    matching_prev_suites = {str(s).upper() for s in raw_sr}
                if needed_suites.issubset(matching_prev_suites):
                    print(
                        f"[WORKER-V2 SKIP] {dataset}/{model_key} already complete "
                        f"(code_sha={code_sha}, ckpt_sha={ckpt_sha}, cohort_sha={coh_hash}, suites={sorted(needed_suites)})",
                        flush=True,
                    )
                    return
        except Exception:
            pass

    if suites_filter is not None and not needed_suites:
        print(f"[WORKER-V2 SKIP] {dataset}/{model_key}: none of {sorted(suites_filter)} apply to {dataset}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    bs = 128 if model_key == "clvcnet" else (32 if MODEL_BY_KEY[model_key].family.startswith("blip2") else 64)
    arb_dir = out_root / "arbiter_clip" / dataset

    def _want(s: str) -> bool:
        return s in needed_suites

    # Special handling for per-category FashionIQ checkpoints (limn, clvcnet)!
    if is_percat_fiq:
        print(f"[WORKER-V2] Running PER-CATEGORY FashionIQ {model_key} (dress, shirt, toptee)...", flush=True)
        per_cat_out: Dict[str, Dict[str, Any]] = {}
        e05_all_pq: List[Dict[str, Any]] = []
        for cat in ("dress", "shirt", "toptee"):
            cat_coh = dict(coh)
            cat_coh["e05_fiq_dev"] = [x for x in coh["e05_fiq_dev"] if x["category"] == cat]
            cat_coh["e05_fiq_test"] = [x for x in coh["e05_fiq_test"] if x["category"] == cat]
            ds_spec = _load_dataset_spec("fashioniq", fiq_category=cat)
            handle = ModelHandle(model_key, "fashioniq", device, fiq_category=cat)
            g_feats = handle.encode_gallery(ds_spec["corpus_paths"], bs=bs, num_workers=num_workers)
            te_q = ds_spec["test_queries"]
            rpaths = [ds_spec["ref_path_fn"](r) for r in te_q]
            txts = [r["text"] for r in te_q]
            q_fus = handle.encode_queries(rpaths, txts, mode="multimodal", bs=bs, num_workers=num_workers)
            q_img = handle.encode_queries(rpaths, txts, mode="native_img_tower", bs=bs, num_workers=num_workers)
            s_fus = handle.score_matrix(q_fus, g_feats)

            co = {}
            if _want("E05"):
                co["E05"], pq = run_e05_v2(handle, "fashioniq", s_fus, g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
                e05_all_pq.extend(pq)
            if _want("E08"): co["E08"] = run_e08_v04_v2(handle, "fashioniq", s_fus, g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
            if _want("E06"): co["E06"] = run_e06_v2(handle, g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
            if _want("E07"): co["E07"] = run_e07_v01_v2(handle, "fashioniq", s_fus, g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
            if _want("E09"): co["E09"] = run_e09_v02_v2(handle, "fashioniq", s_fus, g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
            if _want("E10"): co["E10"] = run_e10_v2(handle, "fashioniq", g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
            if _want("E12"): co["E12"] = run_e12_v2(handle, "fashioniq", s_fus, g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
            if _want("E14"): co["E14"] = run_e14_v2(handle, "fashioniq", q_fus, g_feats, s_fus, ds_spec, bs=bs, num_workers=num_workers)
            if _want("E15"): co["E15"] = run_e15_v2(handle, "fashioniq", s_fus, g_feats, ds_spec, cat_coh, bs=bs, num_workers=num_workers)
            if _want("E01"): co["E01"] = run_e01_v2(handle, "fashioniq", q_fus, q_img, g_feats, s_fus, ds_spec, arb_dir)
            if _want("E03"): co["E03"] = run_e03_v2(handle, "fashioniq", s_fus, ds_spec, arb_dir)
            if _want("E04"): co["E04"] = _extract_e04_v2(handle, "fashioniq", cat_coh, out_dir, bs=bs, num_workers=num_workers)
            per_cat_out[cat] = co
            del handle, g_feats, q_fus, q_img, s_fus
            gc.collect(); torch.cuda.empty_cache()

        # Persist clean per-category structured outputs!
        for sk, fname in [
            ("E05", "e05_v2.json"), ("E08", "e08_v04_v2.json"), ("E06", "e06_v2.json"),
            ("E07", "e07_v01_v2.json"), ("E09", "e09_v02_v2.json"), ("E10", "e10_v2.json"),
            ("E12", "e12_v2.json"), ("E14", "e14_v2.json"), ("E15", "e15_v2.json"),
            ("E01", "e01_v2.json"), ("E03", "e03_v2.json"), ("E04", "e04_extract_v2.json"),
        ]:
            if _want(sk):
                _write_json(out_dir / fname, {"per_category_3ckpt": True, "model": model_key, "dataset": "fashioniq", "by_category": {c: per_cat_out[c][sk] for c in ("dress", "shirt", "toptee")}})
        if _want("E05"):
            _write_jsonl(out_dir / "e05_v2_per_query.jsonl", e05_all_pq)
        _write_json(done_p, {
            "status": "ok",
            "code_version": V2_CODE_VERSION,
            "code_sha": code_sha,
            "ckpt_sha": ckpt_sha,
            "cohort_sha": coh_hash,
            "model": model_key,
            "dataset": dataset,
            "protocol": "per_cat_3ckpt",
            "suites_run": sorted(matching_prev_suites | needed_suites),
            "elapsed_sec": round(time.time() - t_start, 2),
        })
        print(f"[WORKER-V2 DONE] {dataset}/{model_key} (per-cat 3ckpt) in {time.time() - t_start:.1f}s", flush=True)
        return

    # Standard isolated single-checkpoint path (no cross-model shared_vit!)
    print(f"[WORKER-V2] Loading {dataset}/{model_key} (bs={bs})...", flush=True)
    ds_spec = _load_dataset_spec(dataset)
    handle = ModelHandle(model_key, dataset, device)

    # 1. Single gallery encoding pass!
    t_g = time.time()
    g_feats = handle.encode_gallery(ds_spec["corpus_paths"], bs=bs, num_workers=num_workers)
    print(f"  [GAL] {dataset}/{model_key}: encoded {len(ds_spec['corpus_ids'])} gallery imgs in {time.time() - t_g:.1f}s", flush=True)

    # 2. Single native test query pass!
    te_q = ds_spec["test_queries"]
    rpaths = [ds_spec["ref_path_fn"](r) for r in te_q]
    txts = [r["text"] for r in te_q]
    q_fus = handle.encode_queries(rpaths, txts, mode="multimodal", bs=bs, num_workers=num_workers)
    q_img_nat = handle.encode_queries(rpaths, txts, mode="native_img_tower", bs=bs, num_workers=num_workers)
    s_fus = handle.score_matrix(q_fus, g_feats)

    # 3. Per-query parity check!
    parity = run_parity_v2(handle, dataset, s_fus, te_q, ds_spec["corpus_ids"])
    _write_json(out_dir / "parity_v2.json", parity)

    # 4. Run requested v2 suites cleanly!
    e05_pq = None
    if _want("E05"):
        e05_res, e05_pq = run_e05_v2(handle, dataset, s_fus, g_feats, ds_spec, coh, bs=bs, num_workers=num_workers)
        _write_json(out_dir / "e05_v2.json", e05_res)
        _write_jsonl(out_dir / "e05_v2_per_query.jsonl", e05_pq)
        print(f"  [E05] {dataset}/{model_key} done ({e05_res['elapsed_sec']}s)", flush=True)

    if _want("V03") and dataset == "edir":
        v03_res = run_v03_full_gallery_causal(handle, g_feats, ds_spec, coh)
        _write_json(out_dir / "v03_causal_v2.json", v03_res)
        print(f"  [V03] {dataset}/{model_key} done ({v03_res['elapsed_sec']}s)", flush=True)

    if _want("E08") and dataset in ("edir", "fashioniq"):
        e08_res = run_e08_v04_v2(handle, dataset, s_fus, g_feats, ds_spec, coh, e05_per_query=e05_pq, bs=bs, num_workers=num_workers)
        _write_json(out_dir / "e08_v04_v2.json", e08_res)
        print(f"  [E08/V04] {dataset}/{model_key} done ({e08_res.get('elapsed_sec', 0)}s)", flush=True)

    if _want("E01"):
        e01_res = run_e01_v2(handle, dataset, q_fus, q_img_nat, g_feats, s_fus, ds_spec, arb_dir)
        _write_json(out_dir / "e01_v2.json", e01_res)

    if _want("E03"):
        e03_res = run_e03_v2(handle, dataset, s_fus, ds_spec, arb_dir)
        _write_json(out_dir / "e03_v2.json", e03_res)

    if _want("E06") and dataset == "fashioniq":
        _write_json(out_dir / "e06_v2.json", run_e06_v2(handle, g_feats, ds_spec, coh, bs=bs, num_workers=num_workers))

    if _want("E07"):
        _write_json(out_dir / "e07_v01_v2.json", run_e07_v01_v2(handle, dataset, s_fus, g_feats, ds_spec, coh, bs=bs, num_workers=num_workers))

    if _want("E09") and dataset in ("fashioniq", "pinpoint"):
        _write_json(out_dir / "e09_v02_v2.json", run_e09_v02_v2(handle, dataset, s_fus, g_feats, ds_spec, coh, bs=bs, num_workers=num_workers))

    if _want("E10") and dataset in ("fashioniq", "edir"):
        _write_json(out_dir / "e10_v2.json", run_e10_v2(handle, dataset, g_feats, ds_spec, coh, bs=bs, num_workers=num_workers))

    if _want("E11") and dataset == "edir":
        _write_json(out_dir / "e11_v2.json", run_e11_v2(handle, g_feats, ds_spec, coh, bs=min(bs, 32)))

    if _want("E12"):
        _write_json(out_dir / "e12_v2.json", run_e12_v2(handle, dataset, s_fus, g_feats, ds_spec, coh, bs=bs, num_workers=num_workers))

    if _want("E13") and dataset in ("pinpoint", "fashioniq"):
        _write_json(out_dir / "e13_v2.json", run_e13_v2(handle, dataset, s_fus, ds_spec, coh, arb_dir=arb_dir))

    if _want("E14"):
        _write_json(out_dir / "e14_v2.json", run_e14_v2(handle, dataset, q_fus, g_feats, s_fus, ds_spec, bs=bs, num_workers=num_workers))

    if _want("E15"):
        _write_json(out_dir / "e15_v2.json", run_e15_v2(handle, dataset, s_fus, g_feats, ds_spec, coh, bs=bs, num_workers=num_workers))

    if _want("E04") and dataset in ("edir", "fashioniq"):
        e04_meta = _extract_e04_v2(handle, dataset, coh, out_dir, bs=bs, num_workers=num_workers)
        _write_json(out_dir / "e04_extract_v2.json", e04_meta)

    dt = time.time() - t_start
    _write_json(done_p, {
        "status": "ok",
        "code_version": V2_CODE_VERSION,
        "code_sha": code_sha,
        "ckpt_sha": ckpt_sha,
        "cohort_sha": coh_hash,
        "model": model_key,
        "dataset": dataset,
        "protocol": ckpt_info.get("protocol"),
        "suites_run": sorted(matching_prev_suites | needed_suites),
        "parity_top1": parity.get("top1_exact_agreement"),
        "elapsed_sec": round(dt, 2),
    })
    print(f"[WORKER-V2 DONE] {dataset}/{model_key} in {dt:.1f}s (parity top1={parity.get('top1_exact_agreement')})", flush=True)
    del handle, g_feats, q_fus, q_img_nat, s_fus
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["edir", "pinpoint", "fashioniq"])
    parser.add_argument("--models", type=str, required=True, help="Comma-separated model keys (single isolated model recommended)")
    parser.add_argument("--out-dir", type=Path, default=V2_PROBE_ROOT)
    parser.add_argument("--suites", type=str, default="ALL", help="ALL or comma-separated e.g. E05,V03,E08")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    coh_p = args.out_dir / "manifest/cohorts_v2.json"
    coh = json.loads(coh_p.read_text(encoding="utf-8"))
    coh_hash = _cohort_sha(coh_p)
    code_sha = _compute_code_sha()
    suites_filter = None if args.suites.upper() == "ALL" else {s.strip().upper() for s in args.suites.split(",") if s.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for mk in [m.strip() for m in args.models.split(",") if m.strip()]:
        _run_single_model_dataset(
            model_key=mk,
            dataset=args.dataset,
            out_root=args.out_dir,
            coh=coh,
            coh_hash=coh_hash,
            code_sha=code_sha,
            device=device,
            num_workers=min(args.num_workers, 8),
            force=args.force,
            suites_filter=suites_filter,
        )


if __name__ == "__main__":
    main()

"""J08: F06 commutative order x attribute, F05 entity binding, and F07/F20 relative & open-ended non-color controls."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import PIL.Image

PIL.Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes.cohort import MODEL_BY_KEY  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_N,
    DEFAULT_BOOT_SEED,
    GME_LOCAL_SNAPSHOT,
    PROTOCOL_VERSION,
    RUN_ROOT,
    V3_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import fiq_image_path, load_cohorts_v2  # noqa: E402

GME_CIR_INST = "Find an image that matches the given reference image and modification text."


def _attr_family(attr_b: str) -> str:
    low = str(attr_b).lower()
    if "sleeve" in low:
        return "sleeve_length"
    if any(k in low for k in ("floral", "stripe", "graphic", "print", "dot", "pattern")):
        return "pattern_print"
    return "other"


def _build_f07_f20_noncolor_episodes(cohorts: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build deterministic non-color (sleeve_length & pattern) valid-set cardinality controls from e08_fiq_4state."""
    eps: List[Dict[str, Any]] = []
    for ep in cohorts["e08_fiq_4state"]:
        ab = str(ep["attr_B"]).lower()
        fam = _attr_family(ab)
        if fam not in ("sleeve_length", "pattern_print"):
            continue
        states = ep["states"]
        # In 4-state grid: states '01' and '11' have attr_B; '00' and '10' lack attr_B.
        # Note: Relative ('longer sleeves') & Open-ended ('different sleeve style') depend on actual ref sleeve state,
        # which is unverified without human image inspection -> semantic_status explicitly pending_human_verification!
        has_b = [str(states["01"]), str(states["11"])]
        lacks_b = [str(states["00"]), str(states["10"])]
        rel_txt = ("has shorter sleeves" if "short" in ab else "has longer sleeves") if fam == "sleeve_length" else "has more visible pattern"
        variants = [
            {"name": "explicit_has_B", "text": str(ep["text_B"]), "designated_target": str(states["11"]), "n_explicit_valid": 2, "random_baseline_exact": 0.5, "semantic_status": "verified_4state_attr"},
            {"name": "open_different_B", "text": f"has a different {fam.replace('_', ' ')}", "designated_target": str(states["11"]), "n_assumed_valid_if_ref_lacks": 2, "random_baseline_upper": 0.5, "semantic_status": "pending_human_verification"},
            {"name": "relative_more_B", "text": rel_txt, "designated_target": str(states["11"]), "n_designated_single": 1, "random_baseline_single": 0.25, "semantic_status": "pending_human_verification"},
        ]
        eps.append({
            "episode_id": f"nc_{ep['episode_id']}",
            "group_id": str(ep["group_id"]),
            "category": str(ep["category"]),
            "attr_family": fam,
            "attr_B": str(ep["attr_B"]),
            "ref_id": str(ep["ref_id"]),
            "pool_ids": [str(states["00"]), str(states["10"]), str(states["01"]), str(states["11"])],
            "has_B_ids": has_b,
            "lacks_B_ids": lacks_b,
            "variants": variants,
        })
    return eps


def _specialist_worker_code() -> str:
    return r"""
import json, sys
import numpy as np
import torch
sys.path.insert(0, "/home/heheboiz/data/cir")
from workbench.probes.model_adapter import ModelHandle
from workbench.probes_v4.datasets import fiq_image_path

payload = json.loads(sys.stdin.read())
mk = payload["model"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Process one FashionIQ category at a time so only ONE ModelHandle (e.g. per-category SPRC)
# stays on GPU at once, preventing multi-checkpoint OOM.
by_cat_imgs = {}
for iid, cat in payload["img_cats"].items():
    by_cat_imgs.setdefault(cat, set()).add(iid)

by_cat_bind = {}
for item in payload["binding"]:
    by_cat_bind.setdefault(item["category"], []).append(item)

by_cat_nc = {}
for ep in payload["noncolor"]:
    by_cat_nc.setdefault(ep["category"], []).append(ep)

bind_out = []
nc_out = []
for cat, id_set in sorted(by_cat_imgs.items()):
    mh = ModelHandle(mk, "fashioniq", dev, fiq_category=cat)
    ids = sorted(id_set)
    paths = [fiq_image_path(i) for i in ids]
    gf = mh.encode_gallery(paths, bs=32, num_workers=0)
    c2i = {i: idx for idx, i in enumerate(ids)}

    items = by_cat_bind.get(cat, [])
    if items:
        q_imgs, q_txts, q_meta = [], [], []
        for it in items:
            for mode_n, rid, txt_k in (
                ("shared_neutral_AB", it["ref_neutral_shared"], it["text_AB"]),
                ("shared_neutral_BA", it["ref_neutral_shared"], it["text_BA"]),
                ("dual_orig_AB", it["ref_orig_AB"], it["text_AB"]),
                ("dual_orig_BA", it["ref_orig_BA"], it["text_BA"]),
                ("dual_swap_AB", it["ref_orig_BA"], it["text_AB"]),
                ("dual_swap_BA", it["ref_orig_AB"], it["text_BA"]),
            ):
                q_imgs.append(fiq_image_path(rid))
                q_txts.append(txt_k)
                q_meta.append((it, mode_n))
        qf = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=32, num_workers=0)
        sims = mh.score_matrix(qf, gf, q_chunk=32, c_chunk=256)
        for qi, (it, mode_n) in enumerate(q_meta):
            s_ab = float(sims[qi, c2i[it["cand_AB"]]])
            s_ba = float(sims[qi, c2i[it["cand_BA"]]])
            expected_ab = mode_n.endswith("_AB")
            hit = 1.0 if ((s_ab > s_ba) if expected_ab else (s_ba > s_ab)) else 0.0
            bind_out.append({"pair_id": it["pair_id"], "group_id": it["group_id"], "mode": mode_n, "hit": hit, "s_ab": s_ab, "s_ba": s_ba})

    eps = by_cat_nc.get(cat, [])
    if eps:
        q_imgs, q_txts, q_meta = [], [], []
        for ep in eps:
            rp = fiq_image_path(ep["ref_id"])
            for var in ep["variants"]:
                q_imgs.append(rp)
                q_txts.append(var["text"])
                q_meta.append((ep, var))
        qf = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=32, num_workers=0)
        sims = mh.score_matrix(qf, gf, q_chunk=32, c_chunk=256)
        for qi, (ep, var) in enumerate(q_meta):
            p_scs = {cid: float(sims[qi, c2i[cid]]) for cid in ep["pool_ids"]}
            top_id = min(ep["pool_ids"], key=lambda cid: (-p_scs[cid], cid))
            nc_out.append({
                "episode_id": ep["episode_id"],
                "group_id": ep["group_id"],
                "attr_family": ep["attr_family"],
                "variant": var["name"],
                "semantic_status": var["semantic_status"],
                "hit_in_has_B": 1.0 if top_id in set(ep["has_B_ids"]) else 0.0,
                "hit_state11": 1.0 if top_id == var["designated_target"] else 0.0,
                "scores": p_scs,
            })

    del mh, gf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(json.dumps({"binding": bind_out, "noncolor": nc_out}))
"""


def _compute_f06_from_banks(cohorts: Dict[str, Any], models: Sequence[str], gme_bank_path: Path) -> Dict[str, Any]:
    """Compute F06 order x attribute asymmetry from locked 4-state score banks (00,10,01,11)."""
    ep_meta = {str(ep["episode_id"]): ep for ep in cohorts["e08_fiq_4state"]}
    out: Dict[str, Any] = {}
    for mk in models:
        if mk == "gme_2b":
            bp = gme_bank_path
        else:
            bp = V3_ROOT / "locked_candidate_banks" / f"fashioniq__{mk}__e08_fiq_scores.jsonl"
        if not bp.is_file():
            continue
        rows = read_jsonl(bp)
        by_fam: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"ab_acc": [], "ba_acc": [], "ab_margin": [], "ba_margin": [], "gids": []})
        all_rows_diag: List[Dict[str, Any]] = []
        for r in rows:
            epid = str(r["episode_id"])
            ep = ep_meta.get(epid)
            if ep is None:
                continue
            fam = _attr_family(ep["attr_B"])
            cids = [str(x) for x in r["candidate_ids"]]
            st11 = str(ep["states"]["11"])
            idx11 = cids.index(st11)
            j_ab = [float(x) for x in r["joint_scores"]]
            j_ba = [float(x) for x in r["joint_scores_BA"]]
            top_ab = min(range(len(cids)), key=lambda i: (-j_ab[i], cids[i]))
            top_ba = min(range(len(cids)), key=lambda i: (-j_ba[i], cids[i]))
            ab_hit = 1.0 if top_ab == idx11 else 0.0
            ba_hit = 1.0 if top_ba == idx11 else 0.0
            ab_m = float(j_ab[idx11] - max(j_ab[i] for i in range(len(cids)) if i != idx11))
            ba_m = float(j_ba[idx11] - max(j_ba[i] for i in range(len(cids)) if i != idx11))
            by_fam[fam]["ab_acc"].append(ab_hit)
            by_fam[fam]["ba_acc"].append(ba_hit)
            by_fam[fam]["ab_margin"].append(ab_m)
            by_fam[fam]["ba_margin"].append(ba_m)
            by_fam[fam]["gids"].append(str(ep["group_id"]))
            all_rows_diag.append({
                "episode_id": epid,
                "attr_family": fam,
                "len_chars_A": len(str(ep["text_A"])),
                "len_chars_B": len(str(ep["text_B"])),
                "ab_minus_ba_acc": ab_hit - ba_hit,
                "ab_minus_ba_margin": ab_m - ba_m,
            })

        fam_res = {}
        for fam, d in sorted(by_fam.items()):
            fam_res[fam] = {
                "n_episodes": len(d["ab_acc"]),
                "acc_contrast_AB_minus_BA": paired_cluster_bootstrap_ci(d["ab_acc"], d["ba_acc"], d["gids"], n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
                "margin_contrast_AB_minus_BA": paired_cluster_bootstrap_ci(d["ab_margin"], d["ba_margin"], d["gids"], n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED),
            }
        out[mk] = {
            "by_attribute_family": fam_res,
            "mean_clause_char_len_diff_B_minus_A": float(np.mean([x["len_chars_B"] - x["len_chars_A"] for x in all_rows_diag])) if all_rows_diag else 0.0,
        }
    return out


def run_specialists(run_root: Path, hb_path: Optional[str]) -> None:
    out_dir = run_root / "j08_composition"
    out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_cohorts_v2()
    binding = cohorts["e09_binding_v2"]
    noncolor = _build_f07_f20_noncolor_episodes(cohorts)

    img_cats: Dict[str, str] = {}
    for it in binding:
        cat = str(it["category"])
        for k in ("ref_neutral_shared", "ref_orig_AB", "ref_orig_BA", "cand_AB", "cand_BA"):
            img_cats[str(it[k])] = cat
    for ep in noncolor:
        cat = str(ep["category"])
        img_cats[str(ep["ref_id"])] = cat
        for cid in ep["pool_ids"]:
            img_cats[str(cid)] = cat

    code = _specialist_worker_code()
    per_item_rows: List[Dict[str, Any]] = []
    by_model: Dict[str, Any] = {}
    env_base = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env_base[k] = "1"

    models = ("clip4cir", "conesep", "sprc")
    for mi, mk in enumerate(models):
        write_heartbeat(hb_path, "j08_comp_specialists", f"model_{mk}", mi, len(models))
        spec = MODEL_BY_KEY[mk]
        e2 = dict(env_base)
        e2["PYTHONPATH"] = spec.pythonpath
        payload = {"model": mk, "img_cats": img_cats, "binding": binding, "noncolor": noncolor}
        r = subprocess.run([spec.python, "-c", code], input=json.dumps(payload), cwd=str(REPO_ROOT), env=e2, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"J08 specialist {mk} failed: {r.stderr[-600:]}")
        res = json.loads([ln for ln in r.stdout.splitlines() if ln.strip().startswith("{")][-1])

        bind_summary = {}
        by_mode = defaultdict(list)
        for row in res["binding"]:
            by_mode[row["mode"]].append(float(row["hit"]))
            per_item_rows.append({"model": mk, "subtask": f"f05_binding_{row['mode']}", "item_id": row["pair_id"], "scores": {"s_ab": row["s_ab"], "s_ba": row["s_ba"], "hit": row["hit"]}})
        for mname, vals in sorted(by_mode.items()):
            bind_summary[mname] = {"n": len(vals), "acc": float(np.mean(vals))}

        nc_summary = defaultdict(dict)
        by_fv = defaultdict(list)
        for row in res["noncolor"]:
            by_fv[(row["attr_family"], row["variant"], row["semantic_status"])].append((row["hit_in_has_B"], row["hit_state11"]))
            per_item_rows.append({"model": mk, "subtask": f"f07_f20_{row['variant']}", "item_id": row["episode_id"], "scores": row["scores"]})
        for (fam, var, sst), pairs in sorted(by_fv.items()):
            nc_summary[fam][var] = {
                "n": len(pairs),
                "semantic_status": sst,
                "hit_in_has_B": float(np.mean([p[0] for p in pairs])),
                "hit_state11": float(np.mean([p[1] for p in pairs])),
            }
        by_model[mk] = {"f05_binding": bind_summary, "f07_f20_non_color": dict(nc_summary)}

    f06 = _compute_f06_from_banks(cohorts, models, run_root / "banks/fashioniq__v07_gme_2b__e08_fiq_scores.jsonl")
    atomic_write_jsonl(out_dir / "j08_specialists_per_item.jsonl", per_item_rows)
    atomic_write_json(out_dir / "j08_specialists_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "f06_order_attr": f06,
        "f05_binding": {mk: by_model[mk]["f05_binding"] for mk in models},
        "f07_f20_non_color": {mk: by_model[mk]["f07_f20_non_color"] for mk in models},
    })
    print(f"[J08-SPEC] Completed {len(per_item_rows)} per-item scores.", flush=True)


def run_gme(run_root: Path, hb_path: Optional[str]) -> None:
    import torch
    import torch.nn.functional as F

    out_dir = run_root / "j08_composition"
    out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = load_cohorts_v2()
    binding = cohorts["e09_binding_v2"]
    noncolor = _build_f07_f20_noncolor_episodes(cohorts)

    spec = importlib.util.spec_from_file_location("gme_inf_j08", str(GME_LOCAL_SNAPSHOT / "gme_inference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gme = mod.GmeQwen2VL(str(GME_LOCAL_SNAPSHOT), device="cuda", min_image_tokens=64, max_image_tokens=64, attn_implementation="sdpa", local_files_only=True)
    gme.base.to(device=gme.device, dtype=torch.bfloat16)

    def _open(iid: str) -> PIL.Image.Image:
        with PIL.Image.open(fiq_image_path(iid)) as im:
            return im.convert("RGB")

    def _emb(texts, images, is_q, inst, bs=32):
        outs = []
        for s in range(0, len(texts), bs):
            e = min(s + bs, len(texts))
            with torch.no_grad():
                x = gme.embed(texts=texts[s:e], images=images[s:e], is_query=is_q, instruction=inst)
                outs.append(F.normalize(x.float(), dim=-1).cpu())
        return torch.cat(outs, dim=0).numpy()

    write_heartbeat(hb_path, "j08_comp_gme", "encode_images", 0, 3)
    img_ids = sorted({str(it[k]) for it in binding for k in ("ref_neutral_shared", "ref_orig_AB", "ref_orig_BA", "cand_AB", "cand_BA")} | {str(ep["ref_id"]) for ep in noncolor} | {str(c) for ep in noncolor for c in ep["pool_ids"]})
    gal_np = _emb([None] * len(img_ids), [_open(i) for i in img_ids], False, None)
    i2v = {iid: gal_np[i] for i, iid in enumerate(img_ids)}

    write_heartbeat(hb_path, "j08_comp_gme", "binding", 1, 3)
    b_imgs, b_txts, b_meta = [], [], []
    for it in binding:
        for mode_n, rid, txt_k in (
            ("shared_neutral_AB", it["ref_neutral_shared"], it["text_AB"]),
            ("shared_neutral_BA", it["ref_neutral_shared"], it["text_BA"]),
            ("dual_orig_AB", it["ref_orig_AB"], it["text_AB"]),
            ("dual_orig_BA", it["ref_orig_BA"], it["text_BA"]),
            ("dual_swap_AB", it["ref_orig_BA"], it["text_AB"]),
            ("dual_swap_BA", it["ref_orig_AB"], it["text_BA"]),
        ):
            b_imgs.append(_open(rid))
            b_txts.append(txt_k)
            b_meta.append((it, mode_n))
    bq = _emb(b_txts, b_imgs, True, GME_CIR_INST)

    per_item_rows: List[Dict[str, Any]] = []
    bind_by_mode = defaultdict(list)
    for qi, (it, mode_n) in enumerate(b_meta):
        s_ab = float(np.dot(bq[qi], i2v[str(it["cand_AB"])]))
        s_ba = float(np.dot(bq[qi], i2v[str(it["cand_BA"])]))
        hit = 1.0 if ((s_ab > s_ba) if mode_n.endswith("_AB") else (s_ba > s_ab)) else 0.0
        bind_by_mode[mode_n].append(hit)
        per_item_rows.append({"model": "gme_2b", "subtask": f"f05_binding_{mode_n}", "item_id": it["pair_id"], "scores": {"s_ab": s_ab, "s_ba": s_ba, "hit": hit}})

    write_heartbeat(hb_path, "j08_comp_gme", "noncolor", 2, 3)
    nc_imgs, nc_txts, nc_meta = [], [], []
    for ep in noncolor:
        rim = _open(ep["ref_id"])
        for var in ep["variants"]:
            nc_imgs.append(rim)
            nc_txts.append(var["text"])
            nc_meta.append((ep, var))
    nq = _emb(nc_txts, nc_imgs, True, GME_CIR_INST)
    nc_by_fv = defaultdict(list)
    for qi, (ep, var) in enumerate(nc_meta):
        p_scs = {cid: float(sims[qi, c2i[cid]]) if False else float(np.dot(nq[qi], i2v[cid])) for cid in ep["pool_ids"]}
        top_id = min(ep["pool_ids"], key=lambda cid: (-p_scs[cid], cid))
        hb_hit = 1.0 if top_id in set(ep["has_B_ids"]) else 0.0
        s11_hit = 1.0 if top_id == var["designated_target"] else 0.0
        nc_by_fv[(ep["attr_family"], var["name"], var["semantic_status"])].append((hb_hit, s11_hit))
        per_item_rows.append({"model": "gme_2b", "subtask": f"f07_f20_{var['name']}", "item_id": ep["episode_id"], "scores": p_scs})

    nc_summary: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for (fam, var, sst), pairs in sorted(nc_by_fv.items()):
        nc_summary[fam][var] = {
            "n": len(pairs),
            "semantic_status": sst,
            "hit_in_has_B": float(np.mean([p[0] for p in pairs])),
            "hit_state11": float(np.mean([p[1] for p in pairs])),
        }

    f06_gme = _compute_f06_from_banks(cohorts, ["gme_2b"], run_root / "banks/fashioniq__v07_gme_2b__e08_fiq_scores.jsonl")
    atomic_write_jsonl(out_dir / "j08_gme_per_item.jsonl", per_item_rows)
    atomic_write_json(out_dir / "j08_gme_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "f06_order_attr": f06_gme.get("gme_2b", {}),
        "f05_binding": {m: {"n": len(v), "acc": float(np.mean(v))} for m, v in sorted(bind_by_mode.items())},
        "f07_f20_non_color": dict(nc_summary),
    })
    write_heartbeat(hb_path, "j08_comp_gme", "done", 3, 3)
    print(f"[J08-GME] Completed {len(per_item_rows)} per-item scores.", flush=True)


def run_aggregate(run_root: Path) -> None:
    out_dir = run_root / "j08_composition"
    sp = read_json(out_dir / "j08_specialists_summary.json")
    gm = read_json(out_dir / "j08_gme_summary.json")
    atomic_write_json(out_dir / "j08_aggregate_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "f06_order_attr": {**sp["f06_order_attr"], "gme_2b": gm["f06_order_attr"]},
        "f05_binding": {**sp["f05_binding"], "gme_2b": gm["f05_binding"]},
        "f07_f20_non_color": {**sp["f07_f20_non_color"], "gme_2b": gm["f07_f20_non_color"]},
        "semantic_status": "explicit_4state_verified; non_explicit_relative_open_ended_pending_human_verification",
    })
    print("[J08-AGG] Aggregated J08 composition controls.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="J08 Composition Controls")
    ap.add_argument("--mode", choices=["specialists", "gme", "aggregate"], required=True)
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = ap.parse_args()

    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    if args.mode == "specialists":
        run_specialists(Path(args.run_root), hb)
    elif args.mode == "gme":
        run_gme(Path(args.run_root), hb)
    else:
        run_aggregate(Path(args.run_root))


if __name__ == "__main__":
    main()

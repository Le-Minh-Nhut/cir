"""J06: Multi-layer Q-Former perturbation with noop + query-ID-seeded random shams & CLIP4Cir control."""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v4 import (  # noqa: E402
    DEFAULT_BOOT_N,
    DEFAULT_BOOT_SEED,
    EDIR_DIR,
    PROTOCOL_VERSION,
    RUN_ROOT,
    V3_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    bh_fdr,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    stable_query_seed,
    utc_now_iso,
    write_heartbeat,
)
from workbench.probes_v4.datasets import load_cohorts_v2, load_edir_bundle  # noqa: E402


def _build_locked_edir_cohorts(edir: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Lock test_v03 (120) + edir_v03_holdout (120) + expanded unique-scene pool from remaining test (240)."""
    cohorts = load_cohorts_v2()
    test_by_id = {str(r["query_id"]): r for r in edir["test"]}
    v03_ids = [str(r["query_id"]) for r in cohorts["v03_test"]]

    hold_p = V3_ROOT / "v03_mechanism/edir_v03_holdout_manifest.json"
    hold_man = read_json(hold_p)
    hold_ids = [str(q) for q in hold_man.get("query_ids", [r["query_id"] for r in hold_man.get("rows", [])])]

    used_qids = set(v03_ids) | set(hold_ids)
    used_stems = {str(test_by_id[q]["metadata"]["stem_base"]) for q in used_qids if q in test_by_id}

    # Deterministically take 1 query per unseen unique stem_base from remaining EDIR test
    rem_items: List[Dict[str, Any]] = []
    for qr in sorted(edir["test"], key=lambda x: str(x["query_id"])):
        qid = str(qr["query_id"])
        stem = str(qr["metadata"]["stem_base"])
        if qid in used_qids or stem in used_stems:
            continue
        if len(qr.get("negative_ids", [])) < 1:
            continue
        used_stems.add(stem)
        rem_items.append(qr)
        if len(rem_items) >= 240:
            break

    items: List[Dict[str, Any]] = []
    for qid in v03_ids:
        qr = test_by_id[qid]
        items.append({"cohort": "test_v03", "row": qr})
    for qid in hold_ids:
        qr = test_by_id[qid]
        items.append({"cohort": "edir_v03_holdout", "row": qr})
    for qr in rem_items:
        items.append({"cohort": "expanded_unique_scene_replication", "row": qr})

    tags = {
        "test_v03": {"n": len(v03_ids), "provenance": "reused_v2_benchmark_cohort"},
        "edir_v03_holdout": {"n": len(hold_ids), "provenance": "replication_on_used_benchmark"},
        "expanded_unique_scene_replication": {"n": len(rem_items), "provenance": "exploratory_replication_on_used_benchmark"},
    }
    return items, tags


@contextmanager
def multi_layer_qformer_hook(
    handle: Any,
    model_key: str,
    layer_indices: Sequence[int],
    query_ids: Sequence[str],
    mode: str,
    seed: int = 42,
    k_mask: int = 4,
) -> Iterator[Dict[str, Any]]:
    """Hook one or multiple Q-Former encoder layers identically on query tokens 0:q_len only."""
    import torch

    m = handle.model
    q_len = int(m.query_tokens.shape[1]) if hasattr(m, "query_tokens") else 32
    layers = m.Qformer.bert.encoder.layer
    n_layers = len(layers)
    layer_indices = [int(li) for li in layer_indices]

    diag: Dict[str, Any] = {
        "mode": mode,
        "layer_indices": layer_indices,
        "n_qformer_layers_total": n_layers,
        "hook_calls_by_layer": {str(li): 0 for li in layer_indices},
        "cls_padding_max_abs_diff": 0.0,
        "norm_stats_by_layer": {},
        "masked_indices_sample": {},
        "tensor_norm_before_after": {},
    }
    norm_accum: Dict[int, List[np.ndarray]] = defaultdict(list)
    before_after: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    cursors: Dict[int, int] = {li: 0 for li in layer_indices}

    handles = []
    for li in layer_indices:
        def _make_hook(layer_idx: int):
            def _hook(_mod: Any, args: Tuple[Any, ...], output: Any) -> Any:
                enc_hidden = args[3] if len(args) >= 4 else None
                hidden = output[0] if isinstance(output, (tuple, list)) else output
                if enc_hidden is None or hidden.dim() != 3 or hidden.shape[1] <= q_len:
                    return output

                bs = int(hidden.shape[0])
                diag["hook_calls_by_layer"][str(layer_idx)] += 1
                q_tok = hidden[:, :q_len, :]
                norms = torch.linalg.norm(q_tok.float(), dim=-1)  # [B, q_len]
                norm_accum[layer_idx].append(norms.detach().cpu().numpy())

                if mode == "noop":
                    h_mod = hidden.clone()
                    cls_diff = float((h_mod[:, q_len:, :] - hidden[:, q_len:, :]).abs().max().item())
                    diag["cls_padding_max_abs_diff"] = max(diag["cls_padding_max_abs_diff"], cls_diff)
                    before_after[layer_idx].append((float(norms.mean().item()), float(norms.mean().item())))
                    if isinstance(output, tuple):
                        return (h_mod,) + output[1:]
                    if isinstance(output, list):
                        return [h_mod] + output[1:]
                    return h_mod

                h_mod = hidden.clone()
                k_use = min(int(k_mask), q_len)
                off = cursors[layer_idx]
                if mode == "top4_norm_mask":
                    top_idx = torch.topk(norms, k=k_use, dim=-1).indices
                    for bi in range(bs):
                        h_mod[bi, top_idx[bi], :] = 0.0
                    if str(layer_idx) not in diag["masked_indices_sample"]:
                        diag["masked_indices_sample"][str(layer_idx)] = [int(x) for x in top_idx[0].cpu().tolist()]
                elif mode == "sham_rand4_mask":
                    for bi in range(bs):
                        qid = query_ids[off + bi]
                        q_seed = stable_query_seed(model_key, layer_idx, qid, int(seed))
                        rng_b = np.random.default_rng(q_seed)
                        r_idx = sorted(int(x) for x in rng_b.choice(q_len, size=k_use, replace=False).tolist())
                        h_mod[bi, r_idx, :] = 0.0
                        if str(layer_idx) not in diag["masked_indices_sample"] and bi == 0:
                            diag["masked_indices_sample"][str(layer_idx)] = r_idx
                else:
                    raise ValueError(f"Unknown Q-Former hook mode: {mode}")

                cursors[layer_idx] += bs
                cls_diff = float((h_mod[:, q_len:, :] - hidden[:, q_len:, :]).abs().max().item())
                assert cls_diff == 0.0, f"Hook mutated [CLS]/padding at layer {layer_idx}: {cls_diff}"
                diag["cls_padding_max_abs_diff"] = max(diag["cls_padding_max_abs_diff"], cls_diff)
                after_norms = torch.linalg.norm(h_mod[:, :q_len, :].float(), dim=-1)
                before_after[layer_idx].append((float(norms.mean().item()), float(after_norms.mean().item())))

                if isinstance(output, tuple):
                    return (h_mod,) + output[1:]
                if isinstance(output, list):
                    return [h_mod] + output[1:]
                return h_mod

            return _hook

        handles.append(layers[li].register_forward_hook(_make_hook(li)))

    try:
        yield diag
    finally:
        for h in handles:
            h.remove()
        for li in layer_indices:
            if norm_accum[li]:
                arr = np.concatenate(norm_accum[li], axis=0)  # [N_q, 32]
                row_stds = np.std(arr, axis=1)
                row_means = np.mean(arr, axis=1)
                cvs = row_stds / np.maximum(row_means, 1e-8)
                s_desc = np.sort(arr, axis=1)[:, ::-1]
                # Fraction of queries where |norm[rank3] - norm[rank4]| < 1e-3 (near tie at cutoff 4)
                tie_rate = float(np.mean(np.abs(s_desc[:, 3] - s_desc[:, 4]) < 1e-3)) if arr.shape[1] >= 5 else 0.0
                diag["norm_stats_by_layer"][str(li)] = {
                    "mean": float(np.mean(arr)),
                    "within_query_std_mean": float(np.mean(row_stds)),
                    "within_query_cv_mean": float(np.mean(cvs)),
                    "top1_vs_top5_ratio": float(np.mean(s_desc[:, 0] / np.maximum(s_desc[:, 4], 1e-8))) if arr.shape[1] >= 5 else 1.0,
                    "top4_boundary_near_tie_rate": tie_rate,
                }
            if before_after[li]:
                b_m = float(np.mean([x[0] for x in before_after[li]]))
                a_m = float(np.mean([x[1] for x in before_after[li]]))
                diag["tensor_norm_before_after"][str(li)] = {"before": b_m, "after": a_m, "ratio": a_m / max(b_m, 1e-8)}


def _eval_scores_to_records(
    sims: np.ndarray,
    items: Sequence[Dict[str, Any]],
    c_ids: Sequence[str],
    c_idx: Dict[str, int],
    c_stems: np.ndarray,
    condition: str,
    layer: Any,
    seed: Optional[int],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for qi, item in enumerate(items):
        qr = item["row"]
        row = sims[qi]
        pos_id = str(qr["positive_ids"][0])
        pi = c_idx[pos_id]
        p_sc = float(row[pi])
        rank = int(np.sum(row > p_sc)) + 1
        top1_i = int(np.argmax(row))
        sc1 = 1.0 if str(c_stems[top1_i]) == str(qr["metadata"]["stem_base"]) else 0.0

        sib_ids = [str(n) for n in qr.get("negative_ids", []) if str(n) in c_idx]
        sib_scs = [float(row[c_idx[nid]]) for nid in sib_ids]
        max_sib = max(sib_scs) if sib_scs else float(np.min(row))
        fws = 1.0 if p_sc >= max_sib else 0.0
        records.append({
            "query_id": str(qr["query_id"]),
            "group_id": str(qr["metadata"]["stem_base"]),
            "cohort": item["cohort"],
            "condition": condition,
            "layer": str(layer),
            "seed": seed if seed is not None else -1,
            "r1": 1.0 if rank == 1 else 0.0,
            "r10": 1.0 if rank <= 10 else 0.0,
            "scene_at_1": sc1,
            "fws_r1": fws,
            "margin": float(p_sc - max_sib),
        })
    return records


def _run_worker(model_key: str, run_root: Path, batch_size: int, hb_path: Optional[str]) -> None:
    from workbench.probes.cohort import MODEL_BY_KEY
    for p_str in MODEL_BY_KEY[model_key].pythonpath.split(os.pathsep):
        if p_str and p_str not in sys.path:
            sys.path.insert(0, p_str)

    import torch
    import torch.nn.functional as F
    from workbench.probes.model_adapter import ModelHandle, _open_pil

    out_dir = run_root / "j06_qformer"
    out_dir.mkdir(parents=True, exist_ok=True)
    edir = load_edir_bundle()
    items, cohort_tags = _build_locked_edir_cohorts(edir)
    q_ids = [str(x["row"]["query_id"]) for x in items]
    q_imgs = [str(EDIR_DIR / x["row"]["ref_image_rel"]) for x in items]
    q_txts = [str(x["row"]["text"]) for x in items]
    c_ids = edir["corpus_ids"]
    c_idx = {cid: i for i, cid in enumerate(c_ids)}
    c_stems = np.array([Path(cid).stem.rsplit("_", 1)[0] for cid in c_ids], dtype=object)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mh = ModelHandle(model_key, "edir", dev)
    gal_chunks = []
    g_paths = edir["corpus_paths"]
    gal_bs = min(max(batch_size, 8), 64 if model_key == "clip4cir" else 48)
    for gs in range(0, len(g_paths), 4096):
        ge = min(gs + 4096, len(g_paths))
        write_heartbeat(hb_path, f"j06_{model_key}", "encode_gallery", gs, len(g_paths))
        gal_chunks.append(mh.encode_gallery(g_paths[gs:ge], bs=gal_bs, num_workers=2))
    gal_feats = torch.cat(gal_chunks, dim=0)

    all_records: List[Dict[str, Any]] = []
    cond_summaries: Dict[str, Any] = {}

    if model_key in ("conesep", "sprc"):
        n_layers = len(mh.model.Qformer.bert.encoder.layer)
        # Baseline once
        write_heartbeat(hb_path, f"j06_{model_key}", "baseline", 1, n_layers * 5 + 10)
        qf_base = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=batch_size, num_workers=2)
        s_base = mh.score_matrix(qf_base, gal_feats, q_chunk=64, c_chunk=4096)
        base_recs = _eval_scores_to_records(s_base, items, c_ids, c_idx, c_stems, "baseline", "all", None)
        all_records.extend(base_recs)
        cond_summaries["baseline"] = {
            "R@1": float(np.mean([r["r1"] for r in base_recs])),
            "R@10": float(np.mean([r["r10"] for r in base_recs])),
            "Scene@1": float(np.mean([r["scene_at_1"] for r in base_recs])),
            "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in base_recs])),
            "margin": float(np.mean([r["margin"] for r in base_recs])),
        }

        # For single-pass ConeSep, final encoder layer (n_layers-1) output query tokens 0:32 are discarded
        # because only token 32 ([CLS]) enters text_proj -> exclude layer n_layers-1 from causal BH-FDR
        # and run single-layer hooks on 0..n_layers-2 + cumulative late block [n_layers-5..n_layers-2].
        active_layers = list(range(n_layers - 1)) if model_key == "conesep" else list(range(n_layers))
        layer_results: Dict[str, Any] = {}
        norm_distributions: Dict[str, Any] = {
            "_note": "ConeSep is single-pass (reads only [CLS] token 32 at final layer), so layer 11 post-hook on tokens 0:32 is discarded and omitted from BH-FDR." if model_key == "conesep" else "SPRC is two-pass (pass-1 query tokens 0:32 feed pass-2)."
        }
        step = 2
        total_steps = len(active_layers) * 5 + 6
        all_single_ok = True

        for li in active_layers:
            layer_dict: Dict[str, Any] = {}
            # 1. noop check
            with multi_layer_qformer_hook(mh, model_key, [li], q_ids, mode="noop", seed=42) as diag_noop:
                qf_n = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=batch_size, num_workers=2)
            noop_diff = float((qf_n - qf_base).abs().max().item())
            assert diag_noop["hook_calls_by_layer"][str(li)] > 0, f"Noop hook never fired at layer {li}"
            assert noop_diff < 1e-5, f"Noop parity violated at layer {li}: max_abs_diff={noop_diff}"
            assert diag_noop["cls_padding_max_abs_diff"] == 0.0
            norm_distributions[str(li)] = diag_noop["norm_stats_by_layer"].get(str(li), {})
            s_n = mh.score_matrix(qf_n, gal_feats, q_chunk=64, c_chunk=4096)
            recs_n = _eval_scores_to_records(s_n, items, c_ids, c_idx, c_stems, "noop", li, None)
            all_records.extend(recs_n)
            layer_dict["noop"] = {"max_abs_feat_diff": noop_diff, "hook_calls": diag_noop["hook_calls_by_layer"][str(li)]}

            # 2. top4_norm_mask
            write_heartbeat(hb_path, f"j06_{model_key}", f"layer_{li}_top4", step, total_steps)
            step += 1
            with multi_layer_qformer_hook(mh, model_key, [li], q_ids, mode="top4_norm_mask", seed=42) as diag_top:
                qf_t = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=batch_size, num_workers=2)
            assert diag_top["hook_calls_by_layer"][str(li)] > 0 and diag_top["cls_padding_max_abs_diff"] == 0.0
            s_t = mh.score_matrix(qf_t, gal_feats, q_chunk=64, c_chunk=4096)
            recs_t = _eval_scores_to_records(s_t, items, c_ids, c_idx, c_stems, "top4_norm_mask", li, None)
            all_records.extend(recs_t)
            layer_dict["top4_norm_mask"] = {
                "R@1": float(np.mean([r["r1"] for r in recs_t])),
                "R@10": float(np.mean([r["r10"] for r in recs_t])),
                "Scene@1": float(np.mean([r["scene_at_1"] for r in recs_t])),
                "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in recs_t])),
                "margin": float(np.mean([r["margin"] for r in recs_t])),
                "norm_before_after": diag_top["tensor_norm_before_after"].get(str(li)),
                "masked_sample": diag_top["masked_indices_sample"].get(str(li)),
            }

            # 3. sham_rand4_mask seeds 42, 43, 44
            sham_runs = {}
            for sd in (42, 43, 44):
                write_heartbeat(hb_path, f"j06_{model_key}", f"layer_{li}_sham_{sd}", step, total_steps)
                step += 1
                with multi_layer_qformer_hook(mh, model_key, [li], q_ids, mode="sham_rand4_mask", seed=sd) as diag_s:
                    qf_s = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=batch_size, num_workers=2)
                assert diag_s["hook_calls_by_layer"][str(li)] > 0 and diag_s["cls_padding_max_abs_diff"] == 0.0
                s_s = mh.score_matrix(qf_s, gal_feats, q_chunk=64, c_chunk=4096)
                recs_s = _eval_scores_to_records(s_s, items, c_ids, c_idx, c_stems, "sham_rand4_mask", li, sd)
                all_records.extend(recs_s)
                sham_runs[str(sd)] = {
                    "R@1": float(np.mean([r["r1"] for r in recs_s])),
                    "R@10": float(np.mean([r["r10"] for r in recs_s])),
                    "Scene@1": float(np.mean([r["scene_at_1"] for r in recs_s])),
                    "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in recs_s])),
                    "margin": float(np.mean([r["margin"] for r in recs_s])),
                    "masked_sample": diag_s["masked_indices_sample"].get(str(li)),
                }
            layer_dict["sham_rand4_mask"] = sham_runs
            layer_results[f"layer_{li}"] = layer_dict

        # 4. Pre-registered cumulative late-block intervention after single-layer validation
        late_layers = (
            [l for l in range(max(0, n_layers - 5), n_layers - 1)]
            if model_key == "conesep"
            else [l for l in range(max(0, n_layers - 4), n_layers)]
        )
        late_tag = f"late_{late_layers[0]}_{late_layers[-1]}" if late_layers else "late"
        if all_single_ok and late_layers:
            late_dict: Dict[str, Any] = {"layers": late_layers}
            write_heartbeat(hb_path, f"j06_{model_key}", f"cumulative_{late_tag}_top4", step, total_steps)
            with multi_layer_qformer_hook(mh, model_key, late_layers, q_ids, mode="top4_norm_mask", seed=42) as diag_lt:
                qf_lt = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=batch_size, num_workers=2)
            s_lt = mh.score_matrix(qf_lt, gal_feats, q_chunk=64, c_chunk=4096)
            recs_lt = _eval_scores_to_records(s_lt, items, c_ids, c_idx, c_stems, "cumulative_late_top4", late_tag, None)
            all_records.extend(recs_lt)
            late_dict["top4_norm_mask"] = {
                "R@1": float(np.mean([r["r1"] for r in recs_lt])),
                "R@10": float(np.mean([r["r10"] for r in recs_lt])),
                "Scene@1": float(np.mean([r["scene_at_1"] for r in recs_lt])),
                "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in recs_lt])),
                "margin": float(np.mean([r["margin"] for r in recs_lt])),
            }
            late_sham = {}
            for sd in (42, 43, 44):
                write_heartbeat(hb_path, f"j06_{model_key}", f"cumulative_{late_tag}_sham_{sd}", step, total_steps)
                with multi_layer_qformer_hook(mh, model_key, late_layers, q_ids, mode="sham_rand4_mask", seed=sd) as diag_ls:
                    qf_ls = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=batch_size, num_workers=2)
                s_ls = mh.score_matrix(qf_ls, gal_feats, q_chunk=64, c_chunk=4096)
                recs_ls = _eval_scores_to_records(s_ls, items, c_ids, c_idx, c_stems, "cumulative_late_sham", late_tag, sd)
                all_records.extend(recs_ls)
                late_sham[str(sd)] = {
                    "R@1": float(np.mean([r["r1"] for r in recs_ls])),
                    "R@10": float(np.mean([r["r10"] for r in recs_ls])),
                    "Scene@1": float(np.mean([r["scene_at_1"] for r in recs_ls])),
                    "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in recs_ls])),
                    "margin": float(np.mean([r["margin"] for r in recs_ls])),
                }
            late_dict["sham_rand4_mask"] = late_sham
            layer_results[f"cumulative_{late_tag}"] = late_dict

    else:
        # clip4cir non-Q-Former anchoring control: baseline, vis_zero (native_txt_tower), combiner_mlp_zero, combiner_convex_zero
        layer_results = {}
        norm_distributions = {"note": "CLIP4Cir has no Q-Former; provides vis_zero and combiner branch anchoring controls."}
        qf_base = mh.encode_queries(q_imgs, q_txts, mode="multimodal", bs=batch_size, num_workers=2)
        s_base = mh.score_matrix(qf_base, gal_feats, q_chunk=64, c_chunk=4096)
        base_recs = _eval_scores_to_records(s_base, items, c_ids, c_idx, c_stems, "baseline", "clip", None)
        all_records.extend(base_recs)

        write_heartbeat(hb_path, f"j06_{model_key}", "clip4cir_vis_zero", 2, 4)
        qf_vz = mh.encode_queries(q_imgs, q_txts, mode="native_txt_tower", bs=batch_size, num_workers=2)
        s_vz = mh.score_matrix(qf_vz, gal_feats, q_chunk=64, c_chunk=4096)
        vz_recs = _eval_scores_to_records(s_vz, items, c_ids, c_idx, c_stems, "vis_zero", "clip", None)
        all_records.extend(vz_recs)

        # Combiner branch ablations matching Combiner.combine_features formula
        write_heartbeat(hb_path, f"j06_{model_key}", "clip4cir_combiner_splits", 3, 4)
        from torch.utils.data import DataLoader
        from workbench.probes.model_adapter import _PairListDataset

        comb = mh.extra["combiner"]
        clip_m = mh.model
        clip_mod = mh.extra["clip_mod"]
        ds_p = _PairListDataset(q_imgs, q_txts, mh.preprocess)
        dl_p = DataLoader(ds_p, batch_size=batch_size, shuffle=False, num_workers=2)
        im_f_l, tx_f_l = [], []
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=dev.type == "cuda"):
            for bi, bt in dl_p:
                bi = bi.to(dev)
                toks = clip_mod.tokenize(list(bt), context_length=77, truncate=True).to(dev)
                im_f_l.append(clip_m.encode_image(bi).float())
                tx_f_l.append(clip_m.encode_text(toks).float())
        im_f = torch.cat(im_f_l, dim=0)
        tx_f = torch.cat(tx_f_l, dim=0)
        with torch.no_grad():
            txt_p = F.dropout(F.relu(comb.text_projection_layer(tx_f)), p=0.5, training=False)
            img_p = F.dropout(F.relu(comb.image_projection_layer(im_f)), p=0.5, training=False)
            raw_cat = torch.cat((txt_p, img_p), -1)
            mlp_res = comb.output_layer(F.dropout(F.relu(comb.combiner_layer(raw_cat)), p=0.5, training=False))
            dyn = comb.dynamic_scalar(raw_cat)
            convex_only = F.normalize(dyn * tx_f + (1.0 - dyn) * im_f, dim=-1).cpu()
            mlp_only = F.normalize(mlp_res, dim=-1).cpu()

        for cname, q_f in (("combiner_mlp_zero", convex_only), ("combiner_convex_zero", mlp_only)):
            sc = mh.score_matrix(q_f, gal_feats, q_chunk=64, c_chunk=4096)
            recs = _eval_scores_to_records(sc, items, c_ids, c_idx, c_stems, cname, "combiner", None)
            all_records.extend(recs)
            layer_results[cname] = {
                "R@1": float(np.mean([r["r1"] for r in recs])),
                "R@10": float(np.mean([r["r10"] for r in recs])),
                "Scene@1": float(np.mean([r["scene_at_1"] for r in recs])),
                "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in recs])),
                "margin": float(np.mean([r["margin"] for r in recs])),
            }
        layer_results["baseline"] = {
            "R@1": float(np.mean([r["r1"] for r in base_recs])),
            "R@10": float(np.mean([r["r10"] for r in base_recs])),
            "Scene@1": float(np.mean([r["scene_at_1"] for r in base_recs])),
            "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in base_recs])),
            "margin": float(np.mean([r["margin"] for r in base_recs])),
        }
        layer_results["vis_zero"] = {
            "R@1": float(np.mean([r["r1"] for r in vz_recs])),
            "R@10": float(np.mean([r["r10"] for r in vz_recs])),
            "Scene@1": float(np.mean([r["scene_at_1"] for r in vz_recs])),
            "ForcedWithinScene_R@1": float(np.mean([r["fws_r1"] for r in vz_recs])),
            "margin": float(np.mean([r["margin"] for r in vz_recs])),
        }

    atomic_write_jsonl(out_dir / f"j06_{model_key}_per_query.jsonl", all_records)
    atomic_write_json(out_dir / f"j06_{model_key}_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "model": model_key,
        "cohort_tags": cohort_tags,
        "n_unique_queries": len(items),
        "norm_distributions": norm_distributions,
        "layer_results": layer_results,
    })
    print(f"[J06-{model_key}] Completed ({len(all_records)} per-query records)", flush=True)


def _run_aggregate(run_root: Path) -> None:
    out_dir = run_root / "j06_qformer"
    models_out: Dict[str, Any] = {}
    pvals_family: List[float] = []
    fam_keys: List[Tuple[str, str]] = []

    for mk in ("conesep", "sprc"):
        pq_p = out_dir / f"j06_{mk}_per_query.jsonl"
        sum_p = out_dir / f"j06_{mk}_summary.json"
        if not pq_p.is_file():
            continue
        rows = read_jsonl(pq_p)
        by_key: Dict[Tuple[str, str, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            by_key[(str(r["condition"]), str(r["layer"]), int(r["seed"]))][str(r["query_id"])] = r
        qids = sorted(by_key[("baseline", "all", -1)].keys())
        gids = [str(by_key[("baseline", "all", -1)][q]["group_id"]) for q in qids]

        layers_agg: Dict[str, Any] = {}
        layer_names = sorted({r["layer"] for r in rows if r["condition"] in ("top4_norm_mask", "cumulative_late_top4")}, key=lambda x: (99 if str(x).startswith("late_") else int(x)))
        for lstr in layer_names:
            top_cond = "cumulative_late_top4" if str(lstr).startswith("late_") else "top4_norm_mask"
            shm_cond = "cumulative_late_sham" if str(lstr).startswith("late_") else "sham_rand4_mask"
            top_map = by_key[(top_cond, lstr, -1)]
            sham_maps = [by_key[(shm_cond, lstr, sd)] for sd in (42, 43, 44)]
            # Average sham across 3 paired seeds per query before cluster pairing
            contrasts: Dict[str, Any] = {}
            for met in ("r1", "r10", "scene_at_1", "fws_r1", "margin"):
                vt = [float(top_map[q][met]) for q in qids]
                vs = [float(np.mean([sm[q][met] for sm in sham_maps])) for q in qids]
                contrasts[met] = paired_cluster_bootstrap_ci(vt, vs, gids, n_boot=DEFAULT_BOOT_N, seed=DEFAULT_BOOT_SEED)
            pvals_family.append(contrasts["fws_r1"]["p_value_two_sided"])
            fam_keys.append((mk, lstr))
            layers_agg[lstr] = contrasts
        models_out[mk] = {
            "summary_meta": read_json(sum_p).get("norm_distributions"),
            "layer_contrasts_top4_minus_sham": layers_agg,
        }

    fdr_res = bh_fdr(pvals_family, alpha=0.05) if pvals_family else {"q_values": [], "rejected": []}
    for (mk, lstr), qv, rej in zip(fam_keys, fdr_res["q_values"], fdr_res["rejected"]):
        models_out[mk]["layer_contrasts_top4_minus_sham"][lstr]["fws_r1"]["bh_q"] = qv
        models_out[mk]["layer_contrasts_top4_minus_sham"][lstr]["fws_r1"]["bh_rejected_005"] = rej

    c4_p = out_dir / "j06_clip4cir_summary.json"
    if c4_p.is_file():
        models_out["clip4cir"] = read_json(c4_p).get("layer_results")

    atomic_write_json(out_dir / "j06_aggregate_summary.json", {
        "protocol": PROTOCOL_VERSION,
        "timestamp_utc": utc_now_iso(),
        "models": models_out,
        "fdr_family": {"alpha": 0.05, "n_tests": len(fam_keys), "n_rejected": fdr_res.get("n_rejected", 0)},
        "conclusions": {
            "non_significant_note": "Statistical non-significance does NOT establish equivalence without a pre-specified equivalence bound contained inside the 95% CI.",
            "layernorm_note": "See norm_distributions CV & tie rate: near-uniform norms after LayerNorm reduce salience distinction of top-4 vs random-4.",
        },
    })
    print("[J06-AGG] Aggregated multi-layer Q-Former & CLIP4Cir contrasts.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="J06 Multi-Layer Q-Former Perturbation")
    ap.add_argument("--mode", choices=["worker", "aggregate"], required=True)
    ap.add_argument("--model", choices=["conesep", "sprc", "clip4cir"], default="conesep")
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    hb = os.environ.get("CIR_V4_HEARTBEAT_PATH")
    if args.mode == "worker":
        _run_worker(args.model, Path(args.run_root), batch_size=args.batch_size, hb_path=hb)
    else:
        _run_aggregate(Path(args.run_root))


if __name__ == "__main__":
    main()

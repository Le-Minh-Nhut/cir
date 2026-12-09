"""Mandatory fault-tolerance & scientific invariant test suite (T1-T5) for CIR One-Run v4."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch

REPO_ROOT = Path("/home/heheboiz/data/cir")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from workbench.probes_v3.v05_repaired_v3 import ResidualCombinerHead, load_v05_head_bundle  # noqa: E402
from workbench.probes_v4 import (  # noqa: E402
    CTL_PYTHON,
    PROTOCOL_VERSION,
    V3_DOCS_ROOT,
    atomic_save_npy,
    atomic_write_json,
    bh_fdr,
    holm_adjust,
    is_semantic_complete,
    paired_cluster_bootstrap_ci,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_query_seed,
)
from workbench.probes_v4.cache_validator import CacheValidator, GmeCacheKey  # noqa: E402
from workbench.probes_v4.evidence import _default_f01_f29_catalog  # noqa: E402
from workbench.probes_v4.j02_recompute import _spearman  # noqa: E402
from workbench.probes_v4.j07_probes import _auroc  # noqa: E402
from workbench.probes_v4.j11_v05_train import train_v05_head_loop  # noqa: E402
from workbench.probes_v4.specs import JobSpec, ResourceSpec  # noqa: E402
from workbench.probes_v4.supervisor import ProcessSupervisor, _pids_in_pgid, kill_process_group_cleanly  # noqa: E402


# ---------------------------------------------------------------------------
# T1: Mid-chunk interrupt + PGID orphan cleanup + exact resumable digest parity
# ---------------------------------------------------------------------------

def test_t1_mid_chunk_pgid_cleanup_and_exact_resume(tmp_path: Path) -> None:
    worker_py = tmp_path / "chunk_worker.py"
    worker_py.write_text(
        r"""
import json, subprocess, sys, time
from pathlib import Path

out_dir = Path(sys.argv[1])
spawn_child = bool(int(sys.argv[2]))
delay = float(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
chunks_dir = out_dir / "chunks"
chunks_dir.mkdir(exist_ok=True)

if spawn_child:
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])

items = [f"q_{i:03d}" for i in range(16)]
for c_idx, s in enumerate(range(0, 16, 4)):
    cp = chunks_dir / f"chunk_{c_idx}.json"
    if not cp.is_file():
        time.sleep(delay)
        cp.write_text(json.dumps([{"qid": qid, "score": idx * 0.125} for idx, qid in enumerate(items[s:s+4], start=s)]))

all_rows = []
for c_idx in range(4):
    all_rows.extend(json.loads((chunks_dir / f"chunk_{c_idx}.json").read_text()))
(out_dir / "merged.json").write_text(json.dumps(all_rows, indent=2))
""",
        encoding="utf-8",
    )

    # 1. Clean uninterrupted run
    clean_dir = tmp_path / "clean"
    r0 = subprocess.run([CTL_PYTHON, str(worker_py), str(clean_dir), "0", "0.0"], check=True)
    assert r0.returncode == 0
    clean_sha, _ = sha256_file(clean_dir / "merged.json")

    # 2. Run interrupted mid-chunk with child subprocess in same PGID
    res_dir = tmp_path / "resumed"
    proc = subprocess.Popen([CTL_PYTHON, str(worker_py), str(res_dir), "1", "0.35"], start_new_session=True)
    pgid = proc.pid
    # Wait until at least 1 chunk exists and < 4 chunks exist
    t_start = time.monotonic()
    while time.monotonic() - t_start < 5.0:
        if (res_dir / "chunks/chunk_0.json").is_file() and (res_dir / "chunks/chunk_1.json").is_file():
            break
        time.sleep(0.05)
    kill_process_group_cleanly(pgid, grace_sec=2.0)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    assert _pids_in_pgid(pgid) == [], "Orphan child process leaked inside PGID!"
    assert not (res_dir / "merged.json").is_file()

    # 3. Resume cleanly and verify exact query preservation & digest parity
    r1 = subprocess.run([CTL_PYTHON, str(worker_py), str(res_dir), "0", "0.0"], check=True)
    assert r1.returncode == 0
    res_rows = read_json(res_dir / "merged.json")
    assert [x["qid"] for x in res_rows] == [f"q_{i:03d}" for i in range(16)]
    res_sha, _ = sha256_file(res_dir / "merged.json")
    assert res_sha == clean_sha


# ---------------------------------------------------------------------------
# T2: Corrupt output rejection + GME config invalidation + label gate isolation
# ---------------------------------------------------------------------------

def test_t2_corruption_rejection_and_gme_cache_invalidation(tmp_path: Path) -> None:
    out_p = tmp_path / "bank.jsonl"
    out_p.write_text('{"episode_id": "ep1", "scores": [0.1, 0.2]}\n', encoding="utf-8")

    spec = JobSpec(
        job_id="t2_bank",
        group_id="T2",
        question="test",
        F_ids=["F04"],
        priority="P1",
        dependencies=[],
        input_hashes={"x": "1"},
        model="m",
        checkpoint="c",
        config={"k": 1},
        protocol=PROTOCOL_VERSION,
        cohort="c",
        label_gate="none",
        seed=42,
        resources=ResourceSpec(gpu=False, cpu_threads=1),
        command_argv=[CTL_PYTHON, "-c", "pass"],
        timeout_sec=10,
        heartbeat_sec=10,
        output_paths=[str(out_p)],
        output_schema={"bank.jsonl": ["episode_id", "scores"]},
        validators=["schema", "finiteness"],
        expected_rows={"exact": {"bank.jsonl": 1}},
        primary_metrics=["scores"],
        contrasts=[],
        code_paths=[str(Path(__file__))],
    )
    sha_orig, sz_orig = sha256_file(out_p)
    fp = CacheValidator.compute_job_fingerprint(spec, active_label_hash="none")
    stamp_p = tmp_path / "stamp.json"
    atomic_write_json(stamp_p, {
        "job_id": "t2_bank",
        "status": "completed",
        "fingerprint": fp,
        "outputs": [{"path": str(out_p), "sha256": sha_orig, "bytes": sz_orig}],
    })
    ok, _, _ = CacheValidator.verify_cached_job(spec, stamp_p, active_label_hash="none")
    assert ok

    # Label change must NOT invalidate label_gate="none" job
    ok_lbl, _, _ = CacheValidator.verify_cached_job(spec, stamp_p, active_label_hash="new_human_hash_999")
    assert ok_lbl

    # Corrupt 1 byte -> CacheValidator MUST reject reuse
    raw = out_p.read_text(encoding="utf-8")
    out_p.write_text(raw.replace("0.2", "0.9"), encoding="utf-8")
    ok_bad, reason, _ = CacheValidator.verify_cached_job(spec, stamp_p, active_label_hash="none")
    assert not ok_bad and "digest_mismatch" in reason

    # GME config invalidation: low=64 cache MUST reject max_image_tokens=256
    emb_p = tmp_path / "gal.npy"
    atomic_save_npy(emb_p, np.ones((4, 16), dtype=np.float16))
    es, eb = sha256_file(emb_p)
    ids = ["a", "b", "c", "d"]
    man_p = tmp_path / "gme_manifest.json"
    cfg_low = {"model_id": "gme", "hf_revision": "r1", "code_sha256": "abc", "min_image_tokens": 64, "max_image_tokens": 64, "preprocess_policy": "low64", "actual_compute_dtype": "bfloat16", "storage_dtype": "float16", "normalization": "l2", "scorer": "cosine", "instructions": {}}
    cfg_high = {**cfg_low, "max_image_tokens": 256, "preprocess_policy": "high256"}
    atomic_write_json(man_p, {"encoder_config": cfg_low, "n_items": 4, "ids_sha256": sha256_json(ids), "emb_sha256": es, "emb_bytes": eb})

    ok_g1, _ = GmeCacheKey.validate_manifest(man_p, cfg_low, expected_ids=ids, emb_npy_path=emb_p)
    ok_g2, r_g2 = GmeCacheKey.validate_manifest(man_p, cfg_high, expected_ids=ids, emb_npy_path=emb_p)
    assert ok_g1
    assert not ok_g2 and "max_image_tokens" in r_g2


# ---------------------------------------------------------------------------
# T3: Dependency isolation + always-run finalizer + non-complete status hygiene
# ---------------------------------------------------------------------------

def test_t3_dag_isolation_finalizer_and_status_hygiene(tmp_path: Path) -> None:
    for non_complete in ("ready", "ready_for_official_train", "dry_run", "proxy", "blocked_labels", "blocked_data", "blocked_dependency", "failed"):
        assert not is_semantic_complete(non_complete)
    assert is_semantic_complete("completed")
    assert is_semantic_complete("reused_verified")

    run_root = tmp_path / "v4_dag"
    marker_c = run_root / "c.json"
    marker_f = run_root / "final.json"

    jobs = [
        JobSpec(
            job_id="a_fail", group_id="A", question="q", F_ids=["F01"], priority="P0", dependencies=[],
            input_hashes={}, model="m", checkpoint="c", config={}, protocol=PROTOCOL_VERSION, cohort="c",
            label_gate="none", seed=42, resources=ResourceSpec(gpu=False, cpu_threads=1),
            command_argv=[CTL_PYTHON, "-c", "import sys; sys.exit(2)"], timeout_sec=15, heartbeat_sec=10,
            output_paths=[], output_schema={}, validators=[], expected_rows={}, primary_metrics=[], contrasts=[],
        ),
        JobSpec(
            job_id="b_descendant", group_id="B", question="q", F_ids=["F01"], priority="P1", dependencies=["a_fail"],
            input_hashes={}, model="m", checkpoint="c", config={}, protocol=PROTOCOL_VERSION, cohort="c",
            label_gate="none", seed=42, resources=ResourceSpec(gpu=False, cpu_threads=1),
            command_argv=[CTL_PYTHON, "-c", "pass"], timeout_sec=15, heartbeat_sec=10,
            output_paths=[], output_schema={}, validators=[], expected_rows={}, primary_metrics=[], contrasts=[],
        ),
        JobSpec(
            job_id="c_sibling", group_id="C", question="q", F_ids=["F02"], priority="P1", dependencies=[],
            input_hashes={}, model="m", checkpoint="c", config={}, protocol=PROTOCOL_VERSION, cohort="c",
            label_gate="none", seed=42, resources=ResourceSpec(gpu=False, cpu_threads=1),
            command_argv=[CTL_PYTHON, "-c", f"import json; from pathlib import Path; Path({str(marker_c)!r}).write_text(json.dumps({{'ok': True}}))"],
            timeout_sec=15, heartbeat_sec=10, output_paths=[str(marker_c)], output_schema={"c.json": ["ok"]},
            validators=["schema"], expected_rows={}, primary_metrics=[], contrasts=[],
        ),
        JobSpec(
            job_id="d_blocked_lbl", group_id="D", question="q", F_ids=["F04"], priority="H", dependencies=[],
            input_hashes={}, model="m", checkpoint="c", config={}, protocol=PROTOCOL_VERSION, cohort="c",
            label_gate="human_blind_v3", seed=42, resources=ResourceSpec(gpu=False, cpu_threads=1),
            command_argv=[CTL_PYTHON, "-c", f"import json; from pathlib import Path; p=Path({str(run_root / 'heartbeats/d_blocked_lbl.terminal.json')!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps({{'status':'blocked_labels','reason':'missing_human'}}))"],
            timeout_sec=15, heartbeat_sec=10, output_paths=[], output_schema={}, validators=[], expected_rows={}, primary_metrics=[], contrasts=[],
        ),
        JobSpec(
            job_id="z_final", group_id="J16", question="fin", F_ids=["F01"], priority="P0_FINAL", dependencies=[],
            input_hashes={}, model="m", checkpoint="c", config={}, protocol=PROTOCOL_VERSION, cohort="c",
            label_gate="none", seed=42, resources=ResourceSpec(gpu=False, cpu_threads=1),
            command_argv=[CTL_PYTHON, "-c", f"import json; from pathlib import Path; Path({str(marker_f)!r}).write_text(json.dumps({{'finalized': True}}))"],
            timeout_sec=15, heartbeat_sec=10, output_paths=[str(marker_f)], output_schema={"final.json": ["finalized"]},
            validators=["schema"], expected_rows={}, primary_metrics=[], contrasts=[], finalizer=True,
        ),
    ]

    sup = ProcessSupervisor(jobs=jobs, run_root=run_root, max_cpu_threads=4, min_free_disk_gb=0.1)
    statuses = sup.run()
    assert statuses["a_fail"] == "failed"
    assert statuses["b_descendant"] == "blocked_dependency"
    assert statuses["c_sibling"] == "completed"
    assert statuses["d_blocked_lbl"] == "blocked_labels"
    assert statuses["z_final"] == "completed"
    assert marker_f.is_file()


# ---------------------------------------------------------------------------
# T4: Real V05 training loop optimizer step + reload parity + interrupt resume
# ---------------------------------------------------------------------------

def test_t4_real_v05_training_loop_and_exact_resume(tmp_path: Path) -> None:
    """Explicit test-only synthetic embeddings verifying real optimizer step, reload parity, and exact checkpoint resume."""
    rng = np.random.default_rng(123)
    dim = 32
    colors = ("red", "blue")
    sleeves = ("short", "long")

    img_emb: Dict[str, np.ndarray] = {}
    truth_by_img: Dict[str, Dict[str, str]] = {}
    for ci, c in enumerate(colors):
        for si, s in enumerate(sleeves):
            for k in range(6):
                iid = f"test_only_img_{c}_{s}_{k}"
                v = np.zeros(dim, dtype=np.float32)
                v[ci * 4 : (ci + 1) * 4] = 1.0
                v[8 + si * 4 : 8 + (si + 1) * 4] = 1.0
                v += 0.1 * rng.normal(size=dim).astype(np.float32)
                v /= np.linalg.norm(v)
                img_emb[iid] = v
                truth_by_img[iid] = {"color": c, "sleeve_length": f"{s}_sleeves"}

    txt_emb: Dict[str, np.ndarray] = {}
    for lbl in ("is red", "is blue", "has short sleeves", "has long sleeves", "is red and has long sleeves", "is blue and has short sleeves"):
        tv = rng.normal(size=dim).astype(np.float32)
        tv /= np.linalg.norm(tv)
        txt_emb[lbl] = tv

    train_samples = [
        {"ref_id": "test_only_img_blue_short_0", "pos_id": f"test_only_img_{c}_{s}_{k}", "text": f"is {c}", "axis": "color", "value": c}
        for c in colors for s in sleeves for k in range(4)
    ]
    dev_eps = [{
        "episode_id": "ep_dev_0", "combination_id": "red+long_sleeves", "group_id": "g0",
        "ref_id": "test_only_img_blue_short_4",
        "pool_ids": ["test_only_img_red_long_4", "test_only_img_red_short_4", "test_only_img_blue_long_4", "test_only_img_blue_short_4"],
        "states": {"11": "test_only_img_red_long_4", "10": "test_only_img_red_short_4", "01": "test_only_img_blue_long_4", "00": "test_only_img_blue_short_4"},
        "text_AB": "is red and has long sleeves", "text_A": "is red", "text_B": "has long sleeves",
    }]
    test_eps = list(dev_eps)

    # 1. Full 6-epoch run
    full_dir = tmp_path / "v05_full"
    res_full = train_v05_head_loop(
        img_emb_by_id=img_emb, text_emb_by_text=txt_emb,
        train_samples=train_samples, dev_episodes=dev_eps, test_episodes=test_eps,
        truth_by_img=truth_by_img, out_dir=full_dir, model_name="clip4cir",
        seed=42, epochs=6, batch_size=8, lr=5e-3,
    )
    assert res_full["init_hash"] != res_full["final_hash"]
    assert res_full["total_exposures"] == 6 * len(train_samples)

    # Reload head bundle & verify predictions + config rejection
    bundle = load_v05_head_bundle(Path(res_full["bundle_path"]), expected_config={"model_name": "clip4cir", "seed": 42, "epochs": 6})
    head_re = ResidualCombinerHead(dim=dim, hidden=64)
    head_re.load_state_dict(bundle["state_dict"])
    head_re.eval()
    with torch.no_grad():
        rv_t = torch.from_numpy(img_emb["test_only_img_blue_short_4"]).unsqueeze(0)
        tv_t = torch.from_numpy(txt_emb["is red and has long sleeves"]).unsqueeze(0)
        q_out = head_re(rv_t, tv_t)
        assert torch.all(torch.isfinite(q_out))
    with pytest.raises(ValueError):
        load_v05_head_bundle(Path(res_full["bundle_path"]), expected_config={"seed": 99})

    # 2. Split 3 + 3 epoch interrupt & resume -> must match full 6-epoch run!
    part_dir = tmp_path / "v05_part"
    res_half = train_v05_head_loop(
        img_emb_by_id=img_emb, text_emb_by_text=txt_emb,
        train_samples=train_samples, dev_episodes=dev_eps, test_episodes=test_eps,
        truth_by_img=truth_by_img, out_dir=part_dir, model_name="clip4cir",
        seed=42, epochs=6, batch_size=8, lr=5e-3, stop_after_epoch=3,
    )
    assert len(res_half["dev_curve"]) == 3
    res_resumed = train_v05_head_loop(
        img_emb_by_id=img_emb, text_emb_by_text=txt_emb,
        train_samples=train_samples, dev_episodes=dev_eps, test_episodes=test_eps,
        truth_by_img=truth_by_img, out_dir=part_dir, model_name="clip4cir",
        seed=42, epochs=6, batch_size=8, lr=5e-3,
        resume_checkpoint=Path(res_half["resume_checkpoint_path"]),
    )
    assert res_resumed["total_steps"] == res_full["total_steps"]
    assert res_resumed["total_exposures"] == res_full["total_exposures"]
    assert res_resumed["final_hash"] == res_full["final_hash"]


# ---------------------------------------------------------------------------
# T5: Query-ID sham invariance, reference-subtraction ranking invariance & stats
# ---------------------------------------------------------------------------

def test_t5_sham_invariance_ranking_invariance_and_stats() -> None:
    # 1. Sham mask index invariance wrt query ordering / batch size
    qids = ["q_100", "q_001", "q_042", "q_777"]
    masks_fwd = {q: np.random.default_rng(stable_query_seed("conesep", 5, q, 42)).choice(32, size=4, replace=False).tolist() for q in qids}
    masks_rev = {q: np.random.default_rng(stable_query_seed("conesep", 5, q, 42)).choice(32, size=4, replace=False).tolist() for q in reversed(qids)}
    assert masks_fwd == masks_rev
    assert masks_fwd["q_001"] != np.random.default_rng(stable_query_seed("conesep", 5, "q_001", 43)).choice(32, size=4, replace=False).tolist()

    # 2. q^T(e_c - e_ref) == q^T e_c - constant -> strictly identical ranking!
    rng = np.random.default_rng(7)
    q = rng.normal(size=(64,))
    e_ref = rng.normal(size=(64,))
    gal = rng.normal(size=(50, 64))
    sc_raw = gal @ q
    sc_sub = (gal - e_ref[None, :]) @ q
    assert np.array_equal(np.argsort(-sc_raw), np.argsort(-sc_sub))

    # 3. Holm & BH monotonicity + paired cluster bootstrap
    pvals = [0.001, 0.02, 0.04, 0.50]
    hm = holm_adjust(pvals, alpha=0.05)
    bh = bh_fdr(pvals, alpha=0.05)
    assert hm["n_rejected"] <= bh["n_rejected"]
    assert all(0.0 <= q <= 1.0 for q in bh["q_values"])

    ci = paired_cluster_bootstrap_ci([1.0, 0.8, 0.9, 1.0], [0.2, 0.1, 0.2, 0.3], ["g1", "g1", "g2", "g2"], n_boot=1000, seed=42)
    assert ci["n_groups"] == 2 and ci["ci_low"] > 0.0


# ---------------------------------------------------------------------------
# T6: Heartbeat-stall retry + stale downstream cache invalidation
# ---------------------------------------------------------------------------

def test_t6_heartbeat_stall_retry_and_downstream_invalidation(tmp_path: Path) -> None:
    run_root = tmp_path / "v4_t6"
    marker_attempts = tmp_path / "attempts.txt"
    u_out = run_root / "u.json"
    d_out = run_root / "d.json"

    worker_u = tmp_path / "stall_once.py"
    worker_u.write_text(
        f"""
import json, time
from pathlib import Path
att = Path({str(marker_attempts)!r})
n = int(att.read_text()) if att.is_file() else 0
att.write_text(str(n + 1))
if n == 0:
    time.sleep(5.0)
Path({str(u_out)!r}).parent.mkdir(parents=True, exist_ok=True)
Path({str(u_out)!r}).write_text(json.dumps({{"ok": True, "attempt": n + 1}}))
""",
        encoding="utf-8",
    )

    jobs = [
        JobSpec(
            job_id="u_stall", group_id="U", question="u", F_ids=["F01"], priority="P0", dependencies=[],
            input_hashes={"v": "2"}, model="m", checkpoint="c", config={}, protocol=PROTOCOL_VERSION, cohort="c",
            label_gate="none", seed=42, resources=ResourceSpec(gpu=False, cpu_threads=1),
            command_argv=[CTL_PYTHON, str(worker_u)], timeout_sec=10, heartbeat_sec=1.2,
            output_paths=[str(u_out)], output_schema={"u.json": ["ok"]}, validators=["schema"],
            expected_rows={}, primary_metrics=[], contrasts=[], code_paths=[str(worker_u)],
        ),
        JobSpec(
            job_id="d_child", group_id="D", question="d", F_ids=["F01"], priority="P1", dependencies=["u_stall"],
            input_hashes={"v": "1"}, model="m", checkpoint="c", config={}, protocol=PROTOCOL_VERSION, cohort="c",
            label_gate="none", seed=42, resources=ResourceSpec(gpu=False, cpu_threads=1),
            command_argv=[CTL_PYTHON, "-c", f"import json; from pathlib import Path; Path({str(d_out)!r}).write_text(json.dumps({{'child_ran': True}}))"],
            timeout_sec=10, heartbeat_sec=10, output_paths=[str(d_out)], output_schema={"d.json": ["child_ran"]},
            validators=["schema"], expected_rows={}, primary_metrics=[], contrasts=[],
        ),
    ]

    # Seed valid stale cache for downstream d_child BEFORE upstream u_stall has run
    run_root.mkdir(parents=True, exist_ok=True)
    d_out.write_text('{"child_ran": false}\n', encoding="utf-8")
    d_sha, d_sz = sha256_file(d_out)
    atomic_write_json(run_root / "stamps/d_child.json", {
        "job_id": "d_child",
        "status": "completed",
        "fingerprint": CacheValidator.compute_job_fingerprint(jobs[1], active_label_hash="none"),
        "outputs": [{"path": str(d_out), "sha256": d_sha, "bytes": d_sz}],
    })

    sup = ProcessSupervisor(jobs=jobs, run_root=run_root, max_cpu_threads=2, min_free_disk_gb=0.1)
    statuses = sup.run()
    assert statuses["u_stall"] == "completed"
    # Even though d_child had a matching stamp, upstream u_stall re-ran so d_child MUST re-run (not reuse stale data)
    assert statuses["d_child"] == "completed"
    assert read_json(u_out)["attempt"] == 2
    assert read_json(d_out)["child_ran"] is True


# ---------------------------------------------------------------------------
# T7: Evidence catalog F01-F29 schema alignment & tie-aware rank metrics
# ---------------------------------------------------------------------------

def test_t7_evidence_f01_f29_catalog_and_rank_ties() -> None:
    st_path = V3_DOCS_ROOT / "cir_failure_status_f01_f29_v3.json"
    assert st_path.is_file(), f"Missing {st_path}"
    rows = _default_f01_f29_catalog(read_json(st_path))
    assert len(rows) == 29
    assert all(r["v3_evidence_status"] != "unknown" for r in rows)
    assert any("Negation" in r["title"] for r in rows)
    assert all(r["denominator"] != "see_v4_evidence" for r in rows)

    # Tied AUROC must equal 0.5 exactly when all scores tie
    auroc_tie = _auroc(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert abs(auroc_tie - 0.5) < 1e-12

    # Tied Spearman must equal 1.0 when rankings with ties agree strictly
    sp_tie = _spearman([1.0, 2.0, 2.0, 4.0, 5.0], [10.0, 30.0, 30.0, 40.0, 50.0])
    assert sp_tie is not None and abs(sp_tie - 1.0) < 1e-12


def test_t8_j07_logreg_imbalanced_separable() -> None:
    """T8: Balanced L-BFGS-B L2 logreg recovers strong separation on 6%-positive data."""
    from workbench.probes_v4.j07_probes import _auroc, _balanced_acc, _fit_l2_logreg, _predict_l2_logreg

    rng = np.random.default_rng(123)
    n, d = 600, 64
    X = rng.normal(0.0, 1.0, size=(n, d))
    signal = X[:, 0] + 0.8 * X[:, 1] - 0.6 * X[:, 2]
    thr = float(np.quantile(signal, 0.94))
    y = (signal >= thr).astype(np.int32)
    X[y == 1, :3] += 2.0
    X_tr, y_tr = X[:400], y[:400]
    X_te, y_te = X[400:], y[400:]

    params = _fit_l2_logreg(X_tr, y_tr, C=1.0)
    probs = _predict_l2_logreg(X_te, *params)
    bal_acc = _balanced_acc(y_te, probs)
    auroc = _auroc(y_te, probs)
    assert bal_acc > 0.90, f"expected bal_acc > 0.90, got {bal_acc}"
    assert auroc > 0.95, f"expected auroc > 0.95, got {auroc}"


# ---------------------------------------------------------------------------
# T9: Full-tensor _state_hash tail sensitivity, shape/dtype & bfloat16
# ---------------------------------------------------------------------------

def test_t9_state_hash_full_tensor_tail_sensitivity() -> None:
    from workbench.probes_v4.j12_v06_train import _state_hash

    rng = torch.Generator().manual_seed(7)
    big = torch.randn((256, 256), generator=rng, dtype=torch.float32)  # 262,144 bytes >> 4096
    big_tail_mut = big.clone()
    big_tail_mut[250, 200] += 1e-3  # Byte offset > 256,000 (well beyond byte 4096)

    assert _state_hash({"w": big}) != _state_hash({"w": big_tail_mut})
    assert _state_hash({"clip": {"w": big}, "comb": {"b": torch.zeros(4)}}) != _state_hash(
        {"clip": {"w": big_tail_mut}, "comb": {"b": torch.zeros(4)}}
    )
    # Shape, dtype, empty tensor, and bfloat16 support
    flat = big.reshape(-1)
    assert _state_hash({"w": big}) != _state_hash({"w": flat})
    assert _state_hash({"w": big}) != _state_hash({"w": big.half()})
    bf = torch.ones((64, 64), dtype=torch.bfloat16)
    bf_mut = bf.clone()
    bf_mut[63, 63] = 2.0
    assert _state_hash({"bf": bf}) != _state_hash({"bf": bf_mut})
    assert isinstance(_state_hash({"empty": torch.empty(0, dtype=torch.float32)}), str)

    # 0-D scalar tensors (e.g., CLIP logit_scale, BatchNorm num_batches_tracked)
    for dt, v1, v2 in [
        (torch.float32, 2.5, 3.5),
        (torch.int64, 7, 8),
        (torch.bfloat16, 1.25, 2.25),
        (torch.bool, True, False),
    ]:
        s1 = torch.tensor(v1, dtype=dt)
        s2 = torch.tensor(v2, dtype=dt)
        assert s1.ndim == 0 and s1.shape == ()
        assert _state_hash({"s": s1}) != _state_hash({"s": s2})
    assert _state_hash({"s": torch.tensor(2.5, dtype=torch.float32)}) != _state_hash({"s": torch.tensor([2.5], dtype=torch.float32)})

    class _MiniCLIPWithScalar(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logit_scale = torch.nn.Parameter(torch.tensor(4.60517, dtype=torch.float32))
            self.bn = torch.nn.BatchNorm2d(2)
            self.proj = torch.nn.Linear(4, 2)

    sd1 = _MiniCLIPWithScalar().state_dict()
    sd2 = {k: v.clone() for k, v in sd1.items()}
    sd2["logit_scale"] = torch.tensor(4.99, dtype=torch.float32)
    assert _state_hash(sd1) != _state_hash(sd2)


# ---------------------------------------------------------------------------
# T10: J14 strict human-label gate, proxy refusal, and direct-label ingest CLI
# ---------------------------------------------------------------------------

def test_t10_j14_human_label_gate_and_ingest(tmp_path: Path) -> None:
    rr = tmp_path / "j14_run"
    missing_p = tmp_path / "does_not_exist.json"
    r0 = subprocess.run(
        [CTL_PYTHON, "-m", "workbench.probes_v4.j14_weak_data_probes", "--run-root", str(rr), "--direct-labels-path", str(missing_p), "--skip-descriptive"],
        cwd=str(REPO_ROOT), check=True,
    )
    assert r0.returncode == 0
    assert read_json(rr / "j14_weak_data/j14_weak_data_summary.json")["status"] == "blocked_labels"
    assert read_json(rr / "heartbeats/j14_weak_data_probes.terminal.json")["status"] == "blocked_labels"

    # Non-human VLM proxy MUST be refused
    proxy_p = tmp_path / "proxy_direct.json"
    atomic_write_json(proxy_p, {"label_source": "proxy_vlm_judge_tiered", "adjudication_complete": True, "failures": {"F23": []}})
    subprocess.run(
        [CTL_PYTHON, "-m", "workbench.probes_v4.j14_weak_data_probes", "--run-root", str(rr), "--direct-labels-path", str(proxy_p), "--skip-descriptive"],
        cwd=str(REPO_ROOT), check=True,
    )
    s_proxy = read_json(rr / "j14_weak_data/j14_weak_data_summary.json")
    assert s_proxy["status"] == "blocked_labels"
    assert s_proxy["direct_labels_ingest"]["status"] == "refused_non_human_label_source"

    def _mk_items(n: int) -> List[Dict[str, object]]:
        return [
            {"item_id": f"i_{k}", "group_id": f"g_{k // 2}", "model_hits": {"clip4cir": 1 if k % 3 == 0 else 0}, "control_hits": {"clip4cir": 1 if k % 2 == 0 else 0}}
            for k in range(n)
        ]

    # Partial human direct labels (2/5) -> computes those 2 while keeping overall blocked_labels
    part_p = tmp_path / "human_partial.json"
    atomic_write_json(part_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F23": _mk_items(20), "F09": _mk_items(20)},
    })
    subprocess.run(
        [CTL_PYTHON, "-m", "workbench.probes_v4.j14_weak_data_probes", "--run-root", str(rr), "--direct-labels-path", str(part_p), "--skip-descriptive"],
        cwd=str(REPO_ROOT), check=True,
    )
    s_part = read_json(rr / "j14_weak_data/j14_weak_data_summary.json")
    assert s_part["status"] == "blocked_labels"
    assert "F23" in s_part["direct_human_metrics"] and "F09" in s_part["direct_human_metrics"]
    assert s_part["direct_human_metrics"]["F23"]["models"]["clip4cir"]["ci_high"] >= s_part["direct_human_metrics"]["F23"]["models"]["clip4cir"]["ci_low"]

    # Complete human direct labels (5/5) -> completed + clears terminal block
    full_p = tmp_path / "human_full.json"
    atomic_write_json(full_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {fid: _mk_items(20) for fid in ("F23", "F09", "F24", "F21", "F13")},
    })
    subprocess.run(
        [CTL_PYTHON, "-m", "workbench.probes_v4.j14_weak_data_probes", "--run-root", str(rr), "--direct-labels-path", str(full_p), "--skip-descriptive"],
        cwd=str(REPO_ROOT), check=True,
    )
    s_full = read_json(rr / "j14_weak_data/j14_weak_data_summary.json")
    assert s_full["status"] == "completed"
    assert not (rr / "heartbeats/j14_weak_data_probes.terminal.json").is_file()


def test_t10b_j14_strict_validation_regressions(tmp_path: Path) -> None:
    from workbench.probes_v4.j14_weak_data_probes import ingest_direct_human_labels

    def _valid_item(i: int, *, include_ctrl: bool = True, hit_a: int = 1, hit_b: int = 0) -> Dict[str, object]:
        row: Dict[str, object] = {
            "item_id": f"id_{i}",
            "group_id": f"grp_{i % 4}",
            "model_hits": {"clip4cir": hit_a, "conesep": hit_b},
        }
        if include_ctrl:
            row["control_hits"] = {"clip4cir": 0, "conesep": 0}
        return row

    base_out = tmp_path / "j14_out"
    base_out.mkdir(parents=True, exist_ok=True)

    # 1) 19 empty dicts + 1 valid row MUST stay blocked
    sparse_p = tmp_path / "sparse.json"
    atomic_write_json(sparse_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F23": [{} for _ in range(19)] + [_valid_item(0, include_ctrl=False)]},
    })
    r_sparse = ingest_direct_human_labels(sparse_p)
    assert r_sparse["by_failure"] == {}
    assert "F23" in r_sparse["rejected_failures"]

    # 2) Duplicate item_id -> rejected
    dup_p = tmp_path / "dup.json"
    dup_items = [_valid_item(i, include_ctrl=False) for i in range(20)]
    dup_items[5]["item_id"] = "id_0"
    atomic_write_json(dup_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F23": dup_items},
    })
    assert ingest_direct_human_labels(dup_p)["by_failure"] == {}

    # 3) Missing group_id (no synthetic fallback allowed) -> rejected
    nogrp_p = tmp_path / "nogrp.json"
    nogrp_items = [_valid_item(i, include_ctrl=False) for i in range(20)]
    del nogrp_items[3]["group_id"]
    atomic_write_json(nogrp_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F23": nogrp_items},
    })
    assert ingest_direct_human_labels(nogrp_p)["by_failure"] == {}

    # 4) Out-of-domain / non-finite / bool / string hits (hit=7, NaN, bool, 0.5, -1) -> rejected
    for bad_val in (7, -1, 0.5, True, "1", float("nan")):
        bad_items = [_valid_item(i, include_ctrl=False) for i in range(20)]
        bad_items[0]["model_hits"] = {"clip4cir": bad_val}
        bad_p = tmp_path / f"bad_{type(bad_val).__name__}.json"
        if isinstance(bad_val, float) and bad_val != bad_val:
            bad_p.write_text('{"label_source": "human_blind_dual_adjudicated", "adjudication_complete": true, "failures": {"F23": [{"item_id": "x0", "group_id": "g0", "model_hits": {"clip4cir": NaN}}]}}')
        else:
            atomic_write_json(bad_p, {
                "label_source": "human_blind_dual_adjudicated",
                "adjudication_complete": True,
                "failures": {"F23": bad_items},
            })
        assert ingest_direct_human_labels(bad_p)["by_failure"] == {}

    # 5) Per-model count check: clip4cir has 20 valid items across 2 groups, conesep only 5 (<20) -> rejected
    unbal_p = tmp_path / "unbal.json"
    unbal_items = []
    for i in range(20):
        mh = {"clip4cir": 1} if i >= 5 else {"clip4cir": 1, "conesep": 0}
        unbal_items.append({"item_id": f"u_{i}", "group_id": f"g_{i % 3}", "model_hits": mh})
    atomic_write_json(unbal_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F23": unbal_items},
    })
    r_unbal = ingest_direct_human_labels(unbal_p)
    assert r_unbal["by_failure"] == {}
    assert any("conesep:insufficient_valid_items:5<20" in e for e in r_unbal["rejected_failures"]["F23"]["validation_errors"])

    # 6) Paired-control enforcement on F13 (missing control_hits / partial control_hits) & orphan control_hits on F23
    f13_no_ctrl_p = tmp_path / "f13_no_ctrl.json"
    atomic_write_json(f13_no_ctrl_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F13": [_valid_item(i, include_ctrl=False) for i in range(20)]},
    })
    assert ingest_direct_human_labels(f13_no_ctrl_p)["by_failure"] == {}

    f13_partial_ctrl_p = tmp_path / "f13_partial_ctrl.json"
    f13_partial = [_valid_item(i, include_ctrl=True) for i in range(20)]
    f13_partial[2]["control_hits"] = {"clip4cir": 0}
    atomic_write_json(f13_partial_ctrl_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F13": f13_partial},
    })
    assert ingest_direct_human_labels(f13_partial_ctrl_p)["by_failure"] == {}

    f23_orphan_ctrl_p = tmp_path / "f23_orphan_ctrl.json"
    f23_orphan = [_valid_item(i, include_ctrl=False) for i in range(20)]
    f23_orphan[0]["control_hits"] = {"sprc": 0}
    atomic_write_json(f23_orphan_ctrl_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F23": f23_orphan},
    })
    assert ingest_direct_human_labels(f23_orphan_ctrl_p)["by_failure"] == {}

    # 7) Valid F23 accepted cleanly while others absent -> by_failure has ['F23'], run_j14 remains blocked_labels
    good_p = tmp_path / "good_f23_only.json"
    atomic_write_json(good_p, {
        "label_source": "human_blind_dual_adjudicated",
        "adjudication_complete": True,
        "failures": {"F23": [_valid_item(i, include_ctrl=False) for i in range(20)]},
    })
    r_good = ingest_direct_human_labels(good_p)
    assert list(r_good["by_failure"].keys()) == ["F23"]
    assert r_good["by_failure"]["F23"]["n_items"] == 20
    rr_partial = tmp_path / "j14_partial_good"
    subprocess.run(
        [CTL_PYTHON, "-m", "workbench.probes_v4.j14_weak_data_probes", "--run-root", str(rr_partial), "--direct-labels-path", str(good_p), "--skip-descriptive"],
        cwd=str(REPO_ROOT), check=True,
    )
    assert read_json(rr_partial / "j14_weak_data/j14_weak_data_summary.json")["status"] == "blocked_labels"


# ---------------------------------------------------------------------------
# T11: J11 real official entry point (--mode train_official) LOO, proxy gate & resume
# ---------------------------------------------------------------------------

def test_t11_j11_official_entrypoint_loo_and_resume(tmp_path: Path) -> None:
    from workbench.probes_v4.j11_v05_train import run_train_official

    rng = np.random.default_rng(314)
    dim = 16
    colors = ("black", "red", "blue")
    sleeves = ("long_sleeve", "short_sleeve")

    # Separate disjoint image pools for train / dev / test_seen / test_unseen -> zero_leakage_certified=True
    def _vec(ci: int, si: int) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        v[ci * 3 : ci * 3 + 3] = 1.0
        v[9 + si * 3 : 9 + si * 3 + 3] = 1.0
        v += 0.05 * rng.normal(size=dim).astype(np.float32)
        return (v / np.linalg.norm(v)).astype(np.float16)

    img_ids: List[str] = []
    img_embs_list: List[np.ndarray] = []
    items_truth: Dict[str, Dict[str, object]] = {}

    # 12 train images (blue/black x short_sleeve + blue/red x short_sleeve; NO black+long_sleeve or red+long_sleeve in train!)
    tr_single = []
    for k in range(4):
        ref_i = f"tr_ref_{k}"
        pos_c = f"tr_red_{k}"
        neg_c = f"tr_blk_{k}"
        for iid, ci, si, col, slv in [
            (ref_i, 2, 1, "blue", "short_sleeve"),
            (pos_c, 1, 1, "red", "short_sleeve"),
            (neg_c, 0, 0 if False else 1, "black", "short_sleeve"),
        ]:
            img_ids.append(iid)
            img_embs_list.append(_vec(ci, si))
            items_truth[f"slot_{iid}"] = {
                "episode_id": f"ep_tr_{k}",
                "combination_id": "blue+short_sleeve",
                "candidates_by_id": {
                    iid: {"verified_truth": {"color": col, "sleeve_length": slv, "pattern": "solid"}}
                },
            }
        tr_single.append({"episode_id": f"ep_tr_{k}", "attr_type": "color", "attr_val": "red", "ref_id": ref_i, "pos_id": pos_c, "neg_id": neg_c, "text": "is red"})

    # Add long_sleeve single training examples on neutral blue color (disjoint images)
    for k in range(2):
        ref_i = f"tr_sref_{k}"
        pos_s = f"tr_blong_{k}"
        neg_s = f"tr_bshrt_{k}"
        for iid, ci, si, slv in [(ref_i, 2, 1, "short_sleeve"), (pos_s, 2, 0, "long_sleeve"), (neg_s, 2, 1, "short_sleeve")]:
            img_ids.append(iid)
            img_embs_list.append(_vec(ci, si))
            items_truth[f"slot_{iid}"] = {
                "episode_id": f"ep_ts_{k}",
                "combination_id": "blue+short_sleeve",
                "candidates_by_id": {
                    iid: {"verified_truth": {"color": "blue", "sleeve_length": slv, "pattern": "solid"}}
                },
            }
        tr_single.append({"episode_id": f"ep_ts_{k}", "attr_type": "sleeve_length", "attr_val": "long_sleeve", "ref_id": ref_i, "pos_id": pos_s, "neg_id": neg_s, "text": "has long_sleeve"})

    def _mk_eval_ep(prefix: str, col: str, slv: str, ci: int, si: int) -> Dict[str, object]:
        r_id = f"{prefix}_ref"
        p11 = f"{prefix}_11"
        p10 = f"{prefix}_10"
        p01 = f"{prefix}_01"
        p00 = f"{prefix}_00"
        specs = [(r_id, 2, 1, "blue", "short_sleeve"), (p11, ci, si, col, slv), (p10, ci, 1, col, "short_sleeve"), (p01, 2, si, "blue", slv), (p00, 2, 1, "blue", "short_sleeve")]
        cands = {}
        for iid, cc, ss, c_s, s_s in specs:
            img_ids.append(iid)
            img_embs_list.append(_vec(cc, ss))
            cands[iid] = {"verified_truth": {"color": c_s, "sleeve_length": s_s, "pattern": "solid"}}
        items_truth[f"ep_{prefix}"] = {
            "episode_id": f"ep_{prefix}",
            "combination_id": f"{col}+{slv}",
            "candidates_by_id": cands,
        }
        return {
            "episode_id": f"ep_{prefix}", "combination_key": f"color={col}__style={slv}",
            "combination_id": f"{col}+{slv}", "color": col, "style": slv, "group_id": f"g_{prefix}",
            "ref_id": r_id, "pool_ids": [p11, p10, p01, p00],
            "states": {"11": p11, "10": p10, "01": p01, "00": p00},
            "text_AB": f"is {col} and {slv}", "text_A": f"is {col}", "text_B": f"has {slv}",
        }

    dev_seen = [_mk_eval_ep("ds", "blue", "short_sleeve", 2, 1)]
    dev_unseen = [_mk_eval_ep("du", "red", "long_sleeve", 1, 0)]
    test_seen = [_mk_eval_ep("ts", "blue", "short_sleeve", 2, 1)]
    test_unseen = [
        _mk_eval_ep("tu_blk", "black", "long_sleeve", 0, 0),
        _mk_eval_ep("tu_red", "red", "long_sleeve", 1, 0),
    ]

    # Disjoint train_combo episodes exposing ONLY "blue+short_sleeve", plus held-out & leaky attempts to test filtering
    train_combo = []
    for k in range(3):
        r_tc = f"tc_ref_{k}"
        p_tc = f"tc_pos_{k}"
        for iid, ci, si in [(r_tc, 2, 1), (p_tc, 2, 1)]:
            img_ids.append(iid)
            img_embs_list.append(_vec(ci, si))
            items_truth[f"slot_{iid}"] = {
                "episode_id": f"ep_tc_{k}",
                "combination_id": "blue+short_sleeve",
                "candidates_by_id": {
                    iid: {"verified_truth": {"color": "blue", "sleeve_length": "short_sleeve", "pattern": "solid"}}
                },
            }
        train_combo.append({
            "episode_id": f"ep_tc_{k}",
            "combination_key": "color=blue__style=short_sleeve",
            "combination_id": "blue+short_sleeve",
            "color": "blue",
            "style": "short_sleeve",
            "group_id": f"g_tc_{k}",
            "ref_id": r_tc,
            "pos_id": p_tc,
            "text_A": "is blue",
            "text_B": "has short_sleeve",
        })
    train_combo.append({
        "episode_id": "ep_tc_heldout_blk",
        "combination_key": "color=black__style=long_sleeve",
        "combination_id": "black+long_sleeve",
        "color": "black",
        "style": "long_sleeve",
        "group_id": "g_tc_blk",
        "ref_id": "tr_ref_0",
        "pos_id": "tr_blk_0",
        "text_A": "is black",
        "text_B": "has long_sleeve",
    })
    train_combo.append({
        "episode_id": "ep_tc_leak_grp",
        "combination_key": "color=black__style=short_sleeve",
        "combination_id": "black+short_sleeve",
        "color": "black",
        "style": "short_sleeve",
        "group_id": "g_ts",
        "ref_id": "tr_ref_1",
        "pos_id": "tr_blk_1",
        "text_A": "is black",
        "text_B": "has short_sleeve",
    })

    v05_split_no_combo = {
        "unseen_test_keys": ["color=black__style=long_sleeve", "color=red__style=long_sleeve"],
        "unseen_dev_keys": ["color=red__style=long_sleeve"],
        "train_combo": [],
        "train_single": tr_single,
        "dev_seen": dev_seen,
        "dev_unseen": dev_unseen,
        "test_seen": test_seen,
        "test_unseen": test_unseen,
    }
    v05_split = {**v05_split_no_combo, "train_combo": train_combo}

    q_texts = [
        "is red", "is black", "is blue", "has long_sleeve", "has short_sleeve",
        "is black and long_sleeve", "is black and short_sleeve", "is red and long_sleeve", "is blue and short_sleeve",
    ]
    q_tx_embs = (rng.normal(size=(len(q_texts), dim)) / np.sqrt(dim)).astype(np.float16)
    fb_dir = tmp_path / "fb"
    fb_dir.mkdir(parents=True, exist_ok=True)
    np.savez(fb_dir / "clip4cir_v05_features.npz", img_ids=np.asarray(img_ids, dtype=object), img_emb=np.stack(img_embs_list), q_texts=np.asarray(q_texts, dtype=object), q_text_emb=q_tx_embs)

    # 1. Proxy label source MUST be blocked via real CLI entry point
    proxy_lbl = tmp_path / "proxy_lbl.json"
    atomic_write_json(proxy_lbl, {"label_source": "proxy_vlm_judge_tiered", "label_status": "proxy", "items": {}})
    rr_cli = tmp_path / "cli_proxy"
    r_cli = subprocess.run(
        [CTL_PYTHON, "-m", "workbench.probes_v4.j11_v05_train", "--mode", "train_official", "--run-root", str(rr_cli), "--human-labels-path", str(proxy_lbl)],
        cwd=str(REPO_ROOT), check=True,
    )
    assert r_cli.returncode == 0
    st_cli = read_json(rr_cli / "j11_v05/v05_official_train_status.json")
    assert st_cli["status"] == "blocked_labels" and st_cli["refused_non_human_label_source"] is True

    # 2. Valid verified human labels -> full uninterrupted 4-epoch 2-fold LOO
    human_lbl = tmp_path / "human_lbl.json"
    atomic_write_json(human_lbl, {"label_source": "human_blind_dual_adjudicated", "label_status": "verified_human", "items": items_truth})

    # 2a. Zero train_combo exposure -> fold_seen is EMPTY and unexposed test combos go to other_unseen
    zero_rr = tmp_path / "loo_zero_combo"
    res_zero = run_train_official(
        zero_rr, human_lbl, v05_split_override=v05_split_no_combo, feature_bank_dir=fb_dir,
        models=("clip4cir",), seeds=(42,), epochs=2, batch_size=2,
        loo_folds=("black+long_sleeve", "red+long_sleeve"),
    )
    assert res_zero["status"] == "completed" and len(res_zero["runs"]) == 2
    r_zero_blk = [r for r in res_zero["runs"] if r["fold_key"] == "black+long_sleeve"][0]
    assert r_zero_blk["exposed_train_combos"] == []
    assert r_zero_blk["seen_combos"] == []
    assert r_zero_blk["n_test_seen"] == 0 and r_zero_blk["test_seen_exact_11"] is None
    assert r_zero_blk["other_unseen_combos"] == ["blue+short_sleeve", "red+long_sleeve"]
    assert r_zero_blk["n_test_other_unseen"] == 2

    # 2b. With train_combo exposing "blue+short_sleeve" and >=2 unseen combos: seen vs other_unseen separated strictly
    full_rr = tmp_path / "loo_full"
    res_full = run_train_official(
        full_rr, human_lbl, v05_split_override=v05_split, feature_bank_dir=fb_dir,
        models=("clip4cir",), seeds=(42,), epochs=4, batch_size=2,
        loo_folds=("black+long_sleeve", "red+long_sleeve"),
    )
    assert res_full["status"] == "completed" and len(res_full["runs"]) == 2
    by_fold = {r["fold_key"]: r for r in res_full["runs"]}
    for fk, exp_other in [("black+long_sleeve", ["red+long_sleeve"]), ("red+long_sleeve", ["black+long_sleeve"])]:
        rf = by_fold[fk]
        assert rf["exposed_train_combos"] == ["blue+short_sleeve"]
        assert rf["seen_combos"] == ["blue+short_sleeve"]
        assert rf["other_unseen_combos"] == exp_other
        assert rf["n_test_unseen"] == 1 and rf["n_test_seen"] == 1 and rf["n_test_other_unseen"] == 1
        assert rf["test_seen_exact_11"] is not None and rf["test_other_unseen_exact_11"] is not None
        da = rf["disjointness_audit"]
        assert da["heldout_not_in_train_exposure"] is True
        assert da["seen_subset_of_train_exposure"] is True
        assert da["other_unseen_disjoint_from_train_exposure"] is True
        assert da["train_eval_img_overlap"] == 0 and da["train_eval_group_overlap"] == 0
        assert da["unseen_vs_seen_group_overlap"] == 0 and da["unseen_vs_other_unseen_group_overlap"] == 0

    # 3. Interrupt after 2 epochs -> in_progress_resumable, then resume -> identical final hashes!
    part_rr = tmp_path / "loo_resume"
    res_half = run_train_official(
        part_rr, human_lbl, v05_split_override=v05_split, feature_bank_dir=fb_dir,
        models=("clip4cir",), seeds=(42,), epochs=4, batch_size=2, stop_after_epoch=2,
        loo_folds=("black+long_sleeve", "red+long_sleeve"),
    )
    assert res_half["status"] == "in_progress_resumable"
    assert all(r["completed_epochs"] == 2 and not r["completed"] for r in res_half["runs"])

    res_res = run_train_official(
        part_rr, human_lbl, v05_split_override=v05_split, feature_bank_dir=fb_dir,
        models=("clip4cir",), seeds=(42,), epochs=4, batch_size=2, stop_after_epoch=None,
        loo_folds=("black+long_sleeve", "red+long_sleeve"),
    )
    assert res_res["status"] == "completed"
    assert all(r["resumed_from_checkpoint"] and r["completed_epochs"] == 4 for r in res_res["runs"])
    assert [r["final_hash"] for r in res_res["runs"]] == [r["final_hash"] for r in res_full["runs"]]


# ---------------------------------------------------------------------------
# T12: Strict F14 gate rejects mean>=2pp when training-seed CI crosses zero
# ---------------------------------------------------------------------------

def test_t12_j12_strict_f14_gate_query_and_seed_variance(tmp_path: Path) -> None:
    from workbench.probes_v4.evidence import _j12_passes_2pp

    rr = tmp_path / "f14_gate"
    (rr / "j12_v06").mkdir(parents=True, exist_ok=True)
    # 2 models with delta>=0.02 & query ci_low>0, BUT sprc fails seed_t95_ci_low > 0 -> MUST NOT pass!
    atomic_write_json(rr / "j12_v06/j12_v06_aggregate_summary.json", {
        "paired_contrasts": {
            "conesep": {
                "fws_r1_stats": {
                    "seed_avg_query_cluster": {"delta": 0.040, "ci_low": 0.023, "ci_high": 0.057},
                    "training_seed": {"n_seeds": 3, "n_seeds_positive": 3, "seed_t95_ci_low": 0.021},
                }
            },
            "sprc": {
                "fws_r1_stats": {
                    "seed_avg_query_cluster": {"delta": 0.0226, "ci_low": 0.009, "ci_high": 0.036},
                    "training_seed": {"n_seeds": 3, "n_seeds_positive": 3, "seed_t95_ci_low": -0.0258},
                }
            },
        }
    })
    assert not _j12_passes_2pp(rr)

    # Now promote sprc seed_t95_ci_low > 0 -> 2/2 pass -> True
    d = read_json(rr / "j12_v06/j12_v06_aggregate_summary.json")
    d["paired_contrasts"]["sprc"]["fws_r1_stats"]["training_seed"]["seed_t95_ci_low"] = 0.005
    atomic_write_json(rr / "j12_v06/j12_v06_aggregate_summary.json", d)
    assert _j12_passes_2pp(rr)


# ---------------------------------------------------------------------------
# T13: Standalone zero-GPU reducer verify_v4 passes in export_only mode
# ---------------------------------------------------------------------------

def test_t13_verify_v4_independent_reducer() -> None:
    from workbench.probes_v4.verify_v4 import verify_v4_deliverables

    docs_dir = REPO_ROOT / "workbench/docs/reviews/20261206-cir-failure-confirmation-v4"
    rep = verify_v4_deliverables(docs_dir=docs_dir, export_only=True)
    assert rep["total_errors"] == 0, f"verify_v4 errors: {rep['errors']}"

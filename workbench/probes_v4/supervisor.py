"""Fault-tolerant DAG supervisor with GPU global lock, 10-thread CPU budget, heartbeats, PGID cleanup, and OOM ladder."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from workbench.probes_v4 import (
    MAX_TOTAL_CPU_THREADS,
    MIN_FREE_DISK_GB,
    REPO_ROOT,
    RUN_ID,
    RUN_ROOT,
    append_jsonl_fsync,
    atomic_write_json,
    check_disk_free_gb,
    read_json,
    sha256_file,
    utc_now_iso,
)
from workbench.probes_v4.cache_validator import CacheValidator
from workbench.probes_v4.specs import DependencyResolver, JobSpec

OOM_MARKERS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "OutOfMemoryError",
    "CUBLAS_STATUS_ALLOC_FAILED",
)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pids_in_pgid(pgid: int) -> List[int]:
    """Return active non-zombie PIDs belonging to process group `pgid` using ps."""
    try:
        r = subprocess.run(
            ["ps", "-eo", "pid,pgid,stat", "--no-headers"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out: List[int] = []
        for ln in r.stdout.splitlines():
            parts = ln.split()
            if (
                len(parts) >= 3
                and parts[0].isdigit()
                and parts[1].isdigit()
                and int(parts[1]) == int(pgid)
                and not parts[2].startswith("Z")
            ):
                out.append(int(parts[0]))
        return out
    except Exception:
        return []


def _gpu_pids_for_set(target_pids: Sequence[int]) -> List[int]:
    if not target_pids:
        return []
    tset = set(int(p) for p in target_pids)
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode != 0:
            return []
        found: List[int] = []
        for ln in r.stdout.splitlines():
            s = ln.strip()
            if s.isdigit() and int(s) in tset:
                found.append(int(s))
        return found
    except Exception:
        return []


def kill_process_group_cleanly(pgid: int, grace_sec: float = 8.0) -> None:
    """Terminate an owned process group cleanly and wait for GPU compute PIDs to exit."""
    if pgid <= 0:
        return
    tracked = set(_pids_in_pgid(pgid)) | {pgid}
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + float(grace_sec)
    while time.monotonic() < deadline:
        alive = _pids_in_pgid(pgid)
        if not alive:
            break
        time.sleep(0.25)
    else:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    # Wait briefly for GPU driver release and non-zombie PGID exit
    gpu_deadline = time.monotonic() + 20.0
    while time.monotonic() < gpu_deadline:
        if not _gpu_pids_for_set(list(tracked)) and not _pids_in_pgid(pgid):
            break
        time.sleep(0.5)


class ResourceScheduler:
    """Tracks active GPU lock and global CPU thread cap <= MAX_TOTAL_CPU_THREADS."""

    def __init__(self, run_root: Path, max_cpu_threads: int = MAX_TOTAL_CPU_THREADS):
        self.run_root = Path(run_root)
        self.max_cpu_threads = int(max_cpu_threads)
        self.lock_dir = self.run_root / "locks"
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_lock_path = self.lock_dir / "gpu.lock"
        self._gpu_fd: Optional[int] = None
        self.gpu_busy_by: Optional[str] = None
        self.active_cpu_by: Dict[str, int] = {}

    def total_active_cpu(self) -> int:
        return sum(self.active_cpu_by.values())

    def can_schedule(self, spec: JobSpec) -> bool:
        need_cpu = max(1, min(int(spec.resources.cpu_threads), self.max_cpu_threads))
        if self.total_active_cpu() + need_cpu > self.max_cpu_threads:
            return False
        if spec.resources.gpu and self.gpu_busy_by is not None:
            return False
        return True

    def acquire(self, spec: JobSpec, pgid_holder: Optional[int] = None) -> None:
        need_cpu = max(1, min(int(spec.resources.cpu_threads), self.max_cpu_threads))
        if spec.resources.gpu:
            fd = os.open(str(self.gpu_lock_path), os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            payload = {
                "job_id": spec.job_id,
                "supervisor_pid": os.getpid(),
                "worker_pgid": pgid_holder,
                "acquired_utc": utc_now_iso(),
            }
            os.write(fd, json.dumps(payload).encode("utf-8"))
            self._gpu_fd = fd
            self.gpu_busy_by = spec.job_id
        self.active_cpu_by[spec.job_id] = need_cpu

    def release(self, spec: JobSpec) -> None:
        self.active_cpu_by.pop(spec.job_id, None)
        if spec.resources.gpu and self.gpu_busy_by == spec.job_id:
            self.gpu_busy_by = None
            if self._gpu_fd is not None:
                try:
                    os.ftruncate(self._gpu_fd, 0)
                    fcntl.flock(self._gpu_fd, fcntl.LOCK_UN)
                finally:
                    os.close(self._gpu_fd)
                    self._gpu_fd = None

    def update_gpu_holder(self, spec: JobSpec, pgid_holder: int) -> None:
        if spec.resources.gpu and self._gpu_fd is not None:
            os.lseek(self._gpu_fd, 0, os.SEEK_SET)
            os.ftruncate(self._gpu_fd, 0)
            payload = {
                "job_id": spec.job_id,
                "supervisor_pid": os.getpid(),
                "worker_pgid": int(pgid_holder),
                "acquired_utc": utc_now_iso(),
            }
            os.write(self._gpu_fd, json.dumps(payload).encode("utf-8"))

    def build_subprocess_env(self, spec: JobSpec) -> Dict[str, str]:
        env = dict(os.environ)
        # Keep intra-op BLAS/PyTorch threads strictly bounded inside the 10-thread global budget
        thr = "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "TORCH_NUM_THREADS",
        ):
            env[k] = thr
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["CIR_V4_RUN_ROOT"] = str(self.run_root)
        env["CIR_V4_JOB_ID"] = spec.job_id
        try:
            from workbench.probes.cohort import MODEL_BY_KEY
            mspec = MODEL_BY_KEY.get(str(spec.model))
            if mspec is not None and mspec.pythonpath:
                env["PYTHONPATH"] = mspec.pythonpath
        except Exception:
            pass
        return env


class _ActiveJob:
    def __init__(
        self,
        spec: JobSpec,
        proc: subprocess.Popen,
        log_fp: Any,
        log_path: Path,
        hb_path: Path,
        attempt: int,
        argv: List[str],
    ):
        self.spec = spec
        self.proc = proc
        self.pgid = int(proc.pid)
        self.log_fp = log_fp
        self.log_path = log_path
        self.hb_path = hb_path
        self.attempt = attempt
        self.argv = argv
        self.started_mono = time.monotonic()
        self.started_utc = utc_now_iso()
        self.last_hb_mono = self.started_mono
        self.last_hb_mtime = 0.0
        self.killed_reason: Optional[str] = None


class ProcessSupervisor:
    """DAG-aware fault-tolerant process supervisor for CIR One-Run v4."""

    def __init__(
        self,
        jobs: Sequence[JobSpec],
        run_root: Path = RUN_ROOT,
        max_cpu_threads: int = MAX_TOTAL_CPU_THREADS,
        min_free_disk_gb: float = MIN_FREE_DISK_GB,
        active_label_hash: str = "none",
        force_jobs: Optional[Sequence[str]] = None,
        max_hours: Optional[float] = None,
        cwd: Path = REPO_ROOT,
    ):
        self.run_root = Path(run_root)
        self.cwd = Path(cwd)
        self.resolver = DependencyResolver(jobs)
        self.ordered_jobs = self.resolver.ordered_jobs()
        self.scheduler = ResourceScheduler(self.run_root, max_cpu_threads=max_cpu_threads)
        self.min_free_disk_gb = float(min_free_disk_gb)
        self.active_label_hash = str(active_label_hash)
        self.force_jobs = set(force_jobs or [])
        self.max_hours = float(max_hours) if max_hours is not None else None

        for d in ("logs", "stamps", "heartbeats", "locks", "manifest", "report", "evidence_export"):
            (self.run_root / d).mkdir(parents=True, exist_ok=True)

        self.status_jsonl_path = self.run_root / "job_status.jsonl"
        self.queue_state_path = self.run_root / "queue_state.json"

        self.statuses: Dict[str, str] = {j.job_id: "pending" for j in self.ordered_jobs}
        self.reasons: Dict[str, str] = {}
        self.attempts: Dict[str, int] = {j.job_id: 0 for j in self.ordered_jobs}
        self.active: Dict[str, _ActiveJob] = {}
        self.start_wall_mono = time.monotonic()

    def _stamp_path(self, job_id: str) -> Path:
        return self.run_root / "stamps" / f"{job_id}.json"

    def _log_path(self, job_id: str) -> Path:
        return self.run_root / "logs" / f"{job_id}.log"

    def _hb_path(self, job_id: str) -> Path:
        return self.run_root / "heartbeats" / f"{job_id}.json"

    def _record_transition(self, job_id: str, status: str, reason: str = "", extra: Optional[Dict[str, Any]] = None) -> None:
        self.statuses[job_id] = status
        if reason:
            self.reasons[job_id] = reason
        ev: Dict[str, Any] = {
            "timestamp_utc": utc_now_iso(),
            "run_id": RUN_ID,
            "job_id": job_id,
            "status": status,
            "reason": reason,
            "attempt": self.attempts.get(job_id, 0),
        }
        if extra:
            ev.update(extra)
        append_jsonl_fsync(self.status_jsonl_path, ev)
        self._flush_queue_state()

    def _flush_queue_state(self) -> None:
        counts: Dict[str, int] = {}
        for st in self.statuses.values():
            counts[st] = counts.get(st, 0) + 1
        state = {
            "run_id": RUN_ID,
            "updated_utc": utc_now_iso(),
            "supervisor_pid": os.getpid(),
            "active_jobs": {
                jid: {
                    "pgid": aj.pgid,
                    "pid": aj.proc.pid,
                    "attempt": aj.attempt,
                    "started_utc": aj.started_utc,
                    "gpu": aj.spec.resources.gpu,
                    "cpu_threads": aj.spec.resources.cpu_threads,
                }
                for jid, aj in self.active.items()
            },
            "counts": counts,
            "statuses": self.statuses,
            "reasons": self.reasons,
        }
        atomic_write_json(self.queue_state_path, state)

    @staticmethod
    def _apply_oom_override(base_argv: List[str], ladder_entry: Dict[str, Any]) -> List[str]:
        argv = list(base_argv)
        for flag, val in ladder_entry.items():
            cli_flag = f"--{flag.replace('_', '-')}"
            if cli_flag in argv:
                idx = argv.index(cli_flag)
                if idx + 1 < len(argv):
                    argv[idx + 1] = str(val)
                else:
                    argv.append(str(val))
            else:
                argv.extend([cli_flag, str(val)])
        return argv

    @staticmethod
    def _tail_has_oom(log_path: Path, n_bytes: int = 16384) -> bool:
        if not log_path.is_file():
            return False
        try:
            with log_path.open("rb") as f:
                f.seek(0, os.SEEK_END)
                sz = f.tell()
                f.seek(max(0, sz - n_bytes), os.SEEK_SET)
                tail = f.read().decode("utf-8", errors="ignore")
            return any(m in tail for m in OOM_MARKERS)
        except Exception:
            return False

    def _preflight_cache_check(self, target_jobs: Sequence[JobSpec]) -> None:
        """Reuse strictly hash-verified cached jobs; disallow reuse if any dependency was not reused or is forced."""
        reused_set: set = set()
        for spec in target_jobs:
            if spec.finalizer or spec.job_id in self.force_jobs:
                continue
            non_reused_deps = [d for d in spec.dependencies if d not in reused_set]
            if non_reused_deps:
                self.reasons[spec.job_id] = f"not_reused:upstream_not_reused({','.join(non_reused_deps)})"
                continue
            can_reuse, reason, stamp = CacheValidator.verify_cached_job(
                spec,
                self._stamp_path(spec.job_id),
                active_label_hash=self.active_label_hash,
            )
            if can_reuse and stamp is not None:
                reused_set.add(spec.job_id)
                self._record_transition(spec.job_id, "reused_verified", reason=reason)
            else:
                self.reasons[spec.job_id] = f"not_reused:{reason}"

    def _spawn_job(self, spec: JobSpec, attempt: int, argv: List[str]) -> _ActiveJob:
        log_path = self._log_path(spec.job_id)
        hb_path = self._hb_path(spec.job_id)
        term_path = self.run_root / "heartbeats" / f"{spec.job_id}.terminal.json"
        if hb_path.exists():
            hb_path.unlink()
        if term_path.exists():
            term_path.unlink()
        env = self.scheduler.build_subprocess_env(spec)
        env["CIR_V4_HEARTBEAT_PATH"] = str(hb_path)
        self.scheduler.acquire(spec, pgid_holder=None)
        log_fp = log_path.open("a", encoding="utf-8")
        try:
            log_fp.write(f"\n=== [{utc_now_iso()}] START {spec.job_id} attempt={attempt} argv={argv} ===\n")
            log_fp.flush()
            proc = subprocess.Popen(
                argv,
                cwd=str(self.cwd),
                env=env,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                shell=False,
                start_new_session=True,
            )
            self.scheduler.update_gpu_holder(spec, proc.pid)
        except BaseException:
            log_fp.close()
            self.scheduler.release(spec)
            raise
        aj = _ActiveJob(
            spec=spec,
            proc=proc,
            log_fp=log_fp,
            log_path=log_path,
            hb_path=hb_path,
            attempt=attempt,
            argv=argv,
        )
        self.active[spec.job_id] = aj
        self._record_transition(spec.job_id, "running", reason=f"attempt={attempt}", extra={"pid": proc.pid, "pgid": aj.pgid})
        return aj

    def _handle_finished_job(self, aj: _ActiveJob, rc: int) -> Optional[str]:
        """Process job termination; return retry_reason if retry scheduled, else None."""
        spec = aj.spec
        jid = spec.job_id
        try:
            aj.log_fp.write(f"\n=== [{utc_now_iso()}] EXIT {jid} rc={rc} killed_reason={aj.killed_reason} ===\n")
            aj.log_fp.flush()
        finally:
            aj.log_fp.close()

        # Ensure entire PGID and GPU processes are cleaned up and child reaped
        kill_process_group_cleanly(aj.pgid, grace_sec=3.0)
        try:
            aj.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self.scheduler.release(spec)
        self.active.pop(jid, None)

        elapsed = round(time.monotonic() - aj.started_mono, 2)
        if aj.killed_reason is not None:
            # Timeout / heartbeat stall: allow 1 transient retry if configured? Better: do not retry wall timeout endlessly; retry stall once if attempts < 1
            if aj.killed_reason.startswith("heartbeat_stall") and aj.attempt < 1:
                return f"retry_{aj.killed_reason}"
            self._write_terminal_stamp(spec, "failed", aj.killed_reason, elapsed, [])
            self._record_transition(jid, "failed", reason=aj.killed_reason, extra={"elapsed_sec": elapsed, "rc": rc})
            return None

        # Check explicit worker-reported terminal state (e.g., blocked_labels, blocked_data) inside stamp/summary if rc == 0 or special exit
        stamp_p = self._stamp_path(jid)
        worker_status_file = self.run_root / "heartbeats" / f"{jid}.terminal.json"
        if rc == 0 and worker_status_file.is_file():
            try:
                wt = read_json(worker_status_file)
                w_st = wt.get("status")
                if w_st in ("blocked_labels", "blocked_data", "unsupported", "excluded_with_reason"):
                    w_reason = str(wt.get("reason", w_st))
                    self._write_terminal_stamp(spec, w_st, w_reason, elapsed, [])
                    self._record_transition(jid, w_st, reason=w_reason, extra={"elapsed_sec": elapsed, "rc": rc})
                    return None
            except Exception:
                pass

        if rc == 0:
            ok, val_reason, digests = CacheValidator.validate_all_outputs(spec)
            if ok:
                self._write_terminal_stamp(spec, "completed", "ok", elapsed, digests)
                self._record_transition(jid, "completed", reason="ok", extra={"elapsed_sec": elapsed, "n_outputs": len(digests)})
                return None
            # Validation failed -> non-transient semantic/schema bug; do NOT retry blindly
            self._write_terminal_stamp(spec, "failed", val_reason, elapsed, [])
            self._record_transition(jid, "failed", reason=f"output_validation_failed:{val_reason}", extra={"elapsed_sec": elapsed})
            return None

        # Non-zero exit: check OOM ladder
        is_oom = self._tail_has_oom(aj.log_path)
        if is_oom and aj.attempt < len(spec.oom_ladder):
            return f"oom_backoff_step_{aj.attempt + 1}"
        fail_reason = f"cuda_oom_exhausted_rc_{rc}" if is_oom else f"nonzero_exit_rc_{rc}"
        self._write_terminal_stamp(spec, "failed", fail_reason, elapsed, [])
        self._record_transition(jid, "failed", reason=fail_reason, extra={"elapsed_sec": elapsed, "rc": rc})
        return None

    def _write_terminal_stamp(
        self,
        spec: JobSpec,
        status: str,
        reason: str,
        elapsed_sec: float,
        outputs: List[Dict[str, Any]],
    ) -> None:
        fp = CacheValidator.compute_job_fingerprint(spec, active_label_hash=self.active_label_hash)
        payload = {
            "job_id": spec.job_id,
            "run_id": RUN_ID,
            "protocol": spec.protocol,
            "status": status,
            "reason": reason,
            "fingerprint": fp,
            "label_gate": spec.label_gate,
            "active_label_hash": self.active_label_hash if spec.label_gate != "none" else "label_independent",
            "elapsed_sec": elapsed_sec,
            "timestamp_utc": utc_now_iso(),
            "outputs": outputs,
        }
        atomic_write_json(self._stamp_path(spec.job_id), payload)

    def run(self, selected_ids: Optional[Sequence[str]] = None, on_finalize: Optional[Callable[[Dict[str, str]], None]] = None) -> Dict[str, str]:
        """Execute all eligible jobs in dependency order, always running finalizer at the end."""
        if selected_ids:
            wanted = set(selected_ids)
            # Include transitive ancestors so dependency closure is valid
            queue = list(self.ordered_jobs)
            closure = set(wanted)
            changed = True
            while changed:
                changed = False
                for j in queue:
                    if j.job_id in closure:
                        for d in j.dependencies:
                            if d not in closure:
                                closure.add(d)
                                changed = True
            target_jobs = [j for j in queue if j.job_id in closure or j.finalizer]
        else:
            target_jobs = list(self.ordered_jobs)

        non_final_jobs = [j for j in target_jobs if not j.finalizer]
        final_jobs = [j for j in target_jobs if j.finalizer]

        self._preflight_cache_check(non_final_jobs)
        pending_retries: Dict[str, Tuple[int, List[str]]] = {}

        try:
            while True:
                # 1. Propagate dependency blocks across non-finalizer jobs
                blocked_map = self.resolver.find_blocked_by_failure(self.statuses)
                for j in non_final_jobs:
                    if self.statuses[j.job_id] == "pending" and j.job_id in blocked_map:
                        self._write_terminal_stamp(j, "blocked_dependency", blocked_map[j.job_id], 0.0, [])
                        self._record_transition(j.job_id, "blocked_dependency", reason=blocked_map[j.job_id])

                # 2. Poll active jobs, check timeouts & heartbeats
                for jid, aj in list(self.active.items()):
                    rc = aj.proc.poll()
                    if rc is not None:
                        retry_reason = self._handle_finished_job(aj, rc)
                        if retry_reason:
                            nxt_attempt = aj.attempt + 1
                            self.attempts[jid] = nxt_attempt
                            nxt_argv = (
                                self._apply_oom_override(aj.spec.command_argv, aj.spec.oom_ladder[nxt_attempt - 1])
                                if retry_reason.startswith("oom_backoff")
                                else list(aj.argv)
                            )
                            pending_retries[jid] = (nxt_attempt, nxt_argv)
                            self._record_transition(jid, "pending", reason=retry_reason)
                        continue

                    now = time.monotonic()
                    if aj.hb_path.is_file():
                        mt = aj.hb_path.stat().st_mtime
                        if mt > aj.last_hb_mtime:
                            aj.last_hb_mtime = mt
                            aj.last_hb_mono = now
                    if (now - aj.started_mono) > float(aj.spec.timeout_sec):
                        aj.killed_reason = f"wall_timeout_exceeded({aj.spec.timeout_sec}s)"
                        kill_process_group_cleanly(aj.pgid)
                        try:
                            rc2 = aj.proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            rc2 = -9
                        self._handle_finished_job(aj, -9 if rc2 is None else rc2)
                    elif (now - aj.last_hb_mono) > float(aj.spec.heartbeat_sec):
                        aj.killed_reason = f"heartbeat_stall_exceeded({aj.spec.heartbeat_sec}s)"
                        kill_process_group_cleanly(aj.pgid)
                        try:
                            rc2 = aj.proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            rc2 = -9
                        retry_reason = self._handle_finished_job(aj, -9 if rc2 is None else rc2)
                        if retry_reason:
                            nxt_attempt = aj.attempt + 1
                            self.attempts[jid] = nxt_attempt
                            pending_retries[jid] = (nxt_attempt, list(aj.argv))
                            self._record_transition(jid, "pending", reason=retry_reason)

                # 3. Check time limit before launching new work
                time_exceeded = (
                    self.max_hours is not None
                    and ((time.monotonic() - self.start_wall_mono) / 3600.0) >= self.max_hours
                )
                if time_exceeded and not self.active:
                    for j in non_final_jobs:
                        if self.statuses[j.job_id] == "pending":
                            msg = f"max_hours_reached({self.max_hours})"
                            self._write_terminal_stamp(j, "blocked_data", msg, 0.0, [])
                            self._record_transition(j.job_id, "blocked_data", reason=msg)
                    break

                # 4. Schedule eligible ready jobs without stalling CPU reducers on GPU waits
                if not time_exceeded:
                    disk_free = check_disk_free_gb(self.run_root)
                    if disk_free < self.min_free_disk_gb:
                        if not self.active:
                            for j in non_final_jobs:
                                if self.statuses[j.job_id] == "pending":
                                    msg = f"disk_free_below_threshold({disk_free:.2f}GiB<{self.min_free_disk_gb:.2f}GiB)"
                                    self._write_terminal_stamp(j, "blocked_data", msg, 0.0, [])
                                    self._record_transition(j.job_id, "blocked_data", reason=msg)
                            break
                    else:
                        done_ok = {"completed", "reused_verified"}
                        for j in non_final_jobs:
                            if self.statuses[j.job_id] != "pending":
                                continue
                            if not all(self.statuses.get(d) in done_ok for d in j.dependencies):
                                continue
                            if not self.scheduler.can_schedule(j):
                                continue
                            attempt, argv = pending_retries.pop(j.job_id, (0, list(j.command_argv)))
                            self.attempts[j.job_id] = attempt
                            self._spawn_job(j, attempt=attempt, argv=argv)

                # 5. Exit loop when no non-finalizer jobs are pending or active
                still_work = any(self.statuses[j.job_id] in ("pending", "running") for j in non_final_jobs)
                if not still_work:
                    break
                time.sleep(0.3)
        finally:
            # Clean any lingering owned children on KeyboardInterrupt / exception before finalizer
            for jid, aj in list(self.active.items()):
                aj.killed_reason = aj.killed_reason or "supervisor_interrupted"
                kill_process_group_cleanly(aj.pgid)
                rc = aj.proc.poll()
                self._handle_finished_job(aj, -15 if rc is None else rc)

            # Execute finalizer callback / jobs ALWAYS
            if on_finalize is not None:
                on_finalize(self.statuses)
            for fj in final_jobs:
                if self.statuses.get(fj.job_id) not in ("completed", "reused_verified"):
                    aj = self._spawn_job(fj, attempt=0, argv=list(fj.command_argv))
                    while True:
                        rc = aj.proc.poll()
                        if rc is not None:
                            self._handle_finished_job(aj, rc)
                            break
                        if (time.monotonic() - aj.started_mono) > float(fj.timeout_sec):
                            aj.killed_reason = f"finalizer_timeout({fj.timeout_sec}s)"
                            kill_process_group_cleanly(aj.pgid)
                            rc2 = aj.proc.poll()
                            self._handle_finished_job(aj, -9 if rc2 is None else rc2)
                            break
                        time.sleep(0.2)

        return dict(self.statuses)


__all__ = [
    "OOM_MARKERS",
    "kill_process_group_cleanly",
    "ResourceScheduler",
    "ProcessSupervisor",
]

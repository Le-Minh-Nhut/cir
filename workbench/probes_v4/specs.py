"""JobSpec contract and acyclic DependencyResolver for CIR One-Run v4."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PRIORITY_ORDER: Dict[str, int] = {
    "P0": 0,
    "P1": 1,
    "P2": 2,
    "H": 3,
    "P0_FINAL": 99,
}


@dataclass
class ResourceSpec:
    gpu: bool = False
    cpu_threads: int = 2
    est_disk_gb: float = 0.2
    est_minutes: float = 2.0


@dataclass
class JobSpec:
    job_id: str
    group_id: str
    question: str
    F_ids: List[str]
    priority: str  # P0 | P1 | P2 | H | P0_FINAL
    dependencies: List[str]
    input_hashes: Dict[str, Any]
    model: str
    checkpoint: str
    config: Dict[str, Any]
    protocol: str
    cohort: str
    label_gate: str  # none | human_blind_v3 | human_direct_j14
    seed: Optional[int]
    resources: ResourceSpec
    command_argv: List[str]
    timeout_sec: int
    heartbeat_sec: int
    output_paths: List[str]
    output_schema: Dict[str, List[str]]
    validators: List[str]
    expected_rows: Dict[str, Any]
    primary_metrics: List[str]
    contrasts: List[str]
    finalizer: bool = False
    oom_ladder: List[Dict[str, Any]] = field(default_factory=list)
    code_paths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DependencyResolver:
    """Validates DAG acyclicity, topological order, and transitive failure propagation."""

    def __init__(self, jobs: Sequence[JobSpec]):
        self.jobs_by_id: Dict[str, JobSpec] = {}
        for j in jobs:
            if j.job_id in self.jobs_by_id:
                raise ValueError(f"Duplicate job_id in DAG: {j.job_id}")
            self.jobs_by_id[j.job_id] = j
        self._validate_dag()

    def _validate_dag(self) -> None:
        for jid, job in self.jobs_by_id.items():
            for dep in job.dependencies:
                if dep not in self.jobs_by_id:
                    raise ValueError(f"Job {jid} references missing dependency {dep}")
        in_deg: Dict[str, int] = {jid: len(job.dependencies) for jid, job in self.jobs_by_id.items()}
        children: Dict[str, List[str]] = {jid: [] for jid in self.jobs_by_id}
        for jid, job in self.jobs_by_id.items():
            for dep in job.dependencies:
                children[dep].append(jid)
        q = deque(jid for jid, d in in_deg.items() if d == 0)
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for ch in children[cur]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    q.append(ch)
        if visited != len(self.jobs_by_id):
            raise ValueError("Cycle detected in job dependency DAG")

    def ordered_jobs(self) -> List[JobSpec]:
        """Return jobs deterministically ordered by priority and topological dependencies."""
        in_deg: Dict[str, int] = {jid: len(job.dependencies) for jid, job in self.jobs_by_id.items()}
        children: Dict[str, List[str]] = {jid: [] for jid in self.jobs_by_id}
        for jid, job in self.jobs_by_id.items():
            for dep in job.dependencies:
                children[dep].append(jid)

        def _sort_key(jid: str) -> Tuple[int, str]:
            job = self.jobs_by_id[jid]
            pr = PRIORITY_ORDER.get(job.priority, 50)
            if job.finalizer:
                pr = 99
            return (pr, jid)

        ready = sorted([jid for jid, d in in_deg.items() if d == 0], key=_sort_key)
        out: List[JobSpec] = []
        while ready:
            cur = ready.pop(0)
            out.append(self.jobs_by_id[cur])
            for ch in children[cur]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    ready.append(ch)
            ready.sort(key=_sort_key)
        return out

    def descendants(self, root_id: str) -> Set[str]:
        """Return transitive descendants of `root_id` (excluding `root_id`)."""
        children: Dict[str, List[str]] = {jid: [] for jid in self.jobs_by_id}
        for jid, job in self.jobs_by_id.items():
            for dep in job.dependencies:
                children[dep].append(jid)
        seen: Set[str] = set()
        q = deque(children.get(root_id, []))
        while q:
            cur = q.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            q.extend(children.get(cur, []))
        return seen

    def find_blocked_by_failure(self, statuses: Dict[str, str]) -> Dict[str, str]:
        """Map non-finalizer jobs with failed/blocked/missing dependencies to blocked_dependency reasons."""
        blocked: Dict[str, str] = {}
        bad_dep_states = {"failed", "blocked_dependency", "blocked_labels", "blocked_data", "unsupported"}
        for job in self.ordered_jobs():
            if job.finalizer:
                continue
            bad = [d for d in job.dependencies if statuses.get(d) in bad_dep_states or d in blocked]
            if bad:
                reasons = [f"{d}:{statuses.get(d) or 'blocked_dependency'}" for d in bad]
                blocked[job.job_id] = "dependency_not_satisfied(" + ",".join(reasons) + ")"
        return blocked


__all__ = [
    "PRIORITY_ORDER",
    "ResourceSpec",
    "JobSpec",
    "DependencyResolver",
]

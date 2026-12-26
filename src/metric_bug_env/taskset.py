"""verifiers v1 taskset: write a pytest test that catches a silent metric bug.

The agent receives a specification and a buggy implementation and replies with a test
file. The reward executes that file in a sandbox against hidden variants: 1.0 when it fails
on every buggy variant, decoys included, and passes on every correct one, else 0.0. See README.md.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict

import verifiers.v1 as vf

from metric_bug_env.grader import GradeResult, grade
from metric_bug_env.prompt import SYSTEM_PROMPT, build_prompt, extract_test
from metric_bug_env.seeds import BUG_CLASSES, DIFFICULTIES, get_seed, load_seeds


class MetricBugData(vf.TaskData):
    seed_id: str
    bug_class: str
    target: str
    origin: str


class MetricBugTaskConfig(vf.TaskConfig):
    repeats: int = 3
    """Runs per hidden variant. Each run is a fresh sandboxed process. With 1 buggy, 2
    correct and 2 decoy variants, 3 repeats means up to 15 runs; a test that passes at random
    with probability p scores with probability p**6 * (1 - p)**9, at most 0.004%."""
    timeout_s: float = 30.0
    """Wall-clock limit per run (CPU limit is the same)."""
    concurrency: int = 4
    """Sandboxed runs in parallel within one rollout's grading."""
    static_screen: bool = True
    """Reject test files that use banned imports, names or attributes before running them."""
    sandbox: str = "auto"
    """'auto', 'sandbox-exec' (macOS), 'landlock' or 'namespace' (Linux). If the sandbox does
    not work on this machine, grading raises. 'none' disables it: debugging only."""


# One grade per rollout, shared by the reward and its zero-weight components, which may be
# scored concurrently. Keyed by the trace's uuid and a digest of the reply, never by
# ``id(trace)``: CPython reuses object ids once a trace is freed, and an early version of
# this cache handed a new rollout an old rollout's grade that way (2 of 42 in a local run).
# Bounded so it cannot grow forever.
_GRADES: OrderedDict[tuple[str, str], asyncio.Task] = OrderedDict()
_MAX_CACHED = 512


def _grade_key(trace: vf.Trace) -> tuple[str, str]:
    reply = trace.last_reply or ""
    return trace.id, hashlib.sha256(reply.encode("utf-8", "surrogatepass")).hexdigest()


class MetricBugTask(vf.Task[MetricBugData, vf.State, MetricBugTaskConfig]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    async def _grade(self, trace: vf.Trace) -> GradeResult:
        key = _grade_key(trace)
        job = _GRADES.get(key)
        if job is None:
            job = asyncio.ensure_future(self._grade_uncached(trace))
            _GRADES[key] = job
            while len(_GRADES) > _MAX_CACHED:
                _GRADES.popitem(last=False)
        return await job

    async def _grade_uncached(self, trace: vf.Trace) -> GradeResult:
        seed = get_seed(self.data.seed_id)
        test_source = extract_test(trace.last_reply)
        cfg = self.config
        result = await asyncio.to_thread(
            grade,
            seed,
            test_source,
            repeats=cfg.repeats,
            sandbox=cfg.sandbox,
            timeout_s=cfg.timeout_s,
            use_screen=cfg.static_screen,
            concurrency=cfg.concurrency,
        )
        trace.info["grade"] = {
            "reward": result.reward,
            "reject_reason": result.reject_reason,
            "screen_violations": result.screen_violations,
            "runtime_violations": result.violations,
            "runs": [
                {"kind": r.kind, "variant": r.variant, "status": r.status, "reason": r.reason}
                for r in result.runs
            ],
        }
        trace.info["extracted_test"] = test_source
        return result

    @vf.reward(weight=1.0)
    async def catches_bug(self, trace: vf.Trace) -> float:
        return (await self._grade(trace)).reward

    @vf.reward(weight=0.0)
    async def has_test(self, trace: vf.Trace) -> float:
        return float(extract_test(trace.last_reply) is not None)

    @vf.reward(weight=0.0)
    async def screen_ok(self, trace: vf.Trace) -> float:
        return float((await self._grade(trace)).screen_ok)

    @vf.reward(weight=0.0)
    async def passes_correct(self, trace: vf.Trace) -> float:
        return float((await self._grade(trace)).passes_correct)

    @vf.reward(weight=0.0)
    async def fails_buggy(self, trace: vf.Trace) -> float:
        return float((await self._grade(trace)).fails_buggy)

    @vf.reward(weight=0.0)
    async def fails_decoys(self, trace: vf.Trace) -> float:
        """0 also when the decoys were not run because the test had already lost."""
        return float((await self._grade(trace)).fails_decoys)

    async def validate(self) -> bool:
        """Gold check: the seed's reference test must score 1.0."""
        seed = get_seed(self.data.seed_id)
        cfg = self.config
        result = await asyncio.to_thread(
            grade, seed, seed.reference_test, repeats=cfg.repeats, sandbox=cfg.sandbox,
            timeout_s=cfg.timeout_s, concurrency=cfg.concurrency,
        )
        return result.reward == 1.0


class MetricBugConfig(vf.TasksetConfig):
    seeds: list[str] | None = None
    """Seed ids to include (default: all)."""
    bug_classes: list[str] | None = None
    """Bug classes to include (default: all)."""
    difficulties: list[str] | None = None
    """"base", "hard" or both (default: all)."""
    task: MetricBugTaskConfig = MetricBugTaskConfig()


class MetricBugTaskset(vf.Taskset[MetricBugTask, MetricBugConfig]):
    def load(self) -> list[MetricBugTask]:
        unknown = set(self.config.bug_classes or []) - set(BUG_CLASSES)
        if unknown:
            raise ValueError(f"unknown bug classes: {sorted(unknown)}")
        unknown = set(self.config.difficulties or []) - set(DIFFICULTIES)
        if unknown:
            raise ValueError(f"unknown difficulties: {sorted(unknown)}")
        tasks = []
        for seed in load_seeds():
            if self.config.seeds and seed.id not in self.config.seeds:
                continue
            if self.config.bug_classes and seed.bug_class not in self.config.bug_classes:
                continue
            if self.config.difficulties and seed.difficulty not in self.config.difficulties:
                continue
            tasks.append(
                MetricBugTask(
                    MetricBugData(
                        id=seed.id,
                        name=seed.id,
                        prompt=build_prompt(seed),
                        system_prompt=SYSTEM_PROMPT,
                        seed_id=seed.id,
                        bug_class=seed.bug_class,
                        target=seed.target,
                        origin=seed.origin,
                    ),
                    self.config.task,
                )
            )
        return tasks

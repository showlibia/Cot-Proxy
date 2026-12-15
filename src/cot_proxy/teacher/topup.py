"""Targeted top-up resampling for under-represented and hard AppWorld tasks."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Any

from ..env.appworld_env import BaseAppWorldEnv
from ..schemas import TrajectoryRecord, read_jsonl, write_jsonl
from .collector import (
    DEFAULT_MAX_OBSERVATION_CHARS,
    DEFAULT_MAX_OBSERVATION_TOKENS,
    DEFAULT_MAX_TRUNCATED_TURNS,
    AppWorldTeacherCollector,
    CollectorConfig,
    _validate_int,
    count_truncated_turns,
)
from .responses_client import ResponsesAPIClient

_logger = logging.getLogger(__name__)


def _qualifies_as_success(
    record: TrajectoryRecord,
    *,
    max_truncated_turns: int | None = DEFAULT_MAX_TRUNCATED_TURNS,
    max_observation_chars: int | None = DEFAULT_MAX_OBSERVATION_CHARS,
    tokenizer: Any | None = None,
    max_observation_tokens: int | None = DEFAULT_MAX_OBSERVATION_TOKENS,
    use_loop_format: bool = False,
) -> bool:
    if record.tgc != 1.0:
        return False
    if (
        max_truncated_turns is not None
        and count_truncated_turns(
            record,
            max_observation_chars=max_observation_chars,
            tokenizer=tokenizer,
            max_observation_tokens=max_observation_tokens,
            use_loop_format=use_loop_format,
        )
        > max_truncated_turns
    ):
        return False
    return True


@dataclass(frozen=True)
class TopUpConfig:
    split: str
    output_jsonl_path: Path
    journal_jsonl_path: Path
    target_successes: int = 3
    d3_target_successes: int = 4
    max_extra_attempts: int = 6
    max_turns: int = 50
    concurrency: int = 1
    max_observation_chars: int | None = DEFAULT_MAX_OBSERVATION_CHARS
    max_observation_tokens: int | None = DEFAULT_MAX_OBSERVATION_TOKENS
    max_truncated_turns: int | None = DEFAULT_MAX_TRUNCATED_TURNS
    carry_encrypted_reasoning: bool = True
    use_mock: bool = False
    remote_environment_url: str | None = None
    allowed_task_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _validate_int(self.target_successes, name="target_successes", min_value=1)
        _validate_int(
            self.d3_target_successes, name="d3_target_successes", min_value=1
        )
        _validate_int(self.concurrency, name="concurrency", min_value=1)
        _validate_int(self.max_turns, name="max_turns", min_value=1)
        _validate_int(self.max_extra_attempts, name="max_extra_attempts", min_value=0)
        _validate_int(
            self.max_observation_chars,
            name="max_observation_chars",
            min_value=1,
            allow_none=True,
        )
        _validate_int(
            self.max_observation_tokens,
            name="max_observation_tokens",
            min_value=1,
            allow_none=True,
        )
        _validate_int(
            self.max_truncated_turns,
            name="max_truncated_turns",
            min_value=0,
            allow_none=True,
        )


@dataclass(frozen=True)
class TaskTopUpPlan:
    task_id: str
    difficulty: int
    existing_attempts: int
    existing_successes: int
    target_successes: int
    next_rollout_idx: int
    max_extra_attempts: int

    @property
    def needed_successes(self) -> int:
        return max(0, self.target_successes - self.existing_successes)


def load_task_difficulties(
    task_ids: Sequence[str], appworld_root: str | Path | None = None
) -> dict[str, int]:
    """Read per-task difficulty (1/2/3) from AppWorld ground_truth metadata."""
    root_val = appworld_root or os.getenv("APPWORLD_ROOT")
    if not root_val:
        return {tid: 1 for tid in task_ids}
    tasks_dir = Path(root_val) / "data" / "tasks"
    result: dict[str, int] = {}
    for tid in task_ids:
        meta_path = tasks_dir / tid / "ground_truth" / "metadata.json"
        diff = 1
        if meta_path.is_file():
            try:
                diff = int(
                    json.loads(meta_path.read_text(encoding="utf-8")).get("difficulty")
                    or 1
                )
            except Exception:
                diff = 1
        result[tid] = diff
    return result


def _load_records_by_key(path: Path) -> dict[tuple[str, int], TrajectoryRecord]:
    records: dict[tuple[str, int], TrajectoryRecord] = {}
    if path.is_file():
        for row in read_jsonl(path):
            rec = TrajectoryRecord.model_validate(row)
            if rec.error is None:
                records[rec.task_id, rec.rollout_idx] = rec
    return records


def plan_topup_tasks(
    attempts: Mapping[tuple[str, int], TrajectoryRecord],
    task_ids: Sequence[str],
    difficulties: Mapping[str, int],
    *,
    target_successes: int = 3,
    d3_target_successes: int = 4,
    max_extra_attempts: int = 6,
    max_truncated_turns: int | None = DEFAULT_MAX_TRUNCATED_TURNS,
    max_observation_chars: int | None = DEFAULT_MAX_OBSERVATION_CHARS,
    tokenizer: Any | None = None,
    max_observation_tokens: int | None = DEFAULT_MAX_OBSERVATION_TOKENS,
    use_loop_format: bool = False,
) -> list[TaskTopUpPlan]:
    """Identify tasks below their target qualifying TGC=1 count and compute next rollout indices."""
    by_task: dict[str, list[TrajectoryRecord]] = defaultdict(list)
    for rec in attempts.values():
        by_task[rec.task_id].append(rec)

    plans: list[TaskTopUpPlan] = []
    for tid in dict.fromkeys(task_ids):
        recs = by_task.get(tid, [])
        diff = int(difficulties.get(tid, 1))
        target = d3_target_successes if diff >= 3 else target_successes
        successes = sum(
            1
            for r in recs
            if _qualifies_as_success(
                r,
                max_truncated_turns=max_truncated_turns,
                max_observation_chars=max_observation_chars,
                tokenizer=tokenizer,
                max_observation_tokens=max_observation_tokens,
                use_loop_format=use_loop_format,
            )
        )
        if successes >= target:
            continue
        max_idx = max((r.rollout_idx for r in recs), default=-1)
        plans.append(
            TaskTopUpPlan(
                task_id=tid,
                difficulty=diff,
                existing_attempts=len(recs),
                existing_successes=successes,
                target_successes=target,
                next_rollout_idx=max_idx + 1,
                max_extra_attempts=max_extra_attempts,
            )
        )
    # Prioritize hardest / lowest-success tasks first.
    plans.sort(key=lambda p: (p.existing_successes, -p.difficulty, p.task_id))
    return plans


def run_hard_task_topup(
    config: TopUpConfig,
    client: ResponsesAPIClient,
    *,
    task_ids: Sequence[str],
    difficulties: Mapping[str, int] | None = None,
    env_factory: Callable[[str, str], BaseAppWorldEnv] | None = None,
    appworld_root: str | Path | None = None,
    observation_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Resample under-represented tasks until target_successes or max_extra_attempts."""
    output = Path(config.output_jsonl_path)
    journal = Path(config.journal_jsonl_path)
    if output.resolve() == journal.resolve():
        raise ValueError("output and journal JSONL paths must be distinct")

    # Validate collector configuration before mutating any checkpoint files.
    collector_cfg = CollectorConfig(
        split=config.split,
        rollouts_per_task=1,
        max_turns=config.max_turns,
        concurrency=config.concurrency,
        filter_tgc_only=True,
        max_observation_chars=config.max_observation_chars,
        max_observation_tokens=config.max_observation_tokens,
        max_truncated_turns=config.max_truncated_turns,
        carry_encrypted_reasoning=config.carry_encrypted_reasoning,
        use_mock=config.use_mock,
        remote_environment_url=config.remote_environment_url,
        output_jsonl_path=output,
        resume_jsonl_path=journal,
    )
    collector = AppWorldTeacherCollector(
        collector_cfg,
        client,
        env_factory=env_factory,
        observation_tokenizer=observation_tokenizer,
    )

    attempts = _load_records_by_key(journal)
    exported = _load_records_by_key(output)
    if exported.keys() - attempts.keys():
        attempts = {**exported, **attempts}
        write_jsonl(journal, attempts.values())
    selected = {
        k: r
        for k, r in attempts.items()
        if _qualifies_as_success(
            r,
            max_truncated_turns=config.max_truncated_turns,
            max_observation_chars=config.max_observation_chars,
            tokenizer=observation_tokenizer,
            max_observation_tokens=config.max_observation_tokens,
            use_loop_format=collector_cfg.include_fewshot,
        )
    }
    if selected != exported or not output.exists():
        write_jsonl(output, selected.values())
    exported = selected

    filtered_ids = (
        [t for t in task_ids if t in set(config.allowed_task_ids)]
        if config.allowed_task_ids is not None
        else list(task_ids)
    )
    diffs = (
        dict(difficulties)
        if difficulties is not None
        else load_task_difficulties(filtered_ids, appworld_root=appworld_root)
    )
    plans = plan_topup_tasks(
        attempts,
        filtered_ids,
        diffs,
        target_successes=config.target_successes,
        d3_target_successes=config.d3_target_successes,
        max_extra_attempts=config.max_extra_attempts,
        max_truncated_turns=config.max_truncated_turns,
        max_observation_chars=config.max_observation_chars,
        tokenizer=observation_tokenizer,
        max_observation_tokens=config.max_observation_tokens,
        use_loop_format=collector_cfg.include_fewshot,
    )

    write_lock = Lock()
    stats: dict[str, Any] = {
        "split": config.split,
        "tasks_planned_for_topup": len(plans),
        "extra_attempts": 0,
        "new_successes": 0,
        "extra_failures": 0,
        "observation_truncated_turns": 0,
        "tasks_reached_target": 0,
        "tasks_exhausted_budget": 0,
        "still_zero_success_tasks": [],
    }

    def _run_one_task(plan: TaskTopUpPlan) -> None:
        successes = plan.existing_successes
        rollout_idx = plan.next_rollout_idx
        used = 0
        while successes < plan.target_successes and used < plan.max_extra_attempts:
            rec = collector.collect_trajectory(plan.task_id, rollout_idx)
            rollout_idx += 1
            used += 1
            with write_lock:
                stats["extra_attempts"] += 1
                stats["observation_truncated_turns"] += count_truncated_turns(
                    rec,
                    max_observation_chars=config.max_observation_chars,
                    tokenizer=observation_tokenizer,
                    max_observation_tokens=config.max_observation_tokens,
                    use_loop_format=collector_cfg.include_fewshot,
                )
                if rec.error is not None:
                    stats["extra_failures"] += 1
                    continue
                key = (rec.task_id, rec.rollout_idx)
                attempts[key] = rec
                write_jsonl(journal, attempts.values())
                if _qualifies_as_success(
                    rec,
                    max_truncated_turns=config.max_truncated_turns,
                    max_observation_chars=config.max_observation_chars,
                    tokenizer=observation_tokenizer,
                    max_observation_tokens=config.max_observation_tokens,
                    use_loop_format=collector_cfg.include_fewshot,
                ):
                    exported[key] = rec
                    write_jsonl(output, exported.values())
                    successes += 1
                    stats["new_successes"] += 1
        with write_lock:
            if successes >= plan.target_successes:
                stats["tasks_reached_target"] += 1
            else:
                stats["tasks_exhausted_budget"] += 1
                if successes == 0:
                    stats["still_zero_success_tasks"].append(plan.task_id)
                _logger.info(
                    "Task %s stopped at %d/%d successes after %d extra attempts",
                    plan.task_id,
                    successes,
                    plan.target_successes,
                    used,
                )

    if config.concurrency == 1 or len(plans) <= 1:
        for plan in plans:
            _run_one_task(plan)
    else:
        with ThreadPoolExecutor(max_workers=config.concurrency) as executor:
            futures = [executor.submit(_run_one_task, plan) for plan in plans]
            for fut in as_completed(futures):
                fut.result()

    # Ensure output contains all qualifying TGC=1 records from attempts.
    final_selected = {
        k: r
        for k, r in attempts.items()
        if _qualifies_as_success(
            r,
            max_truncated_turns=config.max_truncated_turns,
            max_observation_chars=config.max_observation_chars,
            tokenizer=observation_tokenizer,
            max_observation_tokens=config.max_observation_tokens,
            use_loop_format=collector_cfg.include_fewshot,
        )
    }
    if final_selected != exported:
        write_jsonl(output, final_selected.values())
    stats["total_kept_on_disk"] = len(final_selected)
    stats["total_attempts_on_disk"] = len(attempts)
    stats["still_zero_success_tasks"].sort()
    return stats

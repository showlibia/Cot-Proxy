"""Collect, score, and checkpoint teacher rollouts in AppWorld."""

import logging
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from typing import Any
from uuid import uuid4

from ..env.action_parser import extract_python_action, format_clean_code_block
from ..env.appworld_env import BaseAppWorldEnv, create_appworld_env, load_task_ids
from ..env.prompts import (
    OBSERVATION_TRUNCATION_MESSAGE,
    build_initial_messages,
    format_appworld_observation,
    truncate_observation_by_tokens,
    truncate_observation_text,
    unwrap_loop_observation,
)
from ..schemas import TrajectoryRecord, TurnRecord, read_jsonl, write_jsonl
from .responses_client import ResponsesAPIClient

_logger = logging.getLogger(__name__)
_local_rollout_lock = Lock()

DEFAULT_MAX_OBSERVATION_CHARS = 10000
DEFAULT_MAX_OBSERVATION_TOKENS = 3000
DEFAULT_MAX_TRUNCATED_TURNS = 0


def _validate_int(
    value: Any, *, name: str, min_value: int, allow_none: bool = False
) -> None:
    if value is None:
        if allow_none:
            return
        raise ValueError(f"{name} must be an integer >= {min_value}")
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}")


def resolve_attempts_journal_path(output_path: str | Path) -> Path:
    """Resolve sibling attempt journal path, preserving existing legacy .attempts files."""
    output = Path(output_path)
    default_journal = output.with_name(f"{output.stem}_attempts.jsonl")
    legacy_journal = output.with_name(f"{output.stem}.attempts.jsonl")
    if legacy_journal.exists() and not default_journal.exists():
        return legacy_journal
    return default_journal


def count_truncated_turns(
    record: TrajectoryRecord,
    *,
    max_observation_chars: int | None = None,
    tokenizer: Any | None = None,
    max_observation_tokens: int | None = None,
    use_loop_format: bool = False,
) -> int:
    """Count model-visible observations that were truncated or exceeded limits.

    Only inter-turn observations consumed by a subsequent turn are counted so
    turn-0 task instructions and unused terminal outputs never trigger false
    overflow rejections.
    """
    marker_suffix = OBSERVATION_TRUNCATION_MESSAGE.strip()
    count = 0
    turns = record.turns
    for idx, turn in enumerate(turns):
        if idx + 1 >= len(turns):
            continue
        if turn.observation_truncated:
            count += 1
            continue
        next_obs = turns[idx + 1].observation
        raw_obs = next_obs if next_obs else turn.env_output
        if not raw_obs:
            continue
        inner, was_wrapped = unwrap_loop_observation(raw_obs)
        if inner.rstrip().endswith(marker_suffix):
            count += 1
            continue
        if max_observation_chars is not None and len(inner) > max_observation_chars:
            count += 1
            continue
        if tokenizer is not None and max_observation_tokens is not None:
            _, exceeded = truncate_observation_by_tokens(
                inner,
                tokenizer,
                max_observation_tokens,
                use_loop_format=use_loop_format or was_wrapped,
            )
            if exceeded:
                count += 1
    return count


@dataclass(frozen=True)
class CollectorConfig:
    split: str = "train"
    task_limit: int | None = None
    rollouts_per_task: int = 3
    max_turns: int = 50
    concurrency: int = 1
    filter_tgc_only: bool = True
    max_observation_chars: int | None = DEFAULT_MAX_OBSERVATION_CHARS
    max_observation_tokens: int | None = DEFAULT_MAX_OBSERVATION_TOKENS
    max_truncated_turns: int | None = DEFAULT_MAX_TRUNCATED_TURNS
    carry_encrypted_reasoning: bool = True
    include_fewshot: bool = False
    use_mock: bool = False
    remote_environment_url: str | None = None
    experiment_root: str | Path = "outputs/appworld/collection"
    output_jsonl_path: str | Path = "data/teacher/appworld_train.jsonl"
    resume_jsonl_path: str | Path | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        _validate_int(self.rollouts_per_task, name="rollouts_per_task", min_value=1)
        _validate_int(self.max_turns, name="max_turns", min_value=1)
        _validate_int(self.concurrency, name="concurrency", min_value=1)
        _validate_int(
            self.task_limit, name="task_limit", min_value=0, allow_none=True
        )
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


class AppWorldTeacherCollector:
    """Use a single checkpoint writer and parallelize independent mock/remote worlds."""

    def __init__(
        self,
        config: CollectorConfig,
        client: ResponsesAPIClient,
        *,
        env_factory: Callable[[str, str], BaseAppWorldEnv] | None = None,
        observation_tokenizer: Any | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self._local_sdk = env_factory is None and not config.use_mock
        self._env_factory = env_factory or self._create_env
        self._observation_tokenizer = observation_tokenizer

    def _create_env(self, task_id: str, experiment_name: str) -> BaseAppWorldEnv:
        options = (
            {}
            if self.config.use_mock
            else {
                "experiment_root": self.config.experiment_root,
                "max_interactions": self.config.max_turns,
                "remote_environment_url": self.config.remote_environment_url,
            }
        )
        return create_appworld_env(
            task_id, experiment_name, use_mock=self.config.use_mock, **options
        )

    def collect_trajectory(self, task_id: str, rollout_idx: int) -> TrajectoryRecord:
        """Collect one rollout, including its turn diagnostics and terminal score."""
        record = TrajectoryRecord(
            trajectory_id=f"{task_id}:{rollout_idx}",
            task_id=task_id,
            rollout_idx=rollout_idx,
            split=self.config.split,
            teacher_model=self.client.config.model,
            turns=[],
        )
        experiment = f"teacher_{task_id}_{rollout_idx}_{uuid4().hex[:8]}"
        world_lock = _local_rollout_lock if self._local_sdk else nullcontext()
        try:
            with world_lock, self._env_factory(task_id, experiment) as env:
                observation = record.task_instruction = env.task_instruction
                env_metadata = env.task_metadata
                initial = build_initial_messages(
                    observation,
                    include_fewshot=self.config.include_fewshot,
                    supervisor=env_metadata.get("supervisor"),
                    date=env_metadata.get("date"),
                    app_descriptions=env_metadata.get("app_descriptions"),
                )
                record.system_prompt = initial[0]["content"]
                record.metadata["initial_messages"] = initial
                history = initial.copy()
                for idx in range(self.config.max_turns):
                    result = self.client.create_turn(
                        history,
                        carry_encrypted_reasoning=self.config.carry_encrypted_reasoning,
                    )
                    action = extract_python_action(result.text)
                    summary = result.reasoning_summary
                    if summary is not None and not summary.strip():
                        summary = None
                    encrypted = (
                        result.encrypted_reasoning_items
                        if self.config.carry_encrypted_reasoning
                        and self.client.config.carry_encrypted_reasoning
                        else []
                    )
                    turn = TurnRecord(
                        turn_idx=idx,
                        observation=observation,
                        raw_response=result.text,
                        code=action.code,
                        reasoning_summary=summary,
                        summary_missing=summary is None,
                        had_chatter_stripped=action.had_chatter,
                        chatter_chars_stripped=action.chatter_chars,
                        encrypted_reasoning=encrypted[0]["encrypted_content"]
                        if encrypted
                        else None,
                        response_id=result.response_id,
                        usage=result.usage,
                    )
                    record.turns.append(turn)
                    if action.code:
                        turn.env_output, turn.done = env.step(action.code)
                    else:
                        turn.env_output = "No Python action found. Return one fenced Python code block."
                    if turn.done or idx + 1 >= self.config.max_turns:
                        break
                    truncated = False
                    if self.config.max_observation_chars is not None:
                        turn.env_output, char_truncated = truncate_observation_text(
                            turn.env_output, self.config.max_observation_chars
                        )
                        truncated = truncated or char_truncated
                    if (
                        self._observation_tokenizer is not None
                        and self.config.max_observation_tokens is not None
                    ):
                        turn.env_output, tok_truncated = truncate_observation_by_tokens(
                            turn.env_output,
                            self._observation_tokenizer,
                            self.config.max_observation_tokens,
                            use_loop_format=self.config.include_fewshot,
                        )
                        truncated = truncated or tok_truncated
                    turn.observation_truncated = truncated
                    # Replay original message items to preserve their association with reasoning IDs.
                    outputs = [
                        item
                        for item in result.raw_output_items
                        if item in encrypted or item.get("type") == "message"
                    ]
                    if not any(item.get("type") == "message" for item in outputs):
                        outputs = [
                            *encrypted,
                            {
                                "role": "assistant",
                                "content": format_clean_code_block(action.code),
                            },
                        ]
                    observation = turn.env_output
                    history.extend(outputs)
                    history.append(
                        {
                            "role": "user",
                            "content": format_appworld_observation(
                                observation, use_loop_format=self.config.include_fewshot
                            ),
                        }
                    )
                score = env.evaluate()
                record.tgc = score.tgc
                record.sgc = score.sgc
                record.completed = score.completed
                if "scenario_id" in score.details:
                    record.metadata["scenario_id"] = score.details["scenario_id"]
        except Exception as error:
            record.error = f"{type(error).__name__}: {error}"
            _logger.warning(
                "Teacher rollout %s failed: %s", record.trajectory_id, record.error
            )
        record.num_turns = len(record.turns)
        record.metadata["observation_truncated_turns"] = self._count_truncated_turns(
            record
        )
        return record

    def _count_truncated_turns(self, record: TrajectoryRecord) -> int:
        return count_truncated_turns(
            record,
            max_observation_chars=self.config.max_observation_chars,
            tokenizer=self._observation_tokenizer,
            max_observation_tokens=self.config.max_observation_tokens,
            use_loop_format=self.config.include_fewshot,
        )

    def _selected(self, record: TrajectoryRecord) -> bool:
        if self.config.filter_tgc_only and record.tgc != 1.0:
            return False
        if (
            self.config.max_truncated_turns is not None
            and self._count_truncated_turns(record) > self.config.max_truncated_turns
        ):
            return False
        return True

    def collect(
        self,
        task_ids: Iterable[str] | None = None,
        *,
        stop_event: Event | None = None,
    ) -> dict[str, int]:
        """Resume completed attempts and checkpoint each scored rollout as it finishes."""
        output = Path(self.config.output_jsonl_path)
        journal = (
            Path(self.config.resume_jsonl_path)
            if self.config.resume_jsonl_path is not None
            else resolve_attempts_journal_path(output)
        )
        if journal.resolve() == output.resolve():
            raise ValueError("resume and training JSONL paths must be distinct")
        exported = _read_checkpoint(output)
        attempts = _read_checkpoint(journal)
        # Import checkpoints that predate the attempt journal or use an alternate export.
        if exported.keys() - attempts.keys():
            attempts = {**exported, **attempts}
            write_jsonl(journal, attempts.values())
        # The journal is committed first, so it can recover an interrupted export.
        selected = {
            key: record for key, record in attempts.items() if self._selected(record)
        }
        if selected != exported or not output.exists():
            write_jsonl(output, selected.values())
        exported = selected

        ids = (
            list(dict.fromkeys(task_ids))
            if task_ids is not None
            else load_task_ids(self.config.split, self.config.use_mock)
        )
        jobs = [
            (task_id, rollout)
            for task_id in ids[: self.config.task_limit]
            for rollout in range(self.config.rollouts_per_task)
        ]
        pending = [job for job in jobs if job not in attempts]
        stats = {
            "total_attempted": 0,
            "skipped_resumed": len(jobs) - len(pending),
            "kept": 0,
            "filtered_out": 0,
            "failed": 0,
            "missing_summary_turns": 0,
            "chatter_stripped_turns": 0,
            "observation_truncated_turns": 0,
        }

        def checkpoint(records: Iterable[TrajectoryRecord]) -> None:
            for record in records:
                stats["total_attempted"] += 1
                stats["missing_summary_turns"] += sum(
                    t.summary_missing for t in record.turns
                )
                stats["chatter_stripped_turns"] += sum(
                    t.had_chatter_stripped for t in record.turns
                )
                stats["observation_truncated_turns"] += self._count_truncated_turns(
                    record
                )
                if record.error is not None:
                    stats["failed"] += 1
                    continue
                key = (record.task_id, record.rollout_idx)
                attempts[key] = record
                write_jsonl(journal, attempts.values())
                if self._selected(record):
                    exported[key] = record
                    write_jsonl(output, exported.values())
                    stats["kept"] += 1
                else:
                    stats["filtered_out"] += 1

        if self._local_sdk or self.config.concurrency == 1:
            for job in pending:
                if stop_event is not None and stop_event.is_set():
                    break
                checkpoint((self.collect_trajectory(*job),))
        else:
            with ThreadPoolExecutor(max_workers=self.config.concurrency) as executor:
                futures = [
                    executor.submit(self.collect_trajectory, *job) for job in pending
                ]
                for future in as_completed(futures):
                    checkpoint((future.result(),))
                    if stop_event is not None and stop_event.is_set():
                        for remaining in futures:
                            remaining.cancel()
                        break
        return stats


def _read_checkpoint(path: Path) -> dict[tuple[str, int], TrajectoryRecord]:
    records: dict[tuple[str, int], TrajectoryRecord] = {}
    if path.exists():
        for data in read_jsonl(path):
            record = TrajectoryRecord.model_validate(data)
            if record.error is None:
                records[record.task_id, record.rollout_idx] = record
    return records

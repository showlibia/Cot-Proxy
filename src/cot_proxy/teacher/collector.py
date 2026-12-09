"""Collect, score, and checkpoint teacher rollouts in AppWorld."""

import logging
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

from ..env.action_parser import extract_python_action, format_clean_code_block
from ..env.appworld_env import BaseAppWorldEnv, create_appworld_env, load_task_ids
from ..env.prompts import build_initial_messages
from ..schemas import TrajectoryRecord, TurnRecord, read_jsonl, write_jsonl
from .responses_client import ResponsesAPIClient

_logger = logging.getLogger(__name__)
_local_rollout_lock = Lock()


@dataclass(frozen=True)
class CollectorConfig:
    split: str = "train"
    task_limit: int | None = None
    rollouts_per_task: int = 3
    max_turns: int = 50
    concurrency: int = 1
    filter_tgc_only: bool = True
    carry_encrypted_reasoning: bool = True
    include_fewshot: bool = False
    use_mock: bool = False
    remote_environment_url: str | None = None
    experiment_root: str | Path = "outputs/appworld/collection"
    output_jsonl_path: str | Path = "data/teacher/appworld_train.jsonl"
    resume_jsonl_path: str | Path | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.rollouts_per_task, self.max_turns, self.concurrency) < 1:
            raise ValueError(
                "rollouts_per_task, max_turns, and concurrency must be positive"
            )
        if self.task_limit is not None and self.task_limit < 0:
            raise ValueError("task_limit must be nonnegative")


class AppWorldTeacherCollector:
    """Use a single checkpoint writer and parallelize independent mock/remote worlds."""

    def __init__(
        self,
        config: CollectorConfig,
        client: ResponsesAPIClient,
        *,
        env_factory: Callable[[str, str], BaseAppWorldEnv] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self._local_sdk = env_factory is None and not config.use_mock
        self._env_factory = env_factory or self._create_env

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
                initial = build_initial_messages(
                    observation, include_fewshot=self.config.include_fewshot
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
                    if turn.done:
                        break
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
                    history.append({"role": "user", "content": observation})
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
        return record

    def _selected(self, record: TrajectoryRecord) -> bool:
        return not self.config.filter_tgc_only or record.tgc == 1.0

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
            else output.with_name(f"{output.stem}.attempts.jsonl")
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
        if selected.keys() != exported.keys() or not output.exists():
            exported = selected
            write_jsonl(output, exported.values())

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

"""Records and file formats shared by the CoT-Proxy pipeline."""

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class TurnRecord(BaseModel):
    turn_idx: int
    observation: str
    raw_response: str
    code: str
    reasoning_summary: str | None = None
    had_chatter_stripped: bool = False
    chatter_chars_stripped: int = 0
    summary_missing: bool = False
    encrypted_reasoning: str | None = None
    response_id: str | None = None
    env_output: str = ""
    observation_truncated: bool = False
    done: bool = False
    usage: dict[str, Any] = Field(default_factory=dict)


class TrajectoryRecord(BaseModel):
    trajectory_id: str
    task_id: str
    rollout_idx: int
    split: str = "train"
    teacher_model: str = ""
    system_prompt: str = ""
    task_instruction: str = ""
    turns: list[TurnRecord]
    tgc: float = 0.0
    sgc: float = 0.0
    completed: bool = False
    num_turns: int = 0
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReplayRecord(BaseModel):
    sample_id: str
    source: str
    prompt: str
    response: str
    system_prompt: str | None = None
    model_name: str = ""
    split: str = "train"
    metadata: dict[str, Any] = Field(default_factory=dict)


class FormattedSample(BaseModel):
    sample_id: str
    sample_type: Literal["teacher", "replay"]
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    num_turns_kept: int = 0
    num_turns_total: int = 0
    num_supervised_tokens: int = 0
    num_masked_think_tokens: int = 0
    num_summary_missing_turns: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResponsesTurnResult(BaseModel):
    text: str
    reasoning_summary: str | None = None
    encrypted_reasoning_items: list[dict[str, Any]] = Field(default_factory=list)
    response_id: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    raw_output_items: list[dict[str, Any]] = Field(default_factory=list)


class EvalTaskResult(BaseModel):
    task_id: str
    scenario_id: str = ""
    tgc: float
    sgc: float
    num_turns: int
    avg_think_chars: float = 0.0
    avg_think_tokens: float = 0.0
    summary_tag_leaked: bool = False
    completed: bool = False
    error: str | None = None


class EvalSummary(BaseModel):
    checkpoint: str
    split: str
    num_tasks: int
    tgc: float
    sgc: float
    avg_turns: float
    avg_think_tokens: float
    summary_leakage_rate: float
    ood_kl_drift_nats_x1e3: float | None = None
    per_task: list[EvalTaskResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


JsonlRecord = BaseModel | dict[str, Any]


def load_yaml_config(path: str | Path) -> Any:
    """Load a YAML mapping or sequence, preserving its top-level shape."""
    with Path(path).open(encoding="utf-8") as config:
        return yaml.safe_load(config)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a UTF-8 JSONL (or .jsonl.gz) file, skipping blank lines."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else Path.open
    with opener(p, "rt", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield record


def _jsonl_line(record: JsonlRecord) -> str:
    if isinstance(record, BaseModel):
        return record.model_dump_json() + "\n"
    return json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"


def append_jsonl(path: str | Path, record: JsonlRecord) -> None:
    """Append one record to a single-writer JSONL file."""
    line = _jsonl_line(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as destination:
        destination.write(line)


def write_jsonl(path: str | Path, records: Iterable[JsonlRecord]) -> None:
    """Replace a JSONL (or .jsonl.gz) file after all records have been written successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_gz = path.suffix == ".gz"
    destination = NamedTemporaryFile(
        mode="wb" if is_gz else "w",
        dir=path.parent,
        encoding=None if is_gz else "utf-8",
        newline=None if is_gz else "\n",
        delete=False,
    )
    temp_path = Path(destination.name)
    try:
        if is_gz:
            with destination:
                with gzip.GzipFile(fileobj=destination, mode="wb") as gz:
                    for record in records:
                        gz.write(_jsonl_line(record).encode("utf-8"))
        else:
            with destination:
                for record in records:
                    destination.write(_jsonl_line(record))
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)

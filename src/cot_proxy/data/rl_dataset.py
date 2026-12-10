"""Write the AppWorld task prompts consumed by verl's RL dataset."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from ..env.appworld_env import (
    MockAppWorldEnv,
    _extract_task_object_context,
    load_task_prompt_context,
)
from ..env.prompts import build_initial_messages


@dataclass(frozen=True)
class AppWorldTaskPrompt:
    instruction: str
    scenario_id: str
    supervisor: Mapping[str, Any] | None = None
    date: str | None = None
    app_descriptions: str | None = None


def _load_task(task_id: str) -> AppWorldTaskPrompt:
    root = os.getenv("APPWORLD_ROOT")
    if root:
        specs_path = Path(root) / "data" / "tasks" / task_id / "specs.json"
        if specs_path.is_file():
            specs = json.loads(specs_path.read_text(encoding="utf-8"))
            scenario_id = task_id.rsplit("_", 1)[0]
            context = load_task_prompt_context(task_id, appworld_root=root)
            return AppWorldTaskPrompt(
                str(specs["instruction"]),
                scenario_id,
                supervisor=context.get("supervisor"),
                date=context.get("date"),
                app_descriptions=context.get("app_descriptions"),
            )
    from appworld.task import Task

    task = Task.load(task_id=task_id, load_ground_truth=False)
    context = _extract_task_object_context(task)
    return AppWorldTaskPrompt(
        task.instruction,
        task.generator_id,
        supervisor=context.get("supervisor"),
        date=context.get("date"),
        app_descriptions=context.get("app_descriptions"),
    )


def _load_mock_task(task_id: str) -> AppWorldTaskPrompt:
    with MockAppWorldEnv(task_id, "rl-dataset") as env:
        return AppWorldTaskPrompt(env.task_instruction, task_id)


def build_rl_dataset(
    task_ids: Iterable[str],
    output_path: str | Path,
    *,
    split: str = "train",
    task_loader: Callable[[str], AppWorldTaskPrompt] | None = None,
    use_mock: bool = False,
    include_fewshot: bool = True,
) -> int:
    """Write one typed Parquet row per task and return the row count."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    load_task = task_loader or (_load_mock_task if use_mock else _load_task)
    schema = pa.schema(
        [
            ("data_source", pa.string()),
            (
                "prompt",
                pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())])),
            ),
            ("ability", pa.string()),
            ("agent_name", pa.string()),
            (
                "reward_model",
                pa.struct([("style", pa.string()), ("ground_truth", pa.string())]),
            ),
            (
                "extra_info",
                pa.struct(
                    [
                        ("task_id", pa.string()),
                        ("scenario_id", pa.string()),
                        ("split", pa.string()),
                        ("agent_name", pa.string()),
                        ("index", pa.int64()),
                    ]
                ),
            ),
        ]
    )
    rows = []
    for index, task_id in enumerate(dict.fromkeys(task_ids)):
        task = load_task(task_id)
        context = load_task_prompt_context(task_id) if not use_mock else {}
        supervisor = (
            task.supervisor if task.supervisor is not None else context.get("supervisor")
        )
        date = task.date if task.date is not None else context.get("date")
        app_descriptions = (
            task.app_descriptions
            if task.app_descriptions is not None
            else context.get("app_descriptions")
        )
        rows.append(
            {
                "data_source": "appworld",
                "prompt": build_initial_messages(
                    task.instruction,
                    include_fewshot=include_fewshot,
                    supervisor=supervisor,
                    date=date,
                    app_descriptions=app_descriptions,
                ),
                "ability": "appworld",
                "agent_name": "appworld",
                "reward_model": {"style": "rule", "ground_truth": task_id},
                "extra_info": {
                    "task_id": task_id,
                    "scenario_id": str(task.scenario_id),
                    "split": split,
                    "agent_name": "appworld",
                    "index": index,
                },
            }
        )
    table = pa.Table.from_pylist(rows, schema=schema)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=output.parent, suffix=".parquet", delete=False
    ) as temporary:
        temp_path = Path(temporary.name)
    try:
        pq.write_table(table, temp_path)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    return len(rows)

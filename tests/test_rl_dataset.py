"""Tests for RL dataset Parquet construction with LOOP 1-shot prompts and metadata."""

import json
from pathlib import Path

import pyarrow.parquet as pq

from cot_proxy.data.rl_dataset import AppWorldTaskPrompt, build_rl_dataset
from cot_proxy.env.prompts import APPWORLD_SYSTEM_PROMPT, LOOP_SYSTEM_PROMPT


def test_build_rl_dataset_defaults_to_loop_fewshot_and_loads_specs_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    specs_dir = tmp_path / "data" / "tasks" / "sc42_1"
    specs_dir.mkdir(parents=True)
    (specs_dir / "specs.json").write_text(
        json.dumps(
            {
                "instruction": "Find my most liked song on Spotify.",
                "datetime": "2023-05-18T12:00:00",
                "supervisor": {
                    "first_name": "Joyce",
                    "last_name": "Weaver",
                    "email": "joyce-weav@gmail.com",
                    "phone_number": "3155673041",
                },
                "app_descriptions": {"spotify": "Music streaming app."},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("APPWORLD_ROOT", str(tmp_path))

    out_path = tmp_path / "appworld_train.parquet"
    count = build_rl_dataset(["sc42_1", "sc42_1"], out_path, split="train")
    assert count == 1

    table = pq.read_table(out_path)
    row = table.to_pylist()[0]
    prompt = row["prompt"]
    assert len(prompt) == 24
    assert prompt[0] == {"role": "system", "content": LOOP_SYSTEM_PROMPT}
    assert "Joyce Weaver" in prompt[1]["content"]
    assert '"name": "spotify"' in prompt[7]["content"]
    assert "Today's date is: 2023-05-18T12:00:00" in prompt[-1]["content"]
    assert "joyce-weav@gmail.com" in prompt[-1]["content"]
    assert prompt[-1]["content"].endswith("Task: Find my most liked song on Spotify.")
    assert row["extra_info"]["scenario_id"] == "sc42"


def test_build_rl_dataset_zero_shot_option(tmp_path: Path) -> None:
    out_path = tmp_path / "appworld_zero.parquet"
    count = build_rl_dataset(
        ["task-1"],
        out_path,
        split="dev",
        include_fewshot=False,
        task_loader=lambda task_id: AppWorldTaskPrompt(f"Solve {task_id}.", "sc-1"),
    )
    assert count == 1
    row = pq.read_table(out_path).to_pylist()[0]
    assert row["prompt"] == [
        {"role": "system", "content": APPWORLD_SYSTEM_PROMPT},
        {"role": "user", "content": "Solve task-1."},
    ]

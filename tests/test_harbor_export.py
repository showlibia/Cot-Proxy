import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cot_proxy.eval import export_harbor_job
from cot_proxy.schemas import TrajectoryRecord, read_jsonl, write_jsonl


def load(path):
    return json.loads(path.read_bytes())


def student_rows():
    turn = {
        "turn_idx": 0,
        "think": "Inspect this task.",
        "code": "print(42)",
        "observation": "42",
        "had_traceback": False,
        "observation_truncated": False,
        "unclosed_think": False,
        "format_error": False,
    }
    base = {
        "task_id": "task_1",
        "initial_observation": "Find the answer",
        "action_tokens": 10,
        "total_response_tokens": 75,
        "summary_tag_leaked": False,
    }
    return [
        {
            **base,
            "tgc": 1,
            "sgc": 1,
            "num_turns": 1,
            "turns": [turn],
            "completed": True,
        },
        {
            **base,
            "tgc": 0,
            "sgc": 0.5,
            "num_turns": 2,
            "turns": [turn, {**turn, "turn_idx": 1}],
            "stop_reason": "max_turns",
            "hit_max_turns": True,
            "eval_failures": ["Missing update"],
        },
    ]


def test_student_job(tmp_path):
    rows = [{**r, "rollout_idx": 7} for r in student_rows()]
    summary = export_harbor_job(rows, tmp_path, "student")
    job = Path(summary["job_dir"])
    assert summary["num_trials"] == 2 and summary["num_passed"] == 1
    assert Path(summary["jobs_root"]) == job.parent == tmp_path
    assert summary["viewer_command"].startswith("harbor view ")
    cfg = load(job / "config.json")
    assert cfg["job_name"] == "student" and cfg["schema_version"] == 2
    result = load(job / "result.json")
    stats = result["stats"]
    assert result["n_total_trials"] == stats["n_completed_trials"] == 2
    assert stats["n_errored_trials"] == 0
    assert stats["n_output_tokens"] == 20
    group = stats["evals"]["cot-proxy-student__appworld"]
    assert group["reward_stats"]["reward"] == {
        "1.0": ["task_1__r7"],
        "0.0": ["task_1__r7__2"],
    }
    assert group["metrics"] == [{"reward": 0.5, "tgc": 0.5, "sgc": 0.75}]
    assert len(load(job / "lock.json")["trials"]) == 2
    trial = job / "task_1__r7__2"
    tr = load(trial / "result.json")
    assert tr["config"] == load(trial / "config.json")
    assert tr["config"]["job_id"] == result["id"]
    assert tr["verifier_result"]["rewards"] == {"reward": 0, "tgc": 0, "sgc": 0.5}
    assert (
        load(trial / "lock.json")["task"]["digest"] == "sha256:" + tr["task_checksum"]
    )
    trajectory = load(trial / "agent/trajectory.json")
    assert trajectory["schema_version"] == "ATIF-v1.8"
    assert trajectory["final_metrics"] == {
        "total_steps": 3,
        "total_completion_tokens": 10,
    }
    extra = trajectory["extra"]
    assert extra["total_response_tokens"] == 75
    assert extra["summary_tag_leaked"] is False and extra["stop_reason"] == "max_turns"
    assert extra["failure_tags"] == ["budget_max_turns", "tool_level_loop"]
    assert extra["eval_failures"] == ["Missing update"]
    assert (
        extra
        == tr["agent_result"]["metadata"]
        == load(trial / "verifier/reward-details.json")
    )
    assert "Missing update" in (trial / "verifier/test-stdout.txt").read_text()
    first, *actions = trajectory["steps"]
    assert first == {"step_id": 1, "source": "user", "message": "Find the answer"}
    for step_id, action in enumerate(actions, 2):
        assert action["step_id"] == step_id and action["source"] == "agent"
        assert action["reasoning_content"] == "Inspect this task."
        (call,) = action["tool_calls"]
        assert (call["function_name"], call["arguments"]) == (
            "python_exec",
            {"code": "print(42)"},
        )
        assert action["observation"]["results"] == [
            {"source_call_id": call["tool_call_id"], "content": "42"}
        ]
    assert actions[0]["tool_calls"] != actions[1]["tool_calls"]


def test_teacher_job(tmp_path):
    row = TrajectoryRecord.model_validate(
        {
            "trajectory_id": "demo",
            "teacher_model": "teacher",
            "task_id": "task_2",
            "rollout_idx": 1,
            "task_instruction": "Read my title",
            "tgc": 1,
            "sgc": 1,
            "turns": [
                {
                    "turn_idx": 0,
                    "observation": "Read my title",
                    "reasoning_summary": "Inspect title",
                    "raw_response": "```python\nprint(title)\n```",
                    "code": "print(title)",
                    "env_output": "Résumé",
                    "usage": {"input_tokens": 20, "output_tokens": 9},
                }
            ],
        }
    )
    job = Path(export_harbor_job([row], tmp_path)["job_dir"])
    trajectory = load(job / "task_2__r1/agent/trajectory.json")
    user, agent = trajectory["steps"]
    assert trajectory["agent"]["model_name"] == "teacher"
    assert user["message"] == row.task_instruction and user["source"] == "user"
    assert agent["reasoning_content"] == "Inspect title"
    assert agent["message"] == row.turns[0].raw_response
    assert agent["observation"]["results"][0]["content"] == "Résumé"
    assert trajectory["final_metrics"] == {
        "total_steps": 2,
        "total_prompt_tokens": 20,
        "total_completion_tokens": 9,
    }


def test_incomplete_traces_and_atomic_export(tmp_path):
    rows = [
        {"task_id": "../item", "tgc": 0, "error": "service offline"},
        {
            "task_id": "../item",
            "tgc": 0,
            "turns": [
                {"code": "", "observation": "Missing code", "format_error": True}
            ],
        },
    ]
    with pytest.raises(ValueError):
        export_harbor_job(rows, tmp_path, "../other")
    with pytest.raises(KeyError):
        export_harbor_job([*rows, {}], tmp_path, "job")
    assert list(tmp_path.iterdir()) == []
    job = Path(export_harbor_job(rows, tmp_path, "job")["job_dir"])
    assert load(job / "result.json")["stats"]["n_errored_trials"] == 1
    tr1, tr2 = sorted(job.glob("*/agent/trajectory.json"))
    assert load(tr1)["steps"][0]["source"] == "system"
    (step,) = load(tr2)["steps"]
    assert "tool_calls" not in step and step["observation"]["results"] == [
        {"content": "Missing code"}
    ]
    with pytest.raises(FileExistsError):
        export_harbor_job([], tmp_path, "job")
    assert load(job / "result.json")["n_total_trials"] == 2


def cli(script, *args):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.check_output(
        [sys.executable, str(root / "scripts" / script), *map(str, args)],
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    return json.loads(result)


@pytest.mark.parametrize("triage_only", [False, True])
def test_audit_cli(tmp_path, triage_only):
    source = tmp_path / "rollouts.jsonl.gz"
    write_jsonl(source, student_rows())
    jobs = tmp_path / "Harbor jobs"
    summary = cli(
        "08_analyze_bad_cases.py",
        source,
        "--output-report",
        tmp_path / "audit.json",
        "--export-harbor-dir",
        jobs,
        "--harbor-job-name",
        "audit",
        *(["--harbor-triage-only"] if triage_only else []),
    )
    job = jobs / "audit"
    assert Path(summary["harbor_job_dir"]) == job
    assert str(jobs) in summary["harbor_view_command"]
    trials = sorted(job.glob("*/result.json"))
    assert [load(t)["verifier_result"]["rewards"]["reward"] for t in trials] == (
        [0] if triage_only else [1, 0]
    )


def test_mock_eval_cli(tmp_path):
    out = tmp_path / "eval"
    summary = cli(
        "07_eval_checkpoint.py",
        "--checkpoint",
        "test-model",
        "--use-mock",
        "--limit-tasks",
        1,
        "--output-dir",
        out,
        "--export-harbor-dir",
        tmp_path / "jobs",
    )
    (row,) = read_jsonl(out / "rollouts.jsonl.gz")
    job = Path(summary["harbor_job_dir"])
    (result,) = job.glob("*/result.json")
    assert load(result)["verifier_result"]["rewards"]["reward"] == row["tgc"]
    trajectory = load(result.parent / "agent/trajectory.json")
    assert trajectory["agent"]["model_name"] == "test-model"
    assert trajectory["steps"][-1]["reasoning_content"] == row["turns"][-1]["think"]

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cot_proxy.eval import export_harbor_job
from cot_proxy.eval.harbor_export import _display_model_name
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
        assert action["message"] == ""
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


def test_abnormal_student_turn_banners(tmp_path):
    think_with_fence = "Need to call API.\n```python\nprint(apis.gmail.show_profile())\n```"
    think_plain = "Still planning the next step..."
    row = {
        "task_id": "task_abnormal",
        "tgc": 0,
        "sgc": 0,
        "num_turns": 4,
        "turns": [
            {
                "turn_idx": 0,
                "think": "Normal step",
                "code": "print(1)",
                "observation": "1",
                "unclosed_think": False,
                "format_error": False,
            },
            {
                "turn_idx": 1,
                "think": think_with_fence,
                "code": "",
                "observation": "No code executed",
                "unclosed_think": True,
                "format_error": True,
            },
            {
                "turn_idx": 2,
                "think": think_plain,
                "code": "",
                "observation": "No code executed",
                "unclosed_think": True,
                "format_error": False,
            },
            {
                "turn_idx": 3,
                "think": "Forgot code fence",
                "code": "",
                "observation": "Missing code",
                "unclosed_think": False,
                "format_error": True,
            },
        ],
    }
    job = Path(export_harbor_job([row], tmp_path, "abnormal")["job_dir"])
    trajectory = load(job / "task_abnormal__r0/agent/trajectory.json")
    normal, unclosed_fenced, unclosed_plain, format_err = trajectory["steps"]

    assert normal["message"] == ""
    assert normal["reasoning_content"] == "Normal step"

    assert unclosed_fenced["message"] == (
        "[unclosed_think] Missing </think> before <|im_end|> "
        "(fenced Python block found inside unclosed <think>; not executed)"
    )
    assert unclosed_fenced["reasoning_content"] == think_with_fence
    assert unclosed_fenced["extra"]["unclosed_think"] is True
    assert unclosed_fenced["extra"]["format_error"] is True

    assert unclosed_plain["message"] == (
        "[unclosed_think] Missing </think> before <|im_end|> "
        "(no Python action executed)"
    )
    assert unclosed_plain["reasoning_content"] == think_plain
    assert unclosed_plain["extra"]["unclosed_think"] is True

    assert format_err["message"] == (
        "[format_error] No fenced Python action block found; no action executed"
    )
    assert format_err["reasoning_content"] == "Forgot code fence"
    assert format_err["extra"]["unclosed_think"] is False
    assert format_err["extra"]["format_error"] is True


def test_display_model_name_and_provenance(tmp_path):
    assert _display_model_name(None) is None
    assert _display_model_name("   ") is None
    assert _display_model_name("Qwen/Qwen3-4B-Thinking-2507") == (
        "Qwen/Qwen3-4B-Thinking-2507"
    )
    assert _display_model_name("test-model") == "test-model"
    assert (
        _display_model_name(
            "/home/aiseon/storage1/wenbinxing/Cot-Proxy/checkpoints/sft_ep5/cot_proxy/merged_ep4"
        )
        == "sft_ep5/merged_ep4"
    )
    assert (
        _display_model_name(
            "/home/aiseon/storage1/wenbinxing/Cot-Proxy/checkpoints/sft/cot_proxy/merged"
        )
        == "sft/merged"
    )
    assert (
        _display_model_name(r"C:\Users\alice\checkpoints\grpo_v2\cot_proxy\step_50")
        == "grpo_v2/step_50"
    )
    assert _display_model_name("~/checkpoints/sft_ep5/merged_ep3") == "sft_ep5/merged_ep3"
    assert _display_model_name("org/sub/model_v1") == "sub/model_v1"

    full_path = "/home/aiseon/storage1/wenbinxing/Cot-Proxy/checkpoints/sft_ep5/cot_proxy/merged_ep4"
    short_job = Path(
        export_harbor_job(
            student_rows()[:1], tmp_path, "ckpt-job", model_name=full_path
        )["job_dir"]
    )
    cfg = load(short_job / "config.json")
    assert cfg["agents"] == [
        {"name": "cot-proxy-student", "model_name": "sft_ep5/merged_ep4"}
    ]
    tr = load(short_job / "task_1__r0/result.json")
    traj = load(short_job / "task_1__r0/agent/trajectory.json")
    assert tr["agent_info"]["model_info"] == {"name": "sft_ep5/merged_ep4"}
    assert traj["agent"]["model_name"] == "sft_ep5/merged_ep4"
    assert traj["extra"]["model_path"] == full_path
    assert tr["agent_result"]["metadata"]["model_path"] == full_path

    hf_job = Path(
        export_harbor_job(
            student_rows()[:1],
            tmp_path,
            "hf-job",
            model_name="Qwen/Qwen3-4B-Thinking-2507",
        )["job_dir"]
    )
    hf_tr = load(hf_job / "task_1__r0/result.json")
    hf_traj = load(hf_job / "task_1__r0/agent/trajectory.json")
    assert hf_traj["agent"]["model_name"] == "Qwen/Qwen3-4B-Thinking-2507"
    assert "model_path" not in hf_traj["extra"]
    assert "model_path" not in hf_tr["agent_result"]["metadata"]


def test_audit_cli_harbor_model_name(tmp_path):
    source = tmp_path / "rollouts.jsonl.gz"
    write_jsonl(source, student_rows()[:1])
    jobs = tmp_path / "jobs"
    full_path = "/home/user/checkpoints/sft_ep5/cot_proxy/merged_ep5"
    cli(
        "08_analyze_bad_cases.py",
        source,
        "--output-report",
        tmp_path / "audit.json",
        "--export-harbor-dir",
        jobs,
        "--harbor-job-name",
        "sft-ep5-val",
        "--harbor-model-name",
        full_path,
    )
    cfg = load(jobs / "sft-ep5-val/config.json")
    assert cfg["agents"][0]["model_name"] == "sft_ep5/merged_ep5"
    traj = load(jobs / "sft-ep5-val/task_1__r0/agent/trajectory.json")
    assert traj["extra"]["model_path"] == full_path

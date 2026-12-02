"""Tests for rollout trace persistence, veRL ckpt/rollout overrides, and bad-case analysis."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cot_proxy.env.appworld_env import AppWorldEvalResult, MockAppWorldEnv
from cot_proxy.eval import analyze_rollouts, classify_bad_case, evaluate_appworld
from cot_proxy.rl.appworld_agent_loop import AppWorldAgentLoop, TokenGeneration
from cot_proxy.schemas import read_jsonl, write_jsonl


class _ToyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return bytes(token_ids).decode("utf-8")

    def apply_chat_template(
        self, messages: list[dict[str, str]], **kwargs: object
    ) -> str:
        return (
            "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            )
            + "<|im_start|>assistant\n<think>\n"
        )


class _ScriptedServer:
    def __init__(self, *texts: str) -> None:
        self._items = iter(texts)

    async def generate(self, **kwargs: object) -> TokenGeneration:
        text = next(self._items)
        return TokenGeneration(list(text.encode("utf-8")))


class _FailingEvalEnv(MockAppWorldEnv):
    def evaluate(self) -> AppWorldEvalResult:
        return AppWorldEvalResult(
            tgc=0.0,
            sgc=0.0,
            completed=self._completed,
            details={
                "scenario_id": "sc_fail",
                "fails": [{"label": "email_not_sent"}],
            },
        )


def _bash() -> str:
    if os.name == "nt":
        git_exec = subprocess.check_output(["git", "--exec-path"], text=True).strip()
        return str(Path(git_exec).parents[2] / "bin/bash.exe")
    return "bash"


def test_write_and_read_jsonl_gzip_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "traces.jsonl.gz"
    rows = [{"task_id": "a_1", "tgc": 1.0}, {"task_id": "b_1", "tgc": 0.0}]
    write_jsonl(target, rows)
    assert list(read_jsonl(target)) == rows


@pytest.mark.asyncio
async def test_agent_loop_rollout_log_failures_only_captures_turns_and_eval_failures(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "failures.jsonl"

    # 1) Passing rollout -> skipped in failures_only mode
    pass_server = _ScriptedServer(
        "Done.\n</think>\n```python\napis.supervisor.complete_task()\n```<|im_end|>"
    )
    pass_loop = AppWorldAgentLoop(
        tokenizer=_ToyTokenizer(),
        server_manager=pass_server,
        use_mock=True,
        rollout_log_path=log_path,
        rollout_log_mode="failures_only",
    )
    out_ok = await pass_loop.run({}, task_id="ok_1")
    assert out_ok.reward_score == 1.0
    assert not log_path.exists()

    # 2) Failing rollout with traceback -> logged with full turns + eval_failures
    fail_server = _ScriptedServer(
        "Try.\n</think>\n```python\nbad()\n```<|im_end|>",
        "Finish.\n</think>\n```python\napis.supervisor.complete_task()\n```<|im_end|>",
    )
    fail_loop = AppWorldAgentLoop(
        tokenizer=_ToyTokenizer(),
        server_manager=fail_server,
        env_factory=lambda task_id, experiment_name, **_: _FailingEvalEnv(
            task_id,
            experiment_name,
            script=["Traceback (most recent call last):\nNameError: bad", "ok"],
        ),
        rollout_log_path=log_path,
        rollout_log_mode="failures_only",
    )
    out_fail = await fail_loop.run({}, task_id="bad_1")
    assert out_fail.reward_score == 0.0
    logged = list(read_jsonl(log_path))
    assert len(logged) == 1
    rec = logged[0]
    assert rec["task_id"] == "bad_1"
    assert rec["stop_reason"] == "completed"
    assert rec["traceback_turns"] == 1
    assert rec["eval_failures"] == ["email_not_sent"]
    assert len(rec["turns"]) == 2
    assert rec["turns"][0]["had_traceback"] is True
    assert rec["turns"][0]["think"] == "Try."
    assert rec["turns"][0]["code"] == "bad()"


@pytest.mark.asyncio
async def test_evaluate_appworld_writes_rollouts_gz_and_bad_cases(
    tmp_path: Path,
) -> None:
    server = _ScriptedServer(
        "Solve.\n</think>\n```python\napis.supervisor.complete_task()\n```<|im_end|>",
        "Oops.\n</think>\n```python\nprint(1)\n```<|im_end|>",
    )
    summary = await evaluate_appworld(
        _ToyTokenizer(),
        server.generate,
        checkpoint="ckpt",
        split="val",
        task_ids=["t_ok", "t_fail"],
        use_mock=True,
        max_turns=1,
        output_dir=tmp_path,
    )
    assert summary.tgc == pytest.approx(0.5)
    rollouts = list(read_jsonl(tmp_path / "rollouts.jsonl.gz"))
    bad_cases = list(read_jsonl(tmp_path / "bad_cases.jsonl"))
    assert len(rollouts) == 2
    assert [r["task_id"] for r in bad_cases] == ["t_fail"]
    assert bad_cases[0]["stop_reason"] == "max_turns"
    assert len(bad_cases[0]["turns"]) == 1


def test_bad_case_analysis_buckets_and_cli_exports(tmp_path: Path) -> None:
    records = [
        {"task_id": "t_sat", "tgc": 1.0, "num_turns": 4, "completed": True},
        {
            "task_id": "t_part",
            "tgc": 1.0,
            "num_turns": 6,
            "completed": True,
            "turns": [{"turn_idx": 0, "code": "complete_task()"}],
        },
        {
            "task_id": "t_part",
            "tgc": 0.0,
            "num_turns": 10,
            "completed": True,
            "eval_failures": ["missing_venmo_payment"],
        },
        {
            "task_id": "t_zero",
            "tgc": 0.0,
            "num_turns": 50,
            "completed": False,
            "hit_max_turns": True,
            "stop_reason": "max_turns",
            "traceback_turns": 20,
            "observation_truncated_turns": 3,
        },
        {
            "task_id": "t_fmt",
            "tgc": 0.0,
            "num_turns": 2,
            "completed": False,
            "unclosed_think_turns": 1,
            "format_error_turns": 1,
            "summary_tag_leaked": True,
        },
    ]
    assert classify_bad_case(records[0]) == []
    assert "logic_or_side_effect" in classify_bad_case(records[2])
    assert "budget_max_turns" in classify_bad_case(records[3])
    assert "execution_traceback" in classify_bad_case(records[3])
    assert "format_unclosed_think" in classify_bad_case(records[4])
    assert "summary_leakage" in classify_bad_case(records[4])

    analysis = analyze_rollouts(records)
    assert analysis["zero_pass_task_ids"] == ["t_fmt", "t_zero"]
    assert analysis["partial_pass_task_ids"] == ["t_part"]
    assert analysis["saturated_task_ids"] == ["t_sat"]
    assert analysis["top_eval_failures"] == [
        {"failure": "missing_venmo_payment", "count": 1}
    ]

    in_gz = tmp_path / "probe_rollouts.jsonl.gz"
    write_jsonl(in_gz, records)
    report_path = tmp_path / "report.json"
    zero_txt = tmp_path / "zero_pass.txt"
    rft_gz = tmp_path / "rft_pos.jsonl.gz"
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    subprocess.run(
        [
            sys.executable,
            "scripts/08_analyze_bad_cases.py",
            str(in_gz),
            "--output-report",
            str(report_path),
            "--export-zero-pass-tasks",
            str(zero_txt),
            "--export-rft-positives",
            str(rft_gz),
        ],
        env=env,
        check=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["num_failed_rollouts"] == 3
    assert zero_txt.read_text(encoding="utf-8").splitlines() == ["t_fmt", "t_zero"]
    positives = list(read_jsonl(rft_gz))
    assert len(positives) == 2
    assert all(r["tgc"] == 1.0 for r in positives)


def test_stage2_launcher_emits_rollout_dirs_and_ckpt_retention() -> None:
    base_env = {
        **os.environ,
        "PYTHON_BIN": Path(sys.executable).as_posix(),
        "ALGORITHM": "grpo",
        "ROLLOUT_LOG_PATH": "outputs/rl/grpo/failures.jsonl",
        "ROLLOUT_LOG_MODE": "failures_only",
    }
    output = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=base_env,
        text=True,
    )
    cfg = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.splitlines())
    }
    assert cfg["trainer.max_actor_ckpt_to_keep"] == 2
    assert cfg["trainer.rollout_data_dir"].endswith("grpo/train_rollouts") or cfg[
        "trainer.rollout_data_dir"
    ].endswith("grpo\\train_rollouts")
    assert cfg["trainer.validation_data_dir"].endswith("grpo/val_rollouts") or cfg[
        "trainer.validation_data_dir"
    ].endswith("grpo\\val_rollouts")
    assert (
        cfg["++ray_kwargs.ray_init.runtime_env.env_vars.ROLLOUT_LOG_PATH"]
        == "outputs/rl/grpo/failures.jsonl"
    )
    assert (
        cfg["++ray_kwargs.ray_init.runtime_env.env_vars.ROLLOUT_LOG_MODE"]
        == "failures_only"
    )

    off_env = {
        **base_env,
        "MAX_CKPT_TO_KEEP": "none",
        "ROLLOUT_DATA_DIR": "off",
        "VAL_DATA_DIR": "off",
    }
    output_off = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=off_env,
        text=True,
    )
    cfg_off = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output_off.splitlines())
    }
    assert "trainer.max_actor_ckpt_to_keep" not in cfg_off
    assert "trainer.rollout_data_dir" not in cfg_off
    assert "trainer.validation_data_dir" not in cfg_off

import json
import os
import subprocess
import sys
from pathlib import Path

from cot_proxy.data.formatting import (
    EMPTY_THINK_PREFILL,
    SimpleWhitespaceTokenizer,
    format_trajectory,
    is_closed_replay_record,
    student_rollout_to_trajectory,
)
from cot_proxy.env.prompts import APPWORLD_SYSTEM_PROMPT
from cot_proxy.schemas import (
    FormattedSample,
    ReplayRecord,
    TrajectoryRecord,
    TurnRecord,
    read_jsonl,
    write_jsonl,
)


def test_prepare_datasets_cli_canonical_masks_and_loop_options(tmp_path):
    raw_teacher = tmp_path / "raw_teacher.jsonl"
    raw_replay = tmp_path / "raw_replay.jsonl"
    out_teacher = tmp_path / "teacher.jsonl"
    out_replay = tmp_path / "replay.jsonl"
    out_rl = tmp_path / "rl.parquet"
    out_audit = tmp_path / "audit.json"

    long_obs = "\n".join(f"row_{i} value_{i}" for i in range(40))
    write_jsonl(
        raw_teacher,
        [
            TrajectoryRecord(
                trajectory_id="t1:0",
                task_id="t1",
                rollout_idx=0,
                system_prompt=APPWORLD_SYSTEM_PROMPT,
                task_instruction="Find playlists.",
                turns=[
                    TurnRecord(
                        turn_idx=0,
                        observation="Find playlists.",
                        raw_response="```python\nprint(1)\n```",
                        code="print(1)",
                        reasoning_summary="Inspect.",
                    ),
                    TurnRecord(
                        turn_idx=1,
                        observation=long_obs,
                        raw_response="```python\ncomplete_task()\n```",
                        code="complete_task()",
                        reasoning_summary=None,
                    ),
                ],
            )
        ],
    )
    write_jsonl(
        raw_replay,
        [
            ReplayRecord(
                sample_id="r1",
                source="OpenR1-Math",
                prompt="1 + 1?",
                response="<think>\nAdd them.\n</think>\n\n2<|im_end|>",
            )
        ],
    )

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "03_prepare_datasets.py"
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--sft-config",
            str(repo_root / "configs" / "sft_cot_proxy.yaml"),
            "--raw-teacher-jsonl",
            str(raw_teacher),
            "--raw-replay-jsonl",
            str(raw_replay),
            "--output-teacher-jsonl",
            str(out_teacher),
            "--output-replay-jsonl",
            str(out_replay),
            "--rl-output-parquet",
            str(out_rl),
            "--audit-report",
            str(out_audit),
            "--use-mock-tokenizer",
            "--use-mock-env",
            "--max-observation-tokens",
            "25",
            "--max-truncated-turns",
            "-1",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    audit = json.loads(out_audit.read_text(encoding="utf-8"))
    assert audit["max_length"] == 32768
    assert audit["empty_think_mask_rate"] == 1.0
    assert audit["num_exported_teacher_samples"] == 1
    assert audit["num_exported_replay_samples"] == 1
    assert result.stdout.strip().startswith("{")

    teacher_samples = [
        FormattedSample.model_validate(row) for row in read_jsonl(out_teacher)
    ]
    replay_samples = [
        FormattedSample.model_validate(row) for row in read_jsonl(out_replay)
    ]
    assert len(teacher_samples) == 1
    assert len(replay_samples) == 1
    # Verify canonical EMPTY_THINK_PREFILL token count matches masked think tokens.
    tok = SimpleWhitespaceTokenizer()
    assert teacher_samples[0].num_masked_think_tokens == 2 * len(
        tok.encode(EMPTY_THINK_PREFILL, add_special_tokens=False)
    )
    # Replay sample must mask prompt + <think>\n (so supervised < total).
    assert 0 < replay_samples[0].num_supervised_tokens < len(replay_samples[0].input_ids)
    assert audit["num_observation_overflow_trajectories"] == 1
    assert audit["num_observation_overflow_turns"] == 1
    assert audit["num_dropped_overflow_trajectories"] == 0

    # Default (--max-truncated-turns 0) drops trajectories overflowing student token budget.
    strict_teacher = tmp_path / "teacher_strict.jsonl"
    strict_audit = tmp_path / "audit_strict.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--sft-config",
            str(repo_root / "configs" / "sft_cot_proxy.yaml"),
            "--raw-teacher-jsonl",
            str(raw_teacher),
            "--raw-replay-jsonl",
            str(raw_replay),
            "--output-teacher-jsonl",
            str(strict_teacher),
            "--output-replay-jsonl",
            str(tmp_path / "replay_strict.jsonl"),
            "--rl-output-parquet",
            str(tmp_path / "rl_strict.parquet"),
            "--audit-report",
            str(strict_audit),
            "--use-mock-tokenizer",
            "--use-mock-env",
            "--max-observation-tokens",
            "25",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    strict_report = json.loads(strict_audit.read_text(encoding="utf-8"))
    assert strict_report["num_dropped_overflow_trajectories"] == 1
    assert strict_report["num_exported_teacher_samples"] == 0
    assert list(read_jsonl(strict_teacher)) == []


def test_native_think_rft_anchor_and_closed_replay_filtering(tmp_path):
    assert is_closed_replay_record(
        ReplayRecord(
            sample_id="ok",
            source="OpenR1-Math",
            prompt="p",
            response="<think>\nStep.\n</think>\n\n42<|im_end|>",
        )
    )
    assert not is_closed_replay_record(
        ReplayRecord(
            sample_id="unclosed",
            source="OpenR1-Math",
            prompt="p",
            response="<think>\nStill thinking forever...",
        )
    )
    assert not is_closed_replay_record(
        ReplayRecord(
            sample_id="empty_after",
            source="OpenR1-Math",
            prompt="p",
            response="<think>\nDone.\n</think>\n<|im_end|>",
        )
    )

    clean_rollout = {
        "task_id": "t_sft",
        "rollout_idx": 0,
        "scenario_id": "t",
        "tgc": 1.0,
        "sgc": 1.0,
        "completed": True,
        "unclosed_think_turns": 0,
        "observation_truncated_turns": 0,
        "format_error_turns": 0,
        "summary_tag_leaked": False,
        "task_instruction": "Count playlists.",
        "turns": [
            {
                "turn_idx": 0,
                "think": "Check playlists cleanly.",
                "code": "print(len(playlists))",
                "observation": "3",
                "observation_truncated": False,
                "unclosed_think": False,
                "format_error": False,
            },
            {
                "turn_idx": 1,
                "think": "Submit answer 3.",
                "code": "apis.supervisor.complete_task(answer=3, status='success')",
                "observation": "done",
                "observation_truncated": False,
                "unclosed_think": False,
                "format_error": False,
            },
        ],
    }
    rec = student_rollout_to_trajectory(clean_rollout, allowed_task_ids={"t_sft"})
    assert rec is not None
    assert rec.turns[0].observation == "Count playlists."
    assert rec.turns[0].env_output == "3"
    assert rec.turns[1].observation == "3"

    # Disallowed split, unclosed think, overflow, or summary leak must be rejected.
    assert student_rollout_to_trajectory(clean_rollout, allowed_task_ids={"other"}) is None
    assert student_rollout_to_trajectory({**clean_rollout, "unclosed_think_turns": 1}) is None
    assert student_rollout_to_trajectory({**clean_rollout, "observation_truncated_turns": 1}) is None
    assert student_rollout_to_trajectory({**clean_rollout, "summary_tag_leaked": True}) is None

    tok = SimpleWhitespaceTokenizer()
    sample = format_trajectory(rec, tok, 4000, mode="native_think", use_loop_prompt=True)
    decoded = tok.decode(sample.input_ids)
    supervised = tok.decode([lbl for lbl in sample.labels if lbl != -100])
    assert sample.num_masked_think_tokens == 0
    assert sample.num_turns_kept == 2
    assert "<|im_start|>assistant\n<think>\nCheck playlists cleanly.\n</think>\n\n```python\nprint(len(playlists))\n```<|im_end|>" in decoded
    assert "Check playlists cleanly.\n</think>\n\n```python\nprint(len(playlists))\n```<|im_end|>" in supervised
    assert "<|im_start|>user\nOutput:\n```\n3\n```<|im_end|>\n" in decoded
    assert "<summary>" not in supervised

    # End-to-end CLI test: mixes Luna cot_proxy + clean RL self-rollout + closed replay only.
    raw_teacher = tmp_path / "luna.jsonl"
    raw_replay = tmp_path / "replay.jsonl"
    self_rollouts = tmp_path / "self_rollouts.jsonl"
    splits_json = tmp_path / "splits.json"
    out_teacher = tmp_path / "out_teacher.jsonl"
    out_replay = tmp_path / "out_replay.jsonl"
    out_rl = tmp_path / "out_rl.parquet"
    out_audit = tmp_path / "out_audit.json"

    splits_json.write_text(json.dumps({"splits": {"sft": ["t_sft"]}}), encoding="utf-8")
    write_jsonl(
        raw_teacher,
        [
            TrajectoryRecord(
                trajectory_id="luna:0",
                task_id="t_sft",
                rollout_idx=0,
                system_prompt=APPWORLD_SYSTEM_PROMPT,
                task_instruction="Count playlists.",
                turns=[
                    TurnRecord(
                        turn_idx=0,
                        observation="Count playlists.",
                        raw_response="```python\nprint(3)\n```",
                        code="print(3)",
                        env_output="3",
                        reasoning_summary="Print count.",
                    ),
                    TurnRecord(
                        turn_idx=1,
                        observation="3",
                        raw_response="```python\ncomplete_task()\n```",
                        code="complete_task()",
                        reasoning_summary="Complete.",
                    ),
                ],
                tgc=1.0,
                sgc=1.0,
                completed=True,
                num_turns=2,
            )
        ],
    )
    write_jsonl(
        self_rollouts,
        [
            clean_rollout,
            {**clean_rollout, "task_id": "test_leak", "rollout_idx": 1},
            {**clean_rollout, "rollout_idx": 2, "unclosed_think_turns": 1},
        ],
    )
    write_jsonl(
        raw_replay,
        [
            ReplayRecord(
                sample_id="closed_1",
                source="OpenR1-Math",
                prompt="1 + 1?",
                response="<think>\nAdd.\n</think>\n\n2<|im_end|>",
            ),
            ReplayRecord(
                sample_id="unclosed_1",
                source="OpenR1-Math",
                prompt="2 + 2?",
                response="<think>\nNever finished...",
            ),
        ],
    )

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "03_prepare_datasets.py"
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--sft-config",
            str(repo_root / "configs" / "sft_resft_luna_v2.yaml"),
            "--raw-teacher-jsonl",
            str(raw_teacher),
            "--raw-replay-jsonl",
            str(raw_replay),
            "--self-rollouts-jsonl",
            str(self_rollouts),
            "--self-rollouts-split-json",
            str(splits_json),
            "--self-rollouts-split-key",
            "sft",
            "--output-teacher-jsonl",
            str(out_teacher),
            "--output-replay-jsonl",
            str(out_replay),
            "--rl-output-parquet",
            str(out_rl),
            "--audit-report",
            str(out_audit),
            "--use-mock-tokenizer",
            "--use-mock-env",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(out_audit.read_text(encoding="utf-8"))
    assert report["num_self_rollout_candidates"] == 3
    assert report["num_self_rollout_kept"] == 1
    assert report["num_dropped_unclosed_replay"] == 1
    assert report["num_exported_teacher_samples"] == 2
    assert report["num_exported_replay_samples"] == 1
    assert report["empty_think_mask_rate"] == 1.0
    exported_teacher = list(read_jsonl(out_teacher))
    assert [row["metadata"]["format_mode"] for row in exported_teacher] == [
        "cot_proxy",
        "native_think",
    ]

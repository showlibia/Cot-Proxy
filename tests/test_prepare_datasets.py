import json
import os
import subprocess
import sys
from pathlib import Path

from cot_proxy.data.formatting import EMPTY_THINK_PREFILL, SimpleWhitespaceTokenizer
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

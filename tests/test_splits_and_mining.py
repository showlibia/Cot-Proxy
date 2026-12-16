"""Tests for stratified AppWorld scenario splits and Stage 2 RL hard-task mining."""

from pathlib import Path

from cot_proxy.data.splits import (
    ScenarioMeta,
    build_stratified_appworld_splits,
    combine_rl_task_ids,
    filter_rl_tasks_by_probe,
    filter_trajectories_by_task_ids,
    mine_hard_sft_tasks,
)
from cot_proxy.schemas import TrajectoryRecord, TurnRecord, write_jsonl


def _synthetic_49_scenarios() -> list[ScenarioMeta]:
    apps_cycle = [
        ("spotify",),
        ("phone",),
        ("venmo",),
        ("file_system",),
        ("simple_note",),
    ]
    scenarios: list[ScenarioMeta] = []
    idx = 0
    for diff, total, train_count in ((1, 22, 12), (2, 20, 12), (3, 7, 6)):
        for i in range(total):
            sc_id = f"sc{diff}_{i:02d}"
            src = "train" if i < train_count else "dev"
            scenarios.append(
                ScenarioMeta(
                    scenario_id=sc_id,
                    source_split=src,
                    difficulty=diff,
                    task_ids=(f"{sc_id}_1", f"{sc_id}_2", f"{sc_id}_3"),
                    required_apps=apps_cycle[idx % len(apps_cycle)],
                )
            )
            idx += 1
    return scenarios


def test_stratified_splits_are_disjoint_and_cover_all_apps() -> None:
    scenarios = _synthetic_49_scenarios()
    manifest = build_stratified_appworld_splits(scenarios, seed=42)

    sft_tasks = set(manifest["splits"]["sft"])
    rl_tasks = set(manifest["splits"]["rl_unseen"])
    val_tasks = set(manifest["splits"]["val"])
    assert len(sft_tasks) == 84
    assert len(rl_tasks) == 48
    assert len(val_tasks) == 15
    assert not (sft_tasks & rl_tasks)
    assert not (sft_tasks & val_tasks)
    assert not (rl_tasks & val_tasks)

    all_apps = {"spotify", "phone", "venmo", "file_system", "simple_note"}
    assert all_apps.issubset(
        set(manifest["summary"]["sft"]["scenarios_by_required_app"])
    )
    assert all_apps.issubset(
        set(manifest["summary"]["rl_unseen"]["scenarios_by_required_app"])
    )
    assert manifest["summary"]["rl_unseen"]["tasks_by_difficulty"] == {
        "1": 18,
        "2": 21,
        "3": 9,
    }


def test_filter_trajectories_and_mine_hard_sft_tasks(tmp_path: Path) -> None:
    turn = TurnRecord(turn_idx=0, observation="obs", raw_response="ok", code="print(1)")
    rec_a = TrajectoryRecord(
        trajectory_id="a_1:0", task_id="a_1", rollout_idx=0, turns=[turn], tgc=1.0
    )
    rec_b = TrajectoryRecord(
        trajectory_id="b_1:0", task_id="b_1", rollout_idx=0, turns=[turn], tgc=1.0
    )
    p1 = tmp_path / "train.jsonl"
    p2 = tmp_path / "dev.jsonl"
    out = tmp_path / "sft_only.jsonl"
    write_jsonl(p1, [rec_a])
    write_jsonl(p2, [rec_b])

    stats = filter_trajectories_by_task_ids([p1, p2], ["a_1"], out)
    assert stats == {
        "total_read": 2,
        "exported_trajectories": 1,
        "unique_tasks_covered": 1,
        "allowed_tasks": 1,
    }

    probe_rows = [
        {"task_id": "a_1", "tgc": 1.0},
        {"task_id": "a_1", "tgc": 1.0},
        {"task_id": "a_1", "tgc": 1.0},
        {"task_id": "a_1", "tgc": 1.0},  # 1.0 -> saturated, skip
        {"task_id": "a_2", "tgc": 1.0},
        {"task_id": "a_2", "tgc": 0.0},
        {"task_id": "a_2", "tgc": 0.0},
        {"task_id": "a_2", "tgc": 0.0},  # 0.25 -> hard, select
        {"task_id": "a_3", "tgc": 0.0},
        {"task_id": "a_3", "tgc": 0.0},
        {"task_id": "a_3", "tgc": 0.0},
        {"task_id": "a_3", "tgc": 0.0},  # 0.0 -> hardest, select
    ]
    mined = mine_hard_sft_tasks(probe_rows, max_pass_rate=0.5, min_pass_rate=0.0)
    assert mined["selected_task_ids"] == ["a_3", "a_2"]
    assert combine_rl_task_ids(["r_1", "a_2"], mined["selected_task_ids"]) == [
        "r_1",
        "a_2",
        "a_3",
    ]


def test_read_jsonl_supports_gzip(tmp_path: Path) -> None:
    import gzip
    from cot_proxy.schemas import read_jsonl

    gz = tmp_path / "sample.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write('{"a": 1}\n\n{"b": "ok"}\n')
    assert list(read_jsonl(gz)) == [{"a": 1}, {"b": "ok"}]


def test_filter_rl_tasks_by_probe_drops_saturated_and_keeps_zero_and_mixed() -> None:
    rows = []
    # t_sat: 8/8 = 1.0 -> drop
    for r in range(8):
        rows.append(
            {
                "task_id": "t_sat",
                "rollout_idx": r,
                "tgc": 1.0,
                "num_turns": 6,
                "completed": True,
                "summary_tag_leaked": False,
            }
        )
    # t_mix: 3/8 = 0.375 -> keep (mixed_variance)
    for r in range(8):
        rows.append(
            {
                "task_id": "t_mix",
                "rollout_idx": r,
                "tgc": 1.0 if r < 3 else 0.0,
                "num_turns": 10,
                "completed": r < 5,
                "summary_tag_leaked": r == 0,
            }
        )
    # t_zero: 0/8 = 0.0 -> keep (zero_pass, for n=32 RL unlocking)
    for r in range(8):
        rows.append(
            {
                "task_id": "t_zero",
                "rollout_idx": r,
                "tgc": 0.0,
                "num_turns": 15,
                "completed": False,
                "summary_tag_leaked": False,
            }
        )
    # t_excl: explicitly excluded
    for r in range(8):
        rows.append({"task_id": "t_excl", "rollout_idx": r, "tgc": 0.0})

    result = filter_rl_tasks_by_probe(
        rows,
        drop_pass_rate_at_or_above=1.0,
        min_pass_rate=0.0,
        exclude_task_ids=["t_excl"],
    )
    assert result["num_evaluated_tasks"] == 4
    assert result["num_selected_tasks"] == 2
    assert result["num_mixed_variance_tasks"] == 1
    assert result["num_zero_pass_tasks"] == 1
    assert result["num_dropped_saturated"] == 1
    assert result["num_dropped_excluded"] == 1
    assert result["selected_task_ids"] == ["t_zero", "t_mix"]
    assert result["dropped_saturated_task_ids"] == ["t_sat"]
    by_id = {row["task_id"]: row for row in result["per_task"]}
    assert by_id["t_mix"]["summary_leakage_rate"] == 0.125
    assert by_id["t_mix"]["completed_rate"] == 0.625


def test_probe_script_mock_drops_all_100_percent_and_writes_manifest(
    tmp_path: Path,
) -> None:
    import json
    import os
    import subprocess
    import sys

    splits_file = tmp_path / "splits.json"
    splits_file.write_text(
        json.dumps(
            {
                "splits": {
                    "sft": ["s_1", "s_2"],
                    "rl_unseen": ["r_1"],
                    "val": ["v_1"],
                }
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "probe_out"
    parquet_path = tmp_path / "filtered.parquet"
    env = {**os.environ, "PYTHONPATH": str(Path("src").resolve())}
    subprocess.run(
        [
            sys.executable,
            "scripts/05b_mine_rl_hard_tasks.py",
            "--splits-json",
            str(splits_file),
            "--probe-splits",
            "sft,rl_unseen",
            "--checkpoint",
            "mock-ckpt",
            "--rollouts-per-task",
            "8",
            "--output-dir",
            str(out_dir),
            "--rl-output-parquet",
            str(parquet_path),
            "--use-mock",
        ],
        env=env,
        check=True,
    )
    manifest = json.loads(
        (out_dir / "filtered_rl_tasks.json").read_text(encoding="utf-8")
    )
    # Mock always completes -> 8/8 = 100% -> all 3 candidate tasks dropped, val untouched.
    assert manifest["num_candidate_tasks"] == 3
    assert manifest["num_dropped_saturated"] == 3
    assert manifest["num_selected_tasks"] == 0
    assert sorted(manifest["dropped_saturated_task_ids"]) == ["r_1", "s_1", "s_2"]
    assert not parquet_path.exists()


def test_obs_overflow_reward_penalty_and_saturated_anchor_mining() -> None:
    import pytest

    from cot_proxy.rl.reward import compute_score

    # TGC == 0 must stay strictly 0.0 regardless of overflow or unclosed counts.
    assert (
        compute_score(
            "appworld",
            "",
            extra_info={"tgc": 0.0, "observation_truncated_turns": 3},
            obs_overflow_step_penalty=0.05,
            obs_overflow_max_penalty=0.25,
        )
        == 0.0
    )
    # Clean passing rollout gets full 1.0.
    assert (
        compute_score(
            "appworld",
            "",
            extra_info={"tgc": 1.0, "observation_truncated_turns": 0},
            obs_overflow_step_penalty=0.05,
            obs_overflow_max_penalty=0.25,
        )
        == 1.0
    )
    # Overflow discount scales at 0.05/turn and caps at 0.25 -> 0.75 floor.
    assert compute_score(
        "appworld",
        "",
        extra_info={"tgc": 1.0, "observation_truncated_turns": 2},
        obs_overflow_step_penalty=0.05,
        obs_overflow_max_penalty=0.25,
    ) == pytest.approx(0.90)
    assert compute_score(
        "appworld",
        "",
        extra_info={"tgc": 1.0, "observation_truncated_turns": 8},
        obs_overflow_step_penalty=0.05,
        obs_overflow_max_penalty=0.25,
    ) == pytest.approx(0.75)
    # Combined multiplicative discount with unclosed_think (worst case 0.80 * 0.75 = 0.60).
    assert compute_score(
        "appworld",
        "",
        extra_info={
            "tgc": 1.0,
            "unclosed_think_turns": 6,
            "observation_truncated_turns": 6,
        },
        unclosed_think_step_penalty=0.05,
        unclosed_think_max_penalty=0.20,
        obs_overflow_step_penalty=0.05,
        obs_overflow_max_penalty=0.25,
    ) == pytest.approx(0.60)

    # Probe filtering with keep_saturated_with_overflow=True and keep_saturated_fraction=0.25.
    rows = []
    for idx in range(4):
        for r in range(4):
            rows.append(
                {
                    "task_id": f"easy{idx}_1",
                    "rollout_idx": r,
                    "tgc": 1.0,
                    "observation_truncated_turns": 1 if idx == 0 else 0,
                }
            )
    filtered = filter_rl_tasks_by_probe(
        rows,
        keep_saturated_fraction=0.25,
        keep_saturated_with_overflow=True,
        seed=42,
    )
    assert filtered["num_saturated_overflow_kept"] == 1
    assert filtered["num_saturated_anchor_kept"] == 1
    assert filtered["num_dropped_saturated"] == 2
    assert "easy0_1" in filtered["selected_task_ids"]
    assert filtered["num_selected_tasks"] == 2

"""Tests for stratified AppWorld scenario splits and Stage 2 RL hard-task mining."""

from pathlib import Path

from cot_proxy.data.splits import (
    ScenarioMeta,
    build_stratified_appworld_splits,
    combine_rl_task_ids,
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

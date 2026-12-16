"""Stratified AppWorld scenario splits and Stage 2 RL hard-task mining."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
from typing import Any

from ..schemas import TrajectoryRecord, read_jsonl, write_jsonl


@dataclass(frozen=True)
class ScenarioMeta:
    scenario_id: str
    source_split: str
    difficulty: int
    task_ids: tuple[str, ...]
    required_apps: tuple[str, ...]


def load_scenario_metadata(
    appworld_root: str | Path | None = None,
    *,
    source_splits: Sequence[str] = ("train", "dev"),
) -> list[ScenarioMeta]:
    """Load scenario-grouped AppWorld task metadata (difficulty + required_apps)."""
    root_val = appworld_root or os.getenv("APPWORLD_ROOT")
    if not root_val:
        raise ValueError("appworld_root or APPWORLD_ROOT must be set")
    data_dir = Path(root_val) / "data"
    by_scenario: dict[str, list[tuple[str, str, int, tuple[str, ...]]]] = defaultdict(
        list
    )
    for split in source_splits:
        ds_file = data_dir / "datasets" / f"{split}.txt"
        if not ds_file.is_file():
            raise FileNotFoundError(f"AppWorld dataset file not found: {ds_file}")
        for line in ds_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            task_id = stripped.split()[0]
            scenario_id = task_id.rsplit("_", 1)[0]
            meta_file = data_dir / "tasks" / task_id / "ground_truth" / "metadata.json"
            apps_file = (
                data_dir / "tasks" / task_id / "ground_truth" / "required_apps.json"
            )
            difficulty = 1
            if meta_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                difficulty = int(meta.get("difficulty") or 1)
            apps: tuple[str, ...] = ()
            if apps_file.is_file():
                raw_apps = json.loads(apps_file.read_text(encoding="utf-8"))
                apps = tuple(sorted(str(a) for a in raw_apps))
            by_scenario[scenario_id].append((task_id, split, difficulty, apps))

    scenarios: list[ScenarioMeta] = []
    for scenario_id in sorted(by_scenario):
        rows = sorted(by_scenario[scenario_id], key=lambda r: r[0])
        splits = {r[1] for r in rows}
        diffs = {r[2] for r in rows}
        all_apps = tuple(sorted({a for r in rows for a in r[3]}))
        scenarios.append(
            ScenarioMeta(
                scenario_id=scenario_id,
                source_split=sorted(splits)[0],
                difficulty=max(diffs),
                task_ids=tuple(r[0] for r in rows),
                required_apps=all_apps,
            )
        )
    return scenarios


def _summarize_scenarios(items: Sequence[ScenarioMeta]) -> dict[str, Any]:
    diffs = Counter(s.difficulty for s in items)
    sources = Counter(s.source_split for s in items)
    apps = Counter(a for s in items for a in s.required_apps)
    return {
        "num_scenarios": len(items),
        "num_tasks": sum(len(s.task_ids) for s in items),
        "scenarios_by_difficulty": {str(k): diffs[k] for k in sorted(diffs)},
        "tasks_by_difficulty": {
            str(k): sum(len(s.task_ids) for s in items if s.difficulty == k)
            for k in sorted(diffs)
        },
        "scenarios_by_source_split": dict(sorted(sources.items())),
        "scenarios_by_required_app": dict(apps.most_common()),
    }


def build_stratified_appworld_splits(
    scenarios: Sequence[ScenarioMeta],
    *,
    sft_per_difficulty: Mapping[int, int] | None = None,
    rl_per_difficulty: Mapping[int, int] | None = None,
    val_per_difficulty: Mapping[int, int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically partition scenarios into disjoint SFT / RL-unseen / Val sets."""
    sft_quota = dict(sft_per_difficulty or {1: 14, 2: 11, 3: 3})
    rl_quota = dict(rl_per_difficulty or {1: 6, 2: 7, 3: 3})
    val_quota = dict(val_per_difficulty or {1: 2, 2: 2, 3: 1})

    buckets: dict[int, list[ScenarioMeta]] = defaultdict(list)
    for sc in scenarios:
        buckets[sc.difficulty].append(sc)

    all_apps = {a for sc in scenarios for a in sc.required_apps}
    best: tuple[list[ScenarioMeta], list[ScenarioMeta], list[ScenarioMeta]] | None = (
        None
    )

    # Try up to 64 deterministic draws to ensure full app coverage in SFT and RL.
    for offset in range(64):
        rng = random.Random(seed + offset)
        sft_list: list[ScenarioMeta] = []
        rl_list: list[ScenarioMeta] = []
        val_list: list[ScenarioMeta] = []
        for diff in sorted(buckets):
            pool = list(buckets[diff])
            rng.shuffle(pool)
            n_sft = sft_quota.get(diff, 0)
            n_rl = rl_quota.get(diff, 0)
            n_val = val_quota.get(diff, 0)
            needed = n_sft + n_rl + n_val
            if needed != len(pool):
                raise ValueError(
                    f"Difficulty {diff}: quota sum {needed} != available scenarios {len(pool)}"
                )
            sft_list.extend(pool[:n_sft])
            rl_list.extend(pool[n_sft : n_sft + n_rl])
            val_list.extend(pool[n_sft + n_rl : needed])

        sft_apps = {a for sc in sft_list for a in sc.required_apps}
        rl_apps = {a for sc in rl_list for a in sc.required_apps}
        best = (sft_list, rl_list, val_list)
        if all_apps.issubset(sft_apps) and all_apps.issubset(rl_apps):
            break

    assert best is not None
    sft_sc, rl_sc, val_sc = (
        sorted(group, key=lambda s: s.scenario_id) for group in best
    )

    # Hard disjointness assertion.
    sft_ids = {s.scenario_id for s in sft_sc}
    rl_ids = {s.scenario_id for s in rl_sc}
    val_ids = {s.scenario_id for s in val_sc}
    if (sft_ids & rl_ids) or (sft_ids & val_ids) or (rl_ids & val_ids):
        raise RuntimeError("Scenario overlap detected across splits")

    return {
        "seed": seed,
        "splits": {
            "sft": [tid for s in sft_sc for tid in s.task_ids],
            "rl_unseen": [tid for s in rl_sc for tid in s.task_ids],
            "val": [tid for s in val_sc for tid in s.task_ids],
        },
        "scenarios": {
            "sft": [s.scenario_id for s in sft_sc],
            "rl_unseen": [s.scenario_id for s in rl_sc],
            "val": [s.scenario_id for s in val_sc],
        },
        "summary": {
            "sft": _summarize_scenarios(sft_sc),
            "rl_unseen": _summarize_scenarios(rl_sc),
            "val": _summarize_scenarios(val_sc),
        },
    }


def filter_trajectories_by_task_ids(
    input_paths: Sequence[str | Path],
    allowed_task_ids: Sequence[str],
    output_path: str | Path,
) -> dict[str, int]:
    """Merge raw teacher JSONLs and export only trajectories belonging to allowed_task_ids."""
    allowed = set(allowed_task_ids)
    kept: dict[str, TrajectoryRecord] = {}
    total_read = 0
    for path in input_paths:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Teacher JSONL not found: {p}")
        for row in read_jsonl(p):
            total_read += 1
            rec = TrajectoryRecord.model_validate(row)
            if rec.task_id in allowed and rec.error is None:
                kept[rec.trajectory_id] = rec
    write_jsonl(output_path, kept.values())
    return {
        "total_read": total_read,
        "exported_trajectories": len(kept),
        "unique_tasks_covered": len({r.task_id for r in kept.values()}),
        "allowed_tasks": len(allowed),
    }


def mine_hard_sft_tasks(
    rollout_results: Sequence[Mapping[str, Any]],
    *,
    max_pass_rate: float = 0.5,
    min_pass_rate: float = 0.0,
) -> dict[str, Any]:
    """Select SFT tasks whose multi-rollout pass rate falls in [min_pass_rate, max_pass_rate]."""
    if not (0.0 <= min_pass_rate <= max_pass_rate <= 1.0):
        raise ValueError("Pass rate bounds must satisfy 0 <= min <= max <= 1")
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rollout_results:
        task_id = str(row["task_id"])
        tgc = float(row.get("tgc", 0.0))
        grouped[task_id].append(1.0 if tgc >= 1.0 else 0.0)

    per_task: list[dict[str, Any]] = []
    for task_id, scores in sorted(grouped.items()):
        n = len(scores)
        successes = int(sum(scores))
        rate = successes / n if n else 0.0
        selected = min_pass_rate <= rate <= max_pass_rate
        per_task.append(
            {
                "task_id": task_id,
                "num_rollouts": n,
                "successes": successes,
                "pass_rate": round(rate, 4),
                "selected_for_rl": selected,
            }
        )

    # Sort hardest tasks first (lowest pass rate, then task_id).
    selected_rows = sorted(
        (r for r in per_task if r["selected_for_rl"]),
        key=lambda r: (r["pass_rate"], r["task_id"]),
    )
    return {
        "max_pass_rate": max_pass_rate,
        "min_pass_rate": min_pass_rate,
        "num_evaluated_tasks": len(per_task),
        "num_selected_hard_tasks": len(selected_rows),
        "selected_task_ids": [r["task_id"] for r in selected_rows],
        "per_task": per_task,
    }


def filter_rl_tasks_by_probe(
    rollout_results: Sequence[Mapping[str, Any]],
    *,
    drop_pass_rate_at_or_above: float = 1.0,
    min_pass_rate: float = 0.0,
    exclude_task_ids: Sequence[str] = (),
    keep_saturated_fraction: float = 0.0,
    keep_saturated_with_overflow: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Filter RL candidate tasks from k-rollout probe results.

    By default drops saturated tasks with 100% pass rate (pass_rate >= 1.0)
    while retaining mixed-variance (0 < pass_rate < 1.0) and zero-pass
    (pass_rate == 0.0) tasks. Optionally retains a scenario-spread fraction of
    saturated easy tasks (``keep_saturated_fraction``) as anti-forgetting
    anchors and/or retains saturated tasks that still suffer observation
    overflow (``keep_saturated_with_overflow``) so overflow penalties can clean
    up their trajectories.
    """
    if not (0.0 <= min_pass_rate <= drop_pass_rate_at_or_above <= 1.0):
        raise ValueError(
            "Pass rate bounds must satisfy 0 <= min_pass_rate <= drop_pass_rate_at_or_above <= 1"
        )
    if not (0.0 <= keep_saturated_fraction <= 1.0):
        raise ValueError("keep_saturated_fraction must lie in [0.0, 1.0]")
    excluded = {str(tid).strip() for tid in exclude_task_ids if str(tid).strip()}
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rollout_results:
        grouped[str(row["task_id"])].append(row)

    per_task: list[dict[str, Any]] = []
    for task_id, rows in sorted(grouped.items()):
        n = len(rows)
        successes = sum(1 for r in rows if float(r.get("tgc", 0.0)) >= 1.0)
        rate = successes / n if n else 0.0
        avg_turns = sum(float(r.get("num_turns", 0)) for r in rows) / n if n else 0.0
        completed_rate = (
            sum(1 for r in rows if bool(r.get("completed", False))) / n if n else 0.0
        )
        leakage_rate = (
            sum(1 for r in rows if bool(r.get("summary_tag_leaked", False))) / n
            if n
            else 0.0
        )
        overflow_rate = (
            sum(1 for r in rows if int(r.get("observation_truncated_turns", 0)) > 0) / n
            if n
            else 0.0
        )
        if task_id in excluded:
            bucket = "excluded"
            selected = False
        elif rate >= drop_pass_rate_at_or_above:
            if keep_saturated_with_overflow and overflow_rate > 0.0:
                bucket = "saturated_overflow"
                selected = True
            else:
                bucket = "saturated"
                selected = False
        elif rate < min_pass_rate:
            bucket = "below_min"
            selected = False
        elif rate == 0.0:
            bucket = "zero_pass"
            selected = True
        else:
            bucket = "mixed_variance"
            selected = True

        per_task.append(
            {
                "task_id": task_id,
                "num_rollouts": n,
                "successes": successes,
                "pass_rate": round(rate, 4),
                "avg_num_turns": round(avg_turns, 2),
                "completed_rate": round(completed_rate, 4),
                "summary_leakage_rate": round(leakage_rate, 4),
                "overflow_rate": round(overflow_rate, 4),
                "bucket": bucket,
                "selected_for_rl": selected,
            }
        )

    if keep_saturated_fraction > 0.0:
        saturated_rows = [r for r in per_task if r["bucket"] == "saturated"]
        if saturated_rows:
            import math
            import random

            target_anchors = max(1, math.ceil(len(saturated_rows) * keep_saturated_fraction))
            rng = random.Random(seed)
            by_scen: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in saturated_rows:
                scen = row["task_id"].rsplit("_", 1)[0]
                by_scen[scen].append(row)
            scen_keys = sorted(by_scen)
            rng.shuffle(scen_keys)
            chosen: list[dict[str, Any]] = []
            while len(chosen) < target_anchors:
                progressed = False
                for sk in scen_keys:
                    if by_scen[sk] and len(chosen) < target_anchors:
                        chosen.append(by_scen[sk].pop(0))
                        progressed = True
                if not progressed:
                    break
            for row in chosen:
                row["bucket"] = "saturated_anchor"
                row["selected_for_rl"] = True

    selected_rows = sorted(
        (r for r in per_task if r["selected_for_rl"]),
        key=lambda r: (r["pass_rate"], r["task_id"]),
    )
    return {
        "drop_pass_rate_at_or_above": drop_pass_rate_at_or_above,
        "min_pass_rate": min_pass_rate,
        "keep_saturated_fraction": keep_saturated_fraction,
        "keep_saturated_with_overflow": keep_saturated_with_overflow,
        "num_evaluated_tasks": len(per_task),
        "num_selected_tasks": len(selected_rows),
        "num_mixed_variance_tasks": sum(
            1 for r in per_task if r["bucket"] == "mixed_variance"
        ),
        "num_zero_pass_tasks": sum(1 for r in per_task if r["bucket"] == "zero_pass"),
        "num_saturated_overflow_kept": sum(
            1 for r in per_task if r["bucket"] == "saturated_overflow"
        ),
        "num_saturated_anchor_kept": sum(
            1 for r in per_task if r["bucket"] == "saturated_anchor"
        ),
        "num_dropped_saturated": sum(1 for r in per_task if r["bucket"] == "saturated"),
        "num_dropped_below_min": sum(1 for r in per_task if r["bucket"] == "below_min"),
        "num_dropped_excluded": sum(1 for r in per_task if r["bucket"] == "excluded"),
        "selected_task_ids": [r["task_id"] for r in selected_rows],
        "dropped_saturated_task_ids": [
            r["task_id"] for r in per_task if r["bucket"] == "saturated"
        ],
        "per_task": per_task,
    }


def combine_rl_task_ids(
    rl_unseen_task_ids: Sequence[str],
    mined_hard_sft_task_ids: Sequence[str],
) -> list[str]:
    """Deduplicate and merge unseen RL tasks with mined hard SFT tasks."""
    return list(dict.fromkeys([*rl_unseen_task_ids, *mined_hard_sft_task_ids]))

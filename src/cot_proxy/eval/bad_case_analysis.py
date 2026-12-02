"""Root-cause bucketing and closed-loop reporting for AppWorld rollout traces."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def classify_bad_case(record: Mapping[str, Any]) -> list[str]:
    """Return ordered, actionable failure tags for one failed rollout record."""
    if float(record.get("tgc", 0.0)) >= 1.0:
        return []
    tags: list[str] = []
    if record.get("error"):
        tags.append("runtime_error")
    if int(record.get("unclosed_think_turns", 0)) > 0:
        tags.append("format_unclosed_think")
    if int(record.get("format_error_turns", 0)) > 0:
        tags.append("format_no_python_block")
    if bool(record.get("summary_tag_leaked", False)):
        tags.append("summary_leakage")
    if bool(record.get("hit_context_limit", False)) or (
        record.get("stop_reason") == "context_limit"
    ):
        tags.append("budget_context_limit")
    if bool(record.get("hit_max_turns", False)) or (
        record.get("stop_reason") == "max_turns"
    ):
        tags.append("budget_max_turns")
    if int(record.get("observation_truncated_turns", 0)) > 0:
        tags.append("observation_overflow")
    num_turns = max(1, int(record.get("num_turns", 0)))
    traceback_turns = int(record.get("traceback_turns", 0))
    if traceback_turns >= 2 or (traceback_turns / num_turns) >= 0.3:
        tags.append("execution_traceback")
    completed = bool(record.get("completed", False))
    if not completed and not (
        "budget_context_limit" in tags or "budget_max_turns" in tags
    ):
        tags.append("missing_complete_task")
    if completed:
        tags.append("logic_or_side_effect")
    return tags or ["other_failure"]


def analyze_rollouts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize rollout quality, root-cause buckets, and next-round candidate tasks."""
    total = len(records)
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    tag_counts: Counter[str] = Counter()
    primary_counts: Counter[str] = Counter()
    eval_failure_counts: Counter[str] = Counter()
    failed_records: list[dict[str, Any]] = []
    rft_positive_count = 0

    for record in records:
        task_id = str(record.get("task_id", ""))
        by_task[task_id].append(record)
        tgc = float(record.get("tgc", 0.0))
        if tgc >= 1.0:
            rft_positive_count += 1
            continue
        tags = classify_bad_case(record)
        for tag in tags:
            tag_counts[tag] += 1
        primary_counts[tags[0]] += 1
        for failure in record.get("eval_failures") or ():
            eval_failure_counts[str(failure)] += 1
        failed_records.append(
            {
                "task_id": task_id,
                "rollout_idx": record.get("rollout_idx"),
                "stop_reason": record.get("stop_reason", ""),
                "num_turns": int(record.get("num_turns", 0)),
                "completed": bool(record.get("completed", False)),
                "primary_cause": tags[0],
                "failure_tags": tags,
                "eval_failures": list(record.get("eval_failures") or ()),
            }
        )

    zero_pass_tasks: list[str] = []
    partial_pass_tasks: list[str] = []
    saturated_tasks: list[str] = []
    per_task_summary: list[dict[str, Any]] = []
    for task_id, task_rows in sorted(by_task.items()):
        n = len(task_rows)
        successes = sum(1 for row in task_rows if float(row.get("tgc", 0.0)) >= 1.0)
        rate = successes / n if n else 0.0
        task_causes = Counter(
            classify_bad_case(row)[0]
            for row in task_rows
            if float(row.get("tgc", 0.0)) < 1.0
        )
        if rate == 0.0:
            zero_pass_tasks.append(task_id)
        elif rate >= 1.0:
            saturated_tasks.append(task_id)
        else:
            partial_pass_tasks.append(task_id)
        per_task_summary.append(
            {
                "task_id": task_id,
                "num_rollouts": n,
                "successes": successes,
                "pass_rate": round(rate, 4),
                "top_failure_cause": (
                    task_causes.most_common(1)[0][0] if task_causes else None
                ),
            }
        )

    return {
        "num_rollouts": total,
        "num_tasks": len(by_task),
        "num_passed_rollouts": rft_positive_count,
        "num_failed_rollouts": len(failed_records),
        "rollout_pass_rate": round(rft_positive_count / total, 4) if total else 0.0,
        "num_zero_pass_tasks": len(zero_pass_tasks),
        "num_partial_pass_tasks": len(partial_pass_tasks),
        "num_saturated_tasks": len(saturated_tasks),
        "primary_failure_counts": dict(primary_counts.most_common()),
        "all_failure_tag_counts": dict(tag_counts.most_common()),
        "top_eval_failures": [
            {"failure": msg, "count": cnt}
            for msg, cnt in eval_failure_counts.most_common(15)
        ],
        "zero_pass_task_ids": zero_pass_tasks,
        "partial_pass_task_ids": partial_pass_tasks,
        "saturated_task_ids": saturated_tasks,
        "per_task": per_task_summary,
        "failed_rollouts": failed_records,
    }

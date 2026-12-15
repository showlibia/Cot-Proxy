"""Automated RL trajectory audit, loop detection, checkpoint diff, and triage.

Implements the two-layer audit workflow from "RL Training Notes (1): A Practical
Guide to Reading Trajectories":
  1. Metric monitoring across Length, Reward, Error, and Thinking/Loop pillars.
  2. Priority trajectory triage (errors, abnormally long/loopy runs including
     inefficient passes, and 0->1 / 1->0 cross-checkpoint diffs) plus
     investigation-direction mapping and hypothesis-driven / open-ended agent
     audit prompts.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

_API_CALL_RE = re.compile(r"\bapis\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\s*\(")
_SENTENCE_SPLIT_RE = re.compile(r"(?:\n+|[.!?]+(?=\s|$)|[。！？]+)")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*")


def _is_code_or_api_ngram(ngram: tuple[str, ...]) -> bool:
    """Return True if an n-gram is mostly dotted/snake_case code or API identifiers."""
    return sum(1 for token in ngram if "." in token or "_" in token) >= 2


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return round(float(ordered[idx]), 2)


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def _normalize_code(code: str) -> str:
    lines = [
        re.sub(r"\s+", " ", line.strip())
        for line in code.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return "\n".join(lines)


def _normalize_obs(obs: str) -> str:
    return re.sub(r"\s+", " ", obs.strip())[:300]


def detect_token_loop(turns: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Detect repetitive text/phrase loops inside turn thinking or code blocks."""
    loop_turns: list[int] = []
    evidence: list[str] = []
    for idx, turn in enumerate(turns):
        turn_idx = int(turn.get("turn_idx", idx))
        text = str(turn.get("think") or turn.get("reasoning_summary") or "")
        if not text:
            continue
        # Check repeated normalized sentences/clauses (>= 3 times, >= 25 chars).
        clauses = [
            re.sub(r"\s+", " ", part.strip().lower())
            for part in _SENTENCE_SPLIT_RE.split(text)
        ]
        clause_counts = Counter(c for c in clauses if len(c) >= 25)
        top_clause = clause_counts.most_common(1)
        if top_clause and top_clause[0][1] >= 3:
            loop_turns.append(turn_idx)
            evidence.append(
                f"turn {turn_idx}: repeated clause x{top_clause[0][1]} ({top_clause[0][0][:60]})"
            )
            continue
        # Check repeated 6-word prose n-grams (>= 5 times), ignoring code/API identifier runs.
        words = _WORD_RE.findall(text.lower())
        if len(words) >= 30:
            ngrams = Counter(
                ng
                for i in range(len(words) - 5)
                if not _is_code_or_api_ngram(ng := tuple(words[i : i + 6]))
            )
            top_ng = ngrams.most_common(1)
            if top_ng and top_ng[0][1] >= 5:
                loop_turns.append(turn_idx)
                phrase = " ".join(top_ng[0][0])
                evidence.append(
                    f"turn {turn_idx}: repeated 6-gram x{top_ng[0][1]} ({phrase})"
                )
    return {
        "detected": bool(loop_turns),
        "loop_turns": loop_turns,
        "count": len(loop_turns),
        "evidence": evidence[:5],
    }


def detect_tool_loop(turns: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Detect repeated identical code or stagnant repeated API calls across turns."""
    seen_code: dict[str, list[int]] = defaultdict(list)
    repeated_code_events: list[str] = []
    repeated_api_events: list[str] = []
    api_streak_key: str | None = None
    api_streak_turns: list[int] = []
    api_streak_obs: list[str] = []
    total_api_obs_pairs: Counter[tuple[str, str]] = Counter()

    def _flush_streak() -> None:
        if api_streak_key and len(api_streak_turns) >= 3:
            unique_obs = len(set(api_streak_obs))
            if unique_obs <= max(1, len(api_streak_turns) // 2):
                repeated_api_events.append(
                    f"turns {api_streak_turns[0]}-{api_streak_turns[-1]}: "
                    f"repeated {api_streak_key} x{len(api_streak_turns)} "
                    f"({unique_obs} distinct obs)"
                )

    for idx, turn in enumerate(turns):
        turn_idx = int(turn.get("turn_idx", idx))
        code = str(turn.get("code", "") or "")
        norm_code = _normalize_code(code)
        norm_obs = _normalize_obs(
            str(turn.get("env_output", turn.get("observation")) or "")
        )
        if norm_code:
            if seen_code[norm_code]:
                repeated_code_events.append(
                    f"turn {turn_idx}: identical code repeated from turn {seen_code[norm_code][-1]}"
                )
            seen_code[norm_code].append(turn_idx)

        api_matches = _API_CALL_RE.findall(code)
        api_sig = (
            ",".join(sorted({f"{app}.{fn}" for app, fn in api_matches}))
            if api_matches
            else None
        )
        if api_sig:
            total_api_obs_pairs[(api_sig, norm_obs)] += 1
        if api_sig and api_sig == api_streak_key:
            api_streak_turns.append(turn_idx)
            api_streak_obs.append(norm_obs)
        else:
            _flush_streak()
            api_streak_key = api_sig
            api_streak_turns = [turn_idx] if api_sig else []
            api_streak_obs = [norm_obs] if api_sig else []
    _flush_streak()

    for (sig, _obs), cnt in total_api_obs_pairs.most_common(3):
        if cnt >= 3:
            repeated_api_events.append(f"non-advancing {sig} with identical obs x{cnt}")

    detected = bool(repeated_code_events or repeated_api_events)
    return {
        "detected": detected,
        "repeated_code_count": len(repeated_code_events),
        "repeated_api_events": len(repeated_api_events),
        "evidence": (repeated_code_events + repeated_api_events)[:6],
    }


def get_observation_truncated_turns(record: Mapping[str, Any]) -> int:
    """Resolve observation truncation count across RL rollouts and teacher records."""
    top_level = record.get("observation_truncated_turns")
    if top_level is not None:
        return int(top_level)
    metadata = record.get("metadata")
    if isinstance(metadata, Mapping):
        nested = metadata.get("observation_truncated_turns")
        if nested is not None:
            return int(nested)
    turns = record.get("turns") or ()
    return sum(
        1 for t in turns if isinstance(t, Mapping) and bool(t.get("observation_truncated"))
    )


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
    if get_observation_truncated_turns(record) > 0:
        tags.append("observation_overflow")
    turns = record.get("turns") or ()
    if turns:
        if detect_token_loop(turns)["detected"]:
            tags.append("token_level_loop")
        if detect_tool_loop(turns)["detected"]:
            tags.append("tool_level_loop")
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


def compute_metric_dashboard(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Layer-1 monitoring metrics across Length, Reward, Error, and Thinking/Loops."""
    total = len(records)
    turns_all = [float(r.get("num_turns", 0)) for r in records]
    turns_pass = [
        float(r.get("num_turns", 0)) for r in records if float(r.get("tgc", 0.0)) >= 1.0
    ]
    turns_fail = [
        float(r.get("num_turns", 0)) for r in records if float(r.get("tgc", 0.0)) < 1.0
    ]
    resp_tokens = [float(r.get("total_response_tokens", 0)) for r in records]
    action_tokens = [float(r.get("action_tokens", 0)) for r in records]
    think_tokens = [float(r.get("avg_think_tokens", 0.0)) for r in records]

    p90_turns = _percentile(turns_all, 0.90)
    token_loop_all = token_loop_pass = 0
    tool_loop_all = tool_loop_pass = 0
    inefficient_passes = 0
    think_char_ratios: list[float] = []

    for r in records:
        passed = float(r.get("tgc", 0.0)) >= 1.0
        turns = r.get("turns") or ()
        t_loop = detect_token_loop(turns)["detected"] if turns else False
        u_loop = detect_tool_loop(turns)["detected"] if turns else False
        token_loop_all += int(t_loop)
        tool_loop_all += int(u_loop)
        if passed:
            token_loop_pass += int(t_loop)
            tool_loop_pass += int(u_loop)
            if (
                t_loop
                or u_loop
                or (
                    p90_turns > 0
                    and float(r.get("num_turns", 0)) >= max(20.0, p90_turns)
                )
            ):
                inefficient_passes += 1
        if turns:
            t_chars = sum(len(str(t.get("think", "") or "")) for t in turns)
            c_chars = sum(len(str(t.get("code", "") or "")) for t in turns)
            if t_chars + c_chars > 0:
                think_char_ratios.append(t_chars / (t_chars + c_chars))

    by_task: dict[str, list[float]] = defaultdict(list)
    for r in records:
        by_task[str(r.get("task_id", ""))].append(
            1.0 if float(r.get("tgc", 0.0)) >= 1.0 else 0.0
        )
    multi_rollout_tasks = [scores for scores in by_task.values() if len(scores) >= 2]
    zero_var_groups = sum(1 for scores in multi_rollout_tasks if len(set(scores)) == 1)

    n_pass = len(turns_pass)
    return {
        "length": {
            "turns_mean": _mean(turns_all),
            "turns_p50": _percentile(turns_all, 0.50),
            "turns_p90": p90_turns,
            "turns_max": _percentile(turns_all, 1.0),
            "turns_pass_mean": _mean(turns_pass),
            "turns_fail_mean": _mean(turns_fail),
            "response_tokens_mean": _mean(resp_tokens),
            "response_tokens_p90": _percentile(resp_tokens, 0.90),
            "action_tokens_mean": _mean(action_tokens),
        },
        "reward": {
            "num_rollouts": total,
            "num_tasks": len(by_task),
            "rollout_pass_rate": round(n_pass / total, 4) if total else 0.0,
            "zero_variance_group_rate": (
                round(zero_var_groups / len(multi_rollout_tasks), 4)
                if multi_rollout_tasks
                else None
            ),
            "inefficient_pass_count": inefficient_passes,
            "inefficient_pass_rate_among_passed": (
                round(inefficient_passes / n_pass, 4) if n_pass else 0.0
            ),
        },
        "error": {
            "runtime_error_rate": (
                round(sum(1 for r in records if r.get("error")) / total, 4)
                if total
                else 0.0
            ),
            "context_limit_rate": (
                round(
                    sum(
                        1
                        for r in records
                        if r.get("hit_context_limit")
                        or r.get("stop_reason") == "context_limit"
                    )
                    / total,
                    4,
                )
                if total
                else 0.0
            ),
            "max_turns_rate": (
                round(
                    sum(
                        1
                        for r in records
                        if r.get("hit_max_turns") or r.get("stop_reason") == "max_turns"
                    )
                    / total,
                    4,
                )
                if total
                else 0.0
            ),
            "format_error_rollout_rate": (
                round(
                    sum(1 for r in records if int(r.get("format_error_turns", 0)) > 0)
                    / total,
                    4,
                )
                if total
                else 0.0
            ),
            "observation_overflow_rate": (
                round(
                    sum(1 for r in records if get_observation_truncated_turns(r) > 0)
                    / total,
                    4,
                )
                if total
                else 0.0
            ),
        },
        "thinking_and_loops": {
            "avg_think_tokens_per_block": _mean(think_tokens),
            "avg_think_char_ratio": (
                round(sum(think_char_ratios) / len(think_char_ratios), 4)
                if think_char_ratios
                else None
            ),
            "unclosed_think_rate": (
                round(
                    sum(1 for r in records if int(r.get("unclosed_think_turns", 0)) > 0)
                    / total,
                    4,
                )
                if total
                else 0.0
            ),
            "summary_leakage_rate": (
                round(
                    sum(1 for r in records if bool(r.get("summary_tag_leaked", False)))
                    / total,
                    4,
                )
                if total
                else 0.0
            ),
            "token_loop_rate": round(token_loop_all / total, 4) if total else 0.0,
            "tool_loop_rate": round(tool_loop_all / total, 4) if total else 0.0,
            "tool_loop_among_passed": tool_loop_pass,
            "token_loop_among_passed": token_loop_pass,
        },
    }


def compare_checkpoints(
    baseline_records: Sequence[Mapping[str, Any]],
    current_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare same-task outcomes and efficiency across two checkpoints."""

    def _agg(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[str(r.get("task_id", ""))].append(r)
        out: dict[str, dict[str, Any]] = {}
        for tid, items in grouped.items():
            n = len(items)
            rate = sum(1 for x in items if float(x.get("tgc", 0.0)) >= 1.0) / n
            avg_turns = sum(float(x.get("num_turns", 0)) for x in items) / n
            avg_tokens = (
                sum(float(x.get("total_response_tokens", 0)) for x in items) / n
            )
            out[tid] = {
                "pass_rate": round(rate, 4),
                "avg_turns": round(avg_turns, 2),
                "avg_tokens": round(avg_tokens, 1),
                "num_rollouts": n,
            }
        return out

    base_map = _agg(baseline_records)
    curr_map = _agg(current_records)
    shared = sorted(set(base_map) & set(curr_map))

    improved_0_to_1: list[dict[str, Any]] = []
    regressed_1_to_0: list[dict[str, Any]] = []
    still_passing_bloated: list[dict[str, Any]] = []
    improved_rate: list[dict[str, Any]] = []
    regressed_rate: list[dict[str, Any]] = []

    for tid in shared:
        b, c = base_map[tid], curr_map[tid]
        entry = {
            "task_id": tid,
            "baseline_pass_rate": b["pass_rate"],
            "current_pass_rate": c["pass_rate"],
            "delta_pass_rate": round(c["pass_rate"] - b["pass_rate"], 4),
            "baseline_avg_turns": b["avg_turns"],
            "current_avg_turns": c["avg_turns"],
            "delta_turns": round(c["avg_turns"] - b["avg_turns"], 2),
        }
        if b["pass_rate"] == 0.0 and c["pass_rate"] > 0.0:
            improved_0_to_1.append(entry)
        elif b["pass_rate"] > 0.0 and c["pass_rate"] == 0.0:
            regressed_1_to_0.append(entry)
        elif c["pass_rate"] > b["pass_rate"]:
            improved_rate.append(entry)
        elif c["pass_rate"] < b["pass_rate"]:
            regressed_rate.append(entry)

        if (
            b["pass_rate"] > 0.0
            and c["pass_rate"] >= b["pass_rate"]
            and b["avg_turns"] > 0
            and c["avg_turns"] >= max(b["avg_turns"] * 1.5, b["avg_turns"] + 4)
        ):
            still_passing_bloated.append(entry)

    base_dash = compute_metric_dashboard(baseline_records)
    curr_dash = compute_metric_dashboard(current_records)
    return {
        "num_shared_tasks": len(shared),
        "metric_deltas": {
            "pass_rate_delta": round(
                curr_dash["reward"]["rollout_pass_rate"]
                - base_dash["reward"]["rollout_pass_rate"],
                4,
            ),
            "turns_mean_delta": round(
                curr_dash["length"]["turns_mean"] - base_dash["length"]["turns_mean"],
                2,
            ),
            "tool_loop_rate_delta": round(
                curr_dash["thinking_and_loops"]["tool_loop_rate"]
                - base_dash["thinking_and_loops"]["tool_loop_rate"],
                4,
            ),
            "token_loop_rate_delta": round(
                curr_dash["thinking_and_loops"]["token_loop_rate"]
                - base_dash["thinking_and_loops"]["token_loop_rate"],
                4,
            ),
        },
        "improved_0_to_1": sorted(
            improved_0_to_1, key=lambda x: (-x["current_pass_rate"], x["task_id"])
        ),
        "regressed_1_to_0": sorted(
            regressed_1_to_0, key=lambda x: (-x["baseline_pass_rate"], x["task_id"])
        ),
        "improved_partial": sorted(
            improved_rate, key=lambda x: (-x["delta_pass_rate"], x["task_id"])
        ),
        "regressed_partial": sorted(
            regressed_rate, key=lambda x: (x["delta_pass_rate"], x["task_id"])
        ),
        "still_passing_bloated": sorted(
            still_passing_bloated, key=lambda x: (-x["delta_turns"], x["task_id"])
        ),
    }


def _compact_timeline(record: Mapping[str, Any], max_turns: int = 10) -> list[str]:
    turns = record.get("turns") or ()
    lines: list[str] = []
    for turn in list(turns)[:max_turns]:
        idx = turn.get("turn_idx", "?")
        code = re.sub(r"\s+", " ", str(turn.get("code", "") or "").strip())[:90]
        flags = []
        if turn.get("had_traceback"):
            flags.append("TRACEBACK")
        if turn.get("observation_truncated"):
            flags.append("OBS_CLIP")
        if turn.get("unclosed_think"):
            flags.append("UNCLOSED_THINK")
        if turn.get("format_error"):
            flags.append("FMT_ERR")
        flag_str = f" [{','.join(flags)}]" if flags else ""
        lines.append(f"t{idx}: `{code or '<no code>'}`{flag_str}")
    if len(turns) > max_turns:
        lines.append(f"... ({len(turns) - max_turns} more turns omitted)")
    return lines


def select_audit_triage(
    records: Sequence[Mapping[str, Any]],
    *,
    comparison: Mapping[str, Any] | None = None,
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Select high-value trajectories for manual or agent-assisted reading."""
    error_items: list[tuple[int, dict[str, Any]]] = []
    long_or_loopy_failed: list[tuple[float, dict[str, Any]]] = []
    inefficient_passed: list[tuple[float, dict[str, Any]]] = []

    def _summarize(r: Mapping[str, Any], index: int, reason: str) -> dict[str, Any]:
        turns = r.get("turns") or ()
        t_loop = (
            detect_token_loop(turns) if turns else {"detected": False, "evidence": []}
        )
        u_loop = (
            detect_tool_loop(turns) if turns else {"detected": False, "evidence": []}
        )
        return {
            "task_id": str(r.get("task_id", "")),
            "rollout_idx": r.get("rollout_idx"),
            "tgc": float(r.get("tgc", 0.0)),
            "num_turns": int(r.get("num_turns", 0)),
            "total_response_tokens": int(r.get("total_response_tokens", 0)),
            "stop_reason": str(r.get("stop_reason", "")),
            "reason": reason,
            "record_index": index,
            "failure_tags": classify_bad_case(r),
            "loop_evidence": (t_loop["evidence"] + u_loop["evidence"])[:4],
            "eval_failures": list(r.get("eval_failures") or ())[:5],
            "timeline_preview": _compact_timeline(r),
        }

    for index, r in enumerate(records):
        passed = float(r.get("tgc", 0.0)) >= 1.0
        turns = r.get("turns") or ()
        t_loop = detect_token_loop(turns)["detected"] if turns else False
        u_loop = detect_tool_loop(turns)["detected"] if turns else False
        num_turns = int(r.get("num_turns", 0))
        if not passed and (
            r.get("error")
            or r.get("hit_context_limit")
            or r.get("hit_max_turns")
            or int(r.get("unclosed_think_turns", 0)) > 0
        ):
            severity = 3 if r.get("error") else 2 if r.get("hit_context_limit") else 1
            error_items.append(
                (severity, _summarize(r, index, "error_or_budget_exhausted"))
            )
        if not passed and (t_loop or u_loop or num_turns >= 20):
            score = num_turns + (20 if u_loop else 0) + (20 if t_loop else 0)
            long_or_loopy_failed.append(
                (score, _summarize(r, index, "long_or_loopy_failure"))
            )
        if passed and (t_loop or u_loop or num_turns >= 20):
            score = num_turns + (20 if u_loop else 0) + (20 if t_loop else 0)
            inefficient_passed.append((score, _summarize(r, index, "inefficient_pass")))

    triage: dict[str, list[dict[str, Any]]] = {
        "priority_errors": [
            item
            for _, item in sorted(
                error_items,
                key=lambda x: (-x[0], -x[1]["num_turns"], x[1]["task_id"]),
            )[:top_k]
        ],
        "priority_long_or_loopy_failures": [
            item
            for _, item in sorted(
                long_or_loopy_failed, key=lambda x: (-x[0], x[1]["task_id"])
            )[:top_k]
        ],
        "priority_inefficient_passes": [
            item
            for _, item in sorted(
                inefficient_passed, key=lambda x: (-x[0], x[1]["task_id"])
            )[:top_k]
        ],
    }
    if comparison:
        triage["checkpoint_0_to_1_gains"] = list(comparison["improved_0_to_1"])[:top_k]
        triage["checkpoint_1_to_0_regressions"] = list(comparison["regressed_1_to_0"])[
            :top_k
        ]
        triage["checkpoint_bloated_passes"] = list(comparison["still_passing_bloated"])[
            :top_k
        ]
    return triage


def infer_attribution_directions(
    dashboard: Mapping[str, Any],
    analysis: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Map observed metric/failure signals to candidate investigation directions (§6.1)."""
    directions: list[dict[str, str]] = []
    err = dashboard["error"]
    tl = dashboard["thinking_and_loops"]
    rew = dashboard["reward"]
    tags = analysis.get("all_failure_tag_counts", {})

    if err["runtime_error_rate"] >= 0.05:
        directions.append(
            {
                "area": "Infra",
                "signal": f"runtime_error_rate={err['runtime_error_rate']:.1%}",
                "check": "Check vLLM concurrency / KV cache / AppWorld port pool health and timeouts.",
            }
        )
    if err["context_limit_rate"] >= 0.1 or err["observation_overflow_rate"] >= 0.15:
        directions.append(
            {
                "area": "Data / Prompt / Budget",
                "signal": (
                    f"context_limit_rate={err['context_limit_rate']:.1%}, "
                    f"observation_overflow_rate={err['observation_overflow_rate']:.1%}"
                ),
                "check": "Check verbose print() outputs, 3,000-token observation clipping, and max_total_tokens.",
            }
        )
    if tl["tool_loop_rate"] >= 0.1:
        directions.append(
            {
                "area": "Policy / Prompt / Tool",
                "signal": f"tool_loop_rate={tl['tool_loop_rate']:.1%} (passed_with_loop={tl['tool_loop_among_passed']})",
                "check": "Inspect repeated API/code calls without observation gain; verify if RL is reinforcing redundant exploration.",
            }
        )
    if tl["token_loop_rate"] >= 0.05 or tl["unclosed_think_rate"] >= 0.05:
        directions.append(
            {
                "area": "Training / Decoding",
                "signal": (
                    f"token_loop_rate={tl['token_loop_rate']:.1%}, "
                    f"unclosed_think_rate={tl['unclosed_think_rate']:.1%}"
                ),
                "check": "Check entropy / KL anchor, max_response_tokens_per_turn (4096), and sampling temperature.",
            }
        )
    if tl["summary_leakage_rate"] >= 0.02:
        directions.append(
            {
                "area": "Stage 1 SFT / Replay",
                "signal": f"summary_leakage_rate={tl['summary_leakage_rate']:.1%}",
                "check": "Verify OOD replay ratio, Stage 1 LR/epochs, and enable_thinking=True prefill.",
            }
        )
    if (
        rew["zero_variance_group_rate"] is not None
        and rew["zero_variance_group_rate"] >= 0.5
    ):
        directions.append(
            {
                "area": "Data / RL Signal Coverage",
                "signal": f"zero_variance_group_rate={rew['zero_variance_group_rate']:.1%}",
                "check": "Drop 100%-solved tasks before RL and keep n=32 with filter_groups_all_same=true.",
            }
        )
    if tags.get("logic_or_side_effect", 0) > 0:
        directions.append(
            {
                "area": "Training / Verifier",
                "signal": f"completed_but_failed={tags['logic_or_side_effect']}",
                "check": "Read top eval_failures to distinguish missing boundary conditions (model capability) from unintended side effects.",
            }
        )
    if not directions:
        directions.append(
            {
                "area": "Healthy / Open-Ended Check",
                "signal": "No major threshold alarms triggered",
                "check": "Still sample 3-5 passing and 0->1 trajectories to rule out shortcuts or efficiency drift.",
            }
        )
    return directions


def analyze_rollouts(
    records: Sequence[Mapping[str, Any]],
    *,
    baseline_records: Sequence[Mapping[str, Any]] | None = None,
    triage_top_k: int = 5,
) -> dict[str, Any]:
    """Summarize rollout quality, loop diagnostics, checkpoint diff, and triage queue."""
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

    dashboard = compute_metric_dashboard(records)
    comparison = (
        compare_checkpoints(baseline_records, records)
        if baseline_records is not None
        else None
    )
    triage = select_audit_triage(records, comparison=comparison, top_k=triage_top_k)

    report = {
        "num_rollouts": total,
        "num_tasks": len(by_task),
        "num_passed_rollouts": rft_positive_count,
        "num_failed_rollouts": len(failed_records),
        "rollout_pass_rate": round(rft_positive_count / total, 4) if total else 0.0,
        "num_zero_pass_tasks": len(zero_pass_tasks),
        "num_partial_pass_tasks": len(partial_pass_tasks),
        "num_saturated_tasks": len(saturated_tasks),
        "metric_dashboard": dashboard,
        "primary_failure_counts": dict(primary_counts.most_common()),
        "all_failure_tag_counts": dict(tag_counts.most_common()),
        "top_eval_failures": [
            {"failure": msg, "count": cnt}
            for msg, cnt in eval_failure_counts.most_common(15)
        ],
        "checkpoint_comparison": comparison,
        "triage": triage,
        "zero_pass_task_ids": zero_pass_tasks,
        "partial_pass_task_ids": partial_pass_tasks,
        "saturated_task_ids": saturated_tasks,
        "per_task": per_task_summary,
        "failed_rollouts": failed_records,
    }
    report["attribution_directions"] = infer_attribution_directions(dashboard, report)
    return report


def render_audit_markdown(
    report: Mapping[str, Any], *, triage_jsonl_path: str | None = None
) -> str:
    """Render a human- and agent-readable Markdown trajectory audit dossier."""
    dash = report["metric_dashboard"]
    length = dash["length"]
    rew = dash["reward"]
    err = dash["error"]
    tl = dash["thinking_and_loops"]
    lines = [
        "# AppWorld RL Trajectory Audit Report",
        "",
        "## 1. Layer-1 Metric Monitoring Dashboard",
        "",
        "| Pillar | Key Metrics |",
        "|---|---|",
        (
            f"| **Reward** | pass_rate={rew['rollout_pass_rate']:.1%} "
            f"({report['num_passed_rollouts']}/{report['num_rollouts']}), "
            f"tasks={rew['num_tasks']} "
            f"(0%={report['num_zero_pass_tasks']}, mixed={report['num_partial_pass_tasks']}, "
            f"100%={report['num_saturated_tasks']}), "
            f"zero_var_groups={rew['zero_variance_group_rate']}, "
            f"inefficient_passes={rew['inefficient_pass_count']} |"
        ),
        (
            f"| **Length** | turns mean={length['turns_mean']} (p50={length['turns_p50']}, "
            f"p90={length['turns_p90']}, max={length['turns_max']}), "
            f"pass_mean={length['turns_pass_mean']}, fail_mean={length['turns_fail_mean']}, "
            f"resp_tokens_p90={length['response_tokens_p90']} |"
        ),
        (
            f"| **Error** | runtime={err['runtime_error_rate']:.1%}, "
            f"context_limit={err['context_limit_rate']:.1%}, "
            f"max_turns={err['max_turns_rate']:.1%}, "
            f"format_err={err['format_error_rollout_rate']:.1%}, "
            f"obs_overflow={err['observation_overflow_rate']:.1%} |"
        ),
        (
            f"| **Thinking & Loops** | avg_think_tokens={tl['avg_think_tokens_per_block']}, "
            f"think_char_ratio={tl['avg_think_char_ratio']}, "
            f"unclosed_think={tl['unclosed_think_rate']:.1%}, "
            f"summary_leakage={tl['summary_leakage_rate']:.1%}, "
            f"token_loop={tl['token_loop_rate']:.1%}, tool_loop={tl['tool_loop_rate']:.1%} |"
        ),
        "",
        "## 2. Candidate Investigation Directions (Verify Against Evidence)",
        "",
        "| Area | Trigger Signal | What to Verify |",
        "|---|---|---|",
    ]
    for item in report.get("attribution_directions", ()):
        lines.append(f"| **{item['area']}** | `{item['signal']}` | {item['check']} |")

    comp = report.get("checkpoint_comparison")
    if comp:
        deltas = comp["metric_deltas"]
        lines.extend(
            [
                "",
                "## 3. Cross-Checkpoint Comparison",
                "",
                (
                    f"- Shared tasks: **{comp['num_shared_tasks']}** | "
                    f"pass_rate delta: **{deltas['pass_rate_delta']:+.1%}** | "
                    f"turns delta: **{deltas['turns_mean_delta']:+.2f}** | "
                    f"tool_loop delta: **{deltas['tool_loop_rate_delta']:+.1%}** | "
                    f"token_loop delta: **{deltas['token_loop_rate_delta']:+.1%}**"
                ),
                f"- **0 -> 1 gains**: {len(comp['improved_0_to_1'])} tasks",
                f"- **1 -> 0 regressions**: {len(comp['regressed_1_to_0'])} tasks",
                f"- **Still-passing but bloated (>=1.5x turns)**: {len(comp['still_passing_bloated'])} tasks",
            ]
        )

    lines.extend(["", "## 4. Priority Trajectories to Inspect", ""])
    triage = report.get("triage", {})
    for bucket, items in triage.items():
        lines.append(f"### `{bucket}` ({len(items)})")
        if not items:
            lines.append("- None")
            continue
        for item in items:
            if "timeline_preview" in item:
                tags = ", ".join(item["failure_tags"]) or "passed"
                lines.append(
                    f"- `{item['task_id']}` (rollout={item['rollout_idx']}, "
                    f"tgc={item['tgc']}, turns={item['num_turns']}, "
                    f"stop={item['stop_reason']}, tags=[{tags}])"
                )
                if item["loop_evidence"]:
                    lines.append(
                        f"  - Loop evidence: {'; '.join(item['loop_evidence'])}"
                    )
                if item["eval_failures"]:
                    lines.append(
                        f"  - Eval failures: {'; '.join(item['eval_failures'])}"
                    )
                if item["timeline_preview"]:
                    lines.append(
                        f"  - Timeline: {' -> '.join(item['timeline_preview'][:6])}"
                    )
            else:
                lines.append(
                    f"- `{item['task_id']}`: pass_rate {item['baseline_pass_rate']} -> "
                    f"{item['current_pass_rate']} (turns {item['baseline_avg_turns']} -> "
                    f"{item['current_avg_turns']})"
                )

    triage_ref = triage_jsonl_path or "<path/to/triage_rollouts.jsonl>"
    signals = "; ".join(
        f"{d['area']} ({d['signal']})" for d in report.get("attribution_directions", ())
    )
    lines.extend(
        [
            "",
            "## 5. Agent-Assisted Audit Prompts (Hypothesis-Driven + Open-Ended)",
            "",
            "### Prompt A: Hypothesis-Driven Audit",
            "```text",
            f"Inspect the triaged AppWorld trajectories in `{triage_ref}`.",
            f"Triggered signals: {signals}.",
            "Check each trajectory across 4 phases (API Discovery -> Planning -> Execution -> Verification):",
            "1. Identify repeated API/tool calls with zero new observation gain (tool-level loops) and repetitive reasoning (token-level loops).",
            "2. For completed=True & tgc=0 cases, inspect eval_failures and quote the exact turn where the missing constraint or unintended side effect occurred.",
            "3. For inefficient passing trajectories, identify redundant turns that did not contribute to task completion.",
            "4. Classify each finding as Training / Data-Verifier / Policy-Prompt-Tool / Infra with direct turn-level quotes as evidence.",
            "```",
            "",
            "### Prompt B: Open-Ended Audit (No Prior Hypothesis)",
            "```text",
            f"Read the AppWorld trajectories in `{triage_ref}` without assuming any specific failure mode.",
            "Compare passing vs failing trajectories (and 0->1 vs 1->0 tasks if present).",
            "Surface any unexpected behavioral patterns, shortcuts, subtle API misunderstandings, or strategy shifts with concrete turn quotes.",
            "```",
            "",
        ]
    )
    return "\n".join(lines)

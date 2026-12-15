"""Export recorded AppWorld runs for Harbor's local folder viewer."""

import hashlib
import json
import os
import re
import shlex
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from cot_proxy import __version__
from cot_proxy.schemas import TrajectoryRecord

from .bad_case_analysis import classify_bad_case, get_observation_truncated_turns


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _component(value: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)[:100].strip(" .") or "_"
    return "_" + name if PureWindowsPath(name).is_reserved() else name


_GENERIC_MODEL_PATH_SEGMENTS = frozenset({"checkpoints", "cot_proxy"})
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_WINDOWS_DRIVE_SEG_RE = re.compile(r"^[A-Za-z]:$")


def _display_model_name(model: str | None) -> str | None:
    if model is None:
        return None
    raw = model.strip()
    if not raw:
        return None
    segments = [p for p in re.split(r"[\\/]+", raw) if p and p != "."]
    is_path = (
        raw.startswith(("/", "\\", "~", "./", "../", ".\\", "..\\"))
        or bool(_WINDOWS_DRIVE_RE.match(raw))
        or len(segments) >= 3
    )
    if not is_path:
        return raw
    path_parts = [
        seg
        for seg in segments
        if seg not in ("~", "..") and not _WINDOWS_DRIVE_SEG_RE.match(seg)
    ]
    if not path_parts:
        return raw
    meaningful = [
        seg for seg in path_parts if seg.lower() not in _GENERIC_MODEL_PATH_SEGMENTS
    ]
    chosen = meaningful[-2:] if meaningful else path_parts[-2:]
    return "/".join(chosen)


def _student_step_message(turn: dict) -> str:
    if turn.get("unclosed_think"):
        think = turn.get("think") or ""
        if "```" in think:
            return (
                "[unclosed_think] Missing </think> before <|im_end|> "
                "(fenced Python block found inside unclosed <think>; not executed)"
            )
        return (
            "[unclosed_think] Missing </think> before <|im_end|> "
            "(no Python action executed)"
        )
    if turn.get("format_error"):
        return "[format_error] No fenced Python action block found; no action executed"
    return ""


def _trajectory(
    row: dict,
    teacher: bool,
    agent: dict,
    trial_id: str,
    *,
    model_path: str | None = None,
) -> dict:
    turns = row.get("turns") or []
    steps: list[dict[str, Any]] = []
    initial = row.get("initial_observation")
    if teacher and turns:
        initial = initial or turns[0].get("observation")
    prompt = "\n\n".join(
        dict.fromkeys(text for text in (row.get("task_instruction"), initial) if text)
    )
    if prompt:
        steps.append({"step_id": 1, "source": "user", "message": prompt})

    for turn in turns:
        step_id = len(steps) + 1
        step = {
            "step_id": step_id,
            "source": "agent",
            "message": (
                turn.get("raw_response", "") if teacher else _student_step_message(turn)
            ),
            "reasoning_content": turn.get("reasoning_summary" if teacher else "think"),
            "extra": {
                k: turn[k]
                for k in (
                    "turn_idx",
                    "had_traceback",
                    "observation_truncated",
                    "unclosed_think",
                    "format_error",
                    "summary_missing",
                    "done",
                )
                if k in turn
            },
        }
        output = turn.get("env_output" if teacher else "observation")
        observation = {"content": output}
        if code := turn.get("code"):
            call_id = f"call-{step_id}"
            step["tool_calls"] = [
                {
                    "tool_call_id": call_id,
                    "function_name": "python_exec",
                    "arguments": {"code": code},
                }
            ]
            observation["source_call_id"] = call_id
        if output is not None:
            step["observation"] = {"results": [observation]}
        usage = turn.get("usage") or {}
        metrics = {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "cached_tokens": (usage.get("input_tokens_details") or {}).get(
                "cached_tokens"
            ),
        }
        if recorded := {k: v for k, v in metrics.items() if v is not None}:
            step["metrics"] = recorded
        steps.append(step)

    if not steps:
        steps.append(
            {"step_id": 1, "source": "system", "message": "No turns were recorded."}
        )
    final_metrics = {"total_steps": len(steps)}
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        counts = [
            s.get("metrics", {}).get(key) for s in steps if s["source"] == "agent"
        ]
        if counts and all(v is not None for v in counts):
            final_metrics[f"total_{key}"] = sum(counts)
    if row.get("action_tokens") is not None:
        final_metrics["total_completion_tokens"] = row["action_tokens"]

    extra = {
        k: row[k]
        for k in (
            "task_id",
            "rollout_idx",
            "scenario_id",
            "split",
            "experiment_name",
            "completed",
            "num_turns",
            "action_tokens",
            "total_response_tokens",
            "tgc",
            "sgc",
            "error",
        )
        if k in row
    }
    extra.update(
        failure_tags=classify_bad_case(row),
        eval_failures=row.get("eval_failures") or [],
        stop_reason=row.get("stop_reason"),
        summary_tag_leaked=row.get("summary_tag_leaked"),
        observation_truncated_turns=get_observation_truncated_turns(row),
    )
    if model_path:
        extra["model_path"] = model_path
    return {
        "schema_version": "ATIF-v1.8",
        "session_id": trial_id,
        "trajectory_id": row.get("trajectory_id") or trial_id,
        "agent": {**agent, "version": __version__},
        "steps": steps,
        "final_metrics": final_metrics,
        "extra": extra,
    }


def _write_trial(
    row: dict,
    trial: Path,
    job: Path,
    job_id: str,
    stamp: str,
    model_name: str | None,
) -> tuple[dict, dict]:
    name = trial.name
    task_id = str(row["task_id"])
    trial_id = str(uuid4())
    teacher = "teacher_model" in row or any(
        "env_output" in t for t in row.get("turns") or ()
    )
    role = "cot-proxy-teacher" if teacher else "cot-proxy-student"
    raw_model = (
        row.get("teacher_model")
        if teacher
        else row.get("model_name") or row.get("checkpoint") or model_name
    )
    model = _display_model_name(raw_model)
    raw_model_str = raw_model.strip() if isinstance(raw_model, str) else None
    model_path = raw_model_str if raw_model_str and raw_model_str != model else None
    agent = {"name": role, "model_name": model or None}
    trajectory = _trajectory(row, teacher, agent, trial_id, model_path=model_path)
    _write(trial / "agent/trajectory.json", trajectory)

    # AppWorld traces identify tasks by ID, without a Harbor task package.
    checksum = hashlib.sha256(f"appworld/{task_id}".encode()).hexdigest()
    path = f"appworld/{_component(task_id)}"
    task = {"path": path, "source": "appworld"}
    config = {
        "schema_version": 1,
        "job_id": job_id,
        "task": task,
        "agent": agent,
        "trial_name": name,
        "trials_dir": str(job),
    }
    _write(trial / "config.json", config)
    lock = {
        "schema_version": 2,
        "agent": agent,
        "environment": {},
        "verifier": {},
        "task": {
            **task,
            "name": task_id,
            "type": "local",
            "digest": f"sha256:{checksum}",
        },
    }
    _write(trial / "lock.json", lock)
    tgc = float(row["tgc"])
    rewards = {"reward": tgc, "tgc": tgc}
    if row.get("sgc") is not None:
        rewards["sgc"] = float(row["sgc"])
    usage = {
        context: trajectory["final_metrics"][metric]
        for context, metric in (
            ("n_input_tokens", "total_prompt_tokens"),
            ("n_cache_tokens", "total_cached_tokens"),
            ("n_output_tokens", "total_completion_tokens"),
        )
        if metric in trajectory["final_metrics"]
    }
    extra = trajectory["extra"]
    result = {
        "schema_version": 1,
        "id": trial_id,
        "task_name": task_id,
        "trial_name": name,
        "trial_uri": (job / name).as_uri(),
        "task_id": {"path": path},
        "source": "appworld",
        "task_checksum": checksum,
        "config": config,
        "agent_info": {
            "name": role,
            "version": __version__,
            "model_info": {"name": model} if model else None,
        },
        "agent_result": {**usage, "metadata": extra},
        "verifier_result": {"rewards": rewards},
        "started_at": stamp,
        "finished_at": stamp,
    }
    if error := row.get("error"):
        error_type = "AppWorldRolloutError"
        result["exception_info"] = {
            "exception_type": error_type,
            "exception_message": error,
            "exception_traceback": "",
            "occurred_at": stamp,
        }
    _write(trial / "result.json", result)
    _write(trial / "verifier/reward.json", rewards)
    _write(trial / "verifier/reward-details.json", extra)
    notes = [*extra["failure_tags"], *extra["eval_failures"]]
    if error:
        notes.append(error)
    if notes:
        (trial / "verifier/test-stdout.txt").write_text(
            "\n".join(map(str, notes)) + "\n", encoding="utf-8"
        )

    return result, lock


def export_harbor_job(
    records: Iterable[dict | TrajectoryRecord],
    output_dir: str | Path,
    job_name: str | None = None,
    *,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Publish one new viewer job atomically. Accepts rows yielded by read_jsonl."""
    now = datetime.now(UTC)
    job_id = str(uuid4())
    if job_name is None:
        job_name = f"appworld-{now:%Y%m%d-%H%M%S}-{job_id[:8]}"
    if _component(job_name) != job_name:
        raise ValueError(
            f"Expected a single portable Harbor job name, got {job_name!r}"
        )
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    job = root / job_name
    if job.exists():
        raise FileExistsError(f"Harbor job already exists: {job}")

    stamp = now.isoformat()
    agents, tasks, evals = {}, {}, {}
    locks = []
    token_totals = Counter()
    attempts = Counter()
    names = set()
    passed = errors = 0
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "job"
        for record in records:
            row = (
                record.model_dump() if isinstance(record, TrajectoryRecord) else record
            )
            task_id = str(row["task_id"])
            idx = row.get("rollout_idx")
            if idx is None:
                idx = attempts[task_id]
            base = f"{_component(task_id)}__r{_component(str(idx))}"
            attempts[task_id] += 1
            name = base
            suffix = 1
            while name.casefold() in names:
                suffix += 1
                name = f"{base}__{suffix}"
            names.add(name.casefold())
            result, lock = _write_trial(
                row, stage / name, job, job_id, stamp, model_name
            )
            locks.append(lock)
            agent = result["config"]["agent"]
            role, model = agent["name"], agent["model_name"]
            agents[role, model] = agent
            tasks[task_id] = result["config"]["task"]
            rewards = result["verifier_result"]["rewards"]
            passed += int(rewards["tgc"] >= 1.0)
            key = "__".join(filter(None, (role, model, "appworld")))
            cohort = evals.setdefault(
                key,
                {
                    "n_trials": 0,
                    "n_errors": 0,
                    "reward_stats": {},
                    "exception_stats": {},
                },
            )
            cohort["n_trials"] += 1
            for metric, value in rewards.items():
                cohort["reward_stats"].setdefault(metric, {}).setdefault(
                    value, []
                ).append(name)
            if exception := result.get("exception_info"):
                errors += 1
                cohort["n_errors"] += 1
                cohort["exception_stats"].setdefault(
                    exception["exception_type"], []
                ).append(name)
            for field, value in result["agent_result"].items():
                if field in ("n_input_tokens", "n_cache_tokens", "n_output_tokens"):
                    token_totals[field] += value

        for cohort in evals.values():
            cohort["metrics"] = [
                {
                    metric: sum(v * len(trials) for v, trials in buckets.items())
                    / cohort["n_trials"]
                    for metric, buckets in cohort["reward_stats"].items()
                }
            ]
        _write(
            stage / "config.json",
            {
                "schema_version": 2,
                "job_name": job_name,
                "jobs_dir": str(root),
                "n_concurrent_trials": 1,
                "agents": list(agents.values()),
                "tasks": list(tasks.values()),
            },
        )
        _write(
            stage / "lock.json",
            {
                "schema_version": 3,
                "created_at": stamp,
                "n_concurrent_trials": 1,
                "retry": {},
                "trials": locks,
            },
        )
        _write(
            stage / "result.json",
            {
                "schema_version": 1,
                "id": job_id,
                "started_at": stamp,
                "finished_at": stamp,
                "n_total_trials": len(names),
                "stats": {
                    "n_completed_trials": len(names),
                    "n_errored_trials": errors,
                    "evals": evals,
                    **token_totals,
                },
            },
        )
        stage.rename(job)

    quoted_root = (
        "'" + str(root).replace("'", "''") + "'"
        if os.name == "nt"
        else shlex.quote(str(root))
    )
    return {
        "jobs_root": str(root),
        "job_dir": str(job),
        "job_name": job_name,
        "num_trials": len(names),
        "num_passed": passed,
        "num_failed": len(names) - passed,
        "viewer_command": f"harbor view {quoted_root}",
    }

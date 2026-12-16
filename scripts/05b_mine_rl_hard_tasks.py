"""Probe Stage 1 SFT checkpoint (k=8) on all RL candidate tasks and drop 100%-solved ones.

By default probes all training tasks in ``configs/appworld_project_splits.json``
(``sft,rl_unseen`` = 132 tasks, keeping ``val`` strictly held out) with ``k=8``
rollouts per task using the concurrent multi-port AppWorld sandbox pool
(``APPWORLD_ENV_URLS``), drops tasks with ``pass_rate >= 1.0``, and exports a
Stage 2 RL Parquet ready for ``ALGORITHM=grpo`` (``n=32``, ``filter_groups_all_same=true``).
"""

import argparse
import asyncio
import json
import os
from collections import defaultdict, deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from cot_proxy.data import (
    SimpleWhitespaceTokenizer,
    build_rl_dataset,
    filter_rl_tasks_by_probe,
)
from cot_proxy.env.appworld_env import load_task_ids
from cot_proxy.eval import (
    StickyEndpointPool,
    build_completion_generators,
    should_trust_env,
)
from cot_proxy.rl.appworld_agent_loop import AppWorldAgentLoop, TokenGeneration
from cot_proxy.schemas import write_jsonl


class _MockTokenizer(SimpleWhitespaceTokenizer):
    def decode(self, input_ids: list[int], skip_special_tokens: bool = False) -> str:
        return super().decode(input_ids)

    def apply_chat_template(self, messages, **kwargs):
        return (
            "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            )
            + "<|im_start|>assistant\n<think>\n"
        )


class _CallableServer:
    def __init__(self, generate_fn) -> None:
        self.generate = generate_fn


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def resolve_probe_task_ids(
    *,
    splits_json: Path | None,
    probe_splits: Sequence[str],
    appworld_splits: Sequence[str] = (),
    use_mock: bool = False,
) -> list[str]:
    """Collect deduplicated candidate task IDs while keeping holdout splits untouched."""
    task_ids: list[str] = []
    if appworld_splits:
        for split in appworld_splits:
            task_ids.extend(load_task_ids(split, use_mock=use_mock))
    else:
        if splits_json is None or not splits_json.is_file():
            raise FileNotFoundError(f"Split manifest not found: {splits_json}")
        manifest = json.loads(splits_json.read_text(encoding="utf-8"))
        splits_map = manifest["splits"]
        for split in probe_splits:
            if split not in splits_map:
                raise KeyError(
                    f"Split {split!r} not found in {splits_json} (available: {sorted(splits_map)})"
                )
            task_ids.extend(str(tid) for tid in splits_map[split])
    return list(dict.fromkeys(task_ids))


def _resolve_remote_urls(args: argparse.Namespace) -> list[str]:
    raw_urls = (
        args.remote_env_urls
        or args.remote_env_url
        or os.getenv("APPWORLD_ENV_URLS")
        or os.getenv("APPWORLD_ENV_URL")
    )
    return _parse_csv(raw_urls)


def resolve_base_urls(args: argparse.Namespace) -> list[str]:
    raw_urls = (
        args.base_urls
        or args.base_url
        or os.getenv("VLLM_BASE_URLS")
        or os.getenv("VLLM_BASE_URL")
        or "http://localhost:8000/v1"
    )
    urls = _parse_csv(raw_urls)
    if not urls:
        raise ValueError("At least one vLLM completion base URL must be provided.")
    return urls


async def _run_multi_rollout_probe(
    args: argparse.Namespace, candidate_task_ids: Sequence[str]
) -> list[dict[str, Any]]:
    remote_urls = [] if args.use_mock else _resolve_remote_urls(args)
    default_concurrency = (
        max(1, len(remote_urls)) if remote_urls else (8 if args.use_mock else 1)
    )
    max_concurrency = max(1, args.max_concurrency or default_concurrency)
    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
    }

    async def _run_with_loops(
        loops: Sequence[AppWorldAgentLoop],
        trace_by_key: defaultdict[Any, deque[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        pool = StickyEndpointPool(loops, concurrency=max_concurrency)

        async def _probe_one(task_id: str, rollout_idx: int) -> dict[str, Any]:
            async with pool.acquire() as loop:
                try:
                    output = await loop.run(sampling_params, task_id=task_id)
                    extra = output.extra_fields
                    key = (task_id, output.num_turns, float(output.reward_score or 0.0))
                    bucket = trace_by_key.get(key)
                    trace = bucket.popleft() if bucket else None
                    base = {
                        "task_id": task_id,
                        "rollout_idx": rollout_idx,
                        "scenario_id": extra.get("scenario_id", task_id),
                        "tgc": float(extra.get("tgc", output.reward_score or 0.0)),
                        "sgc": float(extra.get("sgc", output.reward_score or 0.0)),
                        "num_turns": int(extra.get("num_turns", output.num_turns)),
                        "completed": bool(extra.get("completed", False)),
                        "stop_reason": str(extra.get("stop_reason", "")),
                        "truncated": bool(extra.get("truncated", False)),
                        "hit_max_turns": bool(extra.get("hit_max_turns", False)),
                        "hit_context_limit": bool(
                            extra.get("hit_context_limit", False)
                        ),
                        "observation_truncated_turns": int(
                            extra.get("observation_truncated_turns", 0)
                        ),
                        "unclosed_think_turns": int(
                            extra.get("unclosed_think_turns", 0)
                        ),
                        "format_error_turns": int(extra.get("format_error_turns", 0)),
                        "traceback_turns": int(extra.get("traceback_turns", 0)),
                        "summary_tag_leaked": bool(
                            extra.get("summary_tag_leaked", False)
                        ),
                        "avg_think_tokens": float(extra.get("avg_think_tokens", 0.0)),
                        "task_instruction": str(trace.get("task_instruction", ""))
                        if trace
                        else "",
                        "eval_failures": trace.get("eval_failures", [])
                        if trace
                        else [],
                        "turns": trace.get("turns", []) if trace else [],
                        "error": None,
                    }
                    return base
                except Exception as exc:  # noqa: BLE001
                    return {
                        "task_id": task_id,
                        "rollout_idx": rollout_idx,
                        "scenario_id": task_id.rsplit("_", 1)[0],
                        "tgc": 0.0,
                        "sgc": 0.0,
                        "num_turns": 0,
                        "completed": False,
                        "stop_reason": "error",
                        "truncated": False,
                        "hit_max_turns": False,
                        "hit_context_limit": False,
                        "observation_truncated_turns": 0,
                        "unclosed_think_turns": 0,
                        "format_error_turns": 0,
                        "traceback_turns": 0,
                        "summary_tag_leaked": False,
                        "avg_think_tokens": 0.0,
                        "eval_failures": [],
                        "turns": [],
                        "error": f"{type(exc).__name__}: {exc}",
                    }

        jobs = [
            _probe_one(task_id, r_idx)
            for task_id in candidate_task_ids
            for r_idx in range(args.rollouts_per_task)
        ]
        return list(await asyncio.gather(*jobs))

    trace_store: defaultdict[Any, deque[dict[str, Any]]] = defaultdict(deque)

    def _capture_trace(trace: dict[str, Any]) -> None:
        key = (
            str(trace.get("task_id", "")),
            int(trace.get("num_turns", 0)),
            float(trace.get("tgc", 0.0)),
        )
        trace_store[key].append(trace)

    if args.use_mock:
        tokenizer = _MockTokenizer()

        async def mock_gen(**kwargs):
            text = (
                "Mock reasoning.\n</think>\n"
                "```python\napis.supervisor.complete_task()\n```<|im_end|>"
            )
            return TokenGeneration(tokenizer.encode(text))

        loop = AppWorldAgentLoop(
            tokenizer=tokenizer,
            server_manager=_CallableServer(mock_gen),
            max_turns=args.max_turns,
            max_observation_tokens=args.max_observation_tokens,
            experiment_prefix="rl_probe",
            experiment_root=args.output_dir / "sandboxes",
            use_mock=True,
            on_rollout=_capture_trace,
        )
        return await _run_with_loops([loop], trace_store)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    base_urls = resolve_base_urls(args)
    trust_env = should_trust_env(base_urls)
    limits = httpx.Limits(
        max_connections=max(64, max_concurrency * 4),
        max_keepalive_connections=max(32, max_concurrency * 2),
    )
    async with httpx.AsyncClient(
        timeout=300.0, limits=limits, trust_env=trust_env
    ) as client:
        generators = build_completion_generators(
            client,
            tokenizer,
            model=args.model or args.checkpoint,
            base_urls=base_urls,
            api_key=args.api_key
            or os.getenv("VLLM_API_KEY")
            or os.getenv("OPENAI_API_KEY"),
            return_token_ids=args.return_token_ids,
        )
        loops = [
            AppWorldAgentLoop(
                tokenizer=tokenizer,
                server_manager=generator,
                max_turns=args.max_turns,
                max_observation_tokens=args.max_observation_tokens,
                remote_environment_urls=remote_urls or None,
                experiment_prefix="rl_probe",
                experiment_root=args.output_dir / "sandboxes",
                on_rollout=_capture_trace,
            )
            for generator in generators
        ]
        return await _run_with_loops(loops, trace_store)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits-json",
        type=Path,
        default=Path("configs/appworld_project_splits.json"),
        help="Stratified split manifest generated by 02b_make_project_splits.py.",
    )
    parser.add_argument(
        "--probe-splits",
        default="sft,rl_unseen",
        help="Comma-separated split names from --splits-json to probe (default: sft,rl_unseen = all 132 training tasks).",
    )
    parser.add_argument(
        "--appworld-splits",
        default="",
        help="Optional comma-separated official AppWorld splits (e.g. 'train') instead of --splits-json.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--base-urls",
        help="Comma-separated vLLM completion endpoints for multi-GPU sticky-per-rollout probing (or set VLLM_BASE_URLS).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Single vLLM completion endpoint (default: http://localhost:8000/v1).",
    )
    parser.add_argument("--api-key")
    parser.add_argument("--model")
    parser.add_argument(
        "--remote-env-urls",
        help="Comma-separated AppWorld server URLs (falls back to APPWORLD_ENV_URLS / APPWORLD_ENV_URL).",
    )
    parser.add_argument(
        "--remote-env-url",
        help="Single AppWorld server URL (alias for --remote-env-urls).",
    )
    parser.add_argument(
        "--rollouts-per-task",
        type=int,
        default=8,
        help="Number of probe rollouts k per task (default: 8).",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="Max concurrent probe rollouts (default: number of remote sandbox ports, or 1 locally).",
    )
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--max-observation-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--drop-pass-rate-at-or-above",
        type=float,
        default=1.0,
        help="Drop saturated tasks whose probe pass_rate >= this value (default: 1.0 drops 100%%-solved tasks).",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=0.0,
        help="Optional lower pass_rate bound (default: 0.0 keeps 0%% tasks for n=32 RL unlocking).",
    )
    parser.add_argument(
        "--exclude-task-ids",
        default="",
        help="Optional comma-separated task IDs to exclude explicitly.",
    )
    parser.add_argument(
        "--keep-saturated-fraction",
        type=float,
        default=0.0,
        help="Fraction of saturated (100%%-pass) tasks to retain as anti-forgetting anchors (e.g. 0.20).",
    )
    parser.add_argument(
        "--keep-saturated-with-overflow",
        action="store_true",
        help="Retain saturated (100%%-pass) tasks that still exhibit observation overflow so RL overflow penalty can clean them up.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stage2_rl_probe"),
    )
    parser.add_argument(
        "--rl-output-parquet",
        type=Path,
        default=Path("data/rl/appworld_stage2_rl_k8_filtered.parquet"),
    )
    parser.add_argument("--return-token-ids", action="store_true")
    parser.add_argument("--use-mock", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rollouts_per_task < 1:
        parser.error("--rollouts-per-task must be positive.")
    if args.max_concurrency < 0:
        parser.error("--max-concurrency must be nonnegative.")
    load_dotenv()

    probe_splits = _parse_csv(args.probe_splits)
    appworld_splits = _parse_csv(args.appworld_splits)
    candidate_ids = resolve_probe_task_ids(
        splits_json=args.splits_json,
        probe_splits=probe_splits,
        appworld_splits=appworld_splits,
        use_mock=args.use_mock,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rollout_rows = asyncio.run(_run_multi_rollout_probe(args, candidate_ids))
    write_jsonl(args.output_dir / "probe_rollouts.jsonl.gz", rollout_rows)
    bad_cases = [row for row in rollout_rows if float(row.get("tgc", 0.0)) < 1.0]
    write_jsonl(args.output_dir / "bad_cases.jsonl", bad_cases)

    filtered = filter_rl_tasks_by_probe(
        rollout_rows,
        drop_pass_rate_at_or_above=args.drop_pass_rate_at_or_above,
        min_pass_rate=args.min_pass_rate,
        exclude_task_ids=_parse_csv(args.exclude_task_ids),
        keep_saturated_fraction=args.keep_saturated_fraction,
        keep_saturated_with_overflow=args.keep_saturated_with_overflow,
    )
    selected_ids: list[str] = filtered["selected_task_ids"]
    rl_rows = (
        build_rl_dataset(
            selected_ids,
            args.rl_output_parquet,
            split="stage2_rl_filtered",
            use_mock=args.use_mock,
        )
        if selected_ids
        else 0
    )

    report = {
        "checkpoint": args.checkpoint,
        "probe_splits": appworld_splits or probe_splits,
        "rollouts_per_task": args.rollouts_per_task,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "drop_pass_rate_at_or_above": args.drop_pass_rate_at_or_above,
        "min_pass_rate": args.min_pass_rate,
        "num_candidate_tasks": len(candidate_ids),
        "num_selected_tasks": filtered["num_selected_tasks"],
        "num_mixed_variance_tasks": filtered["num_mixed_variance_tasks"],
        "num_zero_pass_tasks": filtered["num_zero_pass_tasks"],
        "num_saturated_overflow_kept": filtered["num_saturated_overflow_kept"],
        "num_saturated_anchor_kept": filtered["num_saturated_anchor_kept"],
        "num_dropped_saturated": filtered["num_dropped_saturated"],
        "num_dropped_below_min": filtered["num_dropped_below_min"],
        "num_dropped_excluded": filtered["num_dropped_excluded"],
        "rl_output_parquet": str(args.rl_output_parquet),
        "rl_parquet_rows": rl_rows,
        "selected_task_ids": selected_ids,
        "dropped_saturated_task_ids": filtered["dropped_saturated_task_ids"],
        "per_task_probe": filtered["per_task"],
    }
    (args.output_dir / "filtered_rl_tasks.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in report.items() if k != "per_task_probe"}, indent=2)
    )


if __name__ == "__main__":
    main()

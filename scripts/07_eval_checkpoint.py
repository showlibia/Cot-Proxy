"""Evaluate a served checkpoint in AppWorld and optionally measure OOD drift."""

import argparse
import asyncio
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from itertools import islice
from pathlib import Path

import httpx
from dotenv import load_dotenv

from cot_proxy.data import SimpleWhitespaceTokenizer
from cot_proxy.eval import (
    build_completion_generators,
    compute_holdout_kl_drift,
    evaluate_appworld,
    export_harbor_job,
    should_trust_env,
)
from cot_proxy.eval.appworld_eval import write_appworld_report
from cot_proxy.eval.single_turn_hooks import (
    SingleTurnConfig,
    build_evalscope_command,
    build_lm_eval_command,
)
from cot_proxy.rl.appworld_agent_loop import TokenGeneration
from cot_proxy.schemas import ReplayRecord, read_jsonl


class MockTokenizer(SimpleWhitespaceTokenizer):
    """Use the CPU formatter tokenizer with the rollout loop's text interface."""

    def apply_chat_template(self, messages, **kwargs):
        return (
            "".join(
                f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
                for message in messages
            )
            + "<|im_start|>assistant\n<think>\n"
        )

    def decode(self, input_ids, *, skip_special_tokens=False):
        return super().decode(input_ids)


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def resolve_remote_urls(args: argparse.Namespace) -> list[str]:
    raw_urls = (
        args.remote_env_urls
        or args.remote_env_url
        or os.getenv("APPWORLD_ENV_URLS")
        or os.getenv("APPWORLD_ENV_URL")
        or ""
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


def resolve_concurrency(
    args: argparse.Namespace, remote_urls: Sequence[str]
) -> int:
    if args.concurrency is not None:
        if args.concurrency < 1:
            raise ValueError("--concurrency must be at least 1.")
        return args.concurrency
    return len(remote_urls) if len(remote_urls) > 1 else 1


async def _evaluate(args):
    task_ids = None
    split_label = args.split
    if args.splits_json:
        manifest = json.loads(args.splits_json.read_text(encoding="utf-8"))
        task_ids = list(manifest["splits"][args.split_key])
        split_label = args.split_key
    remote_urls = [] if args.use_mock else resolve_remote_urls(args)
    concurrency = resolve_concurrency(args, remote_urls)
    options = {
        "checkpoint": args.checkpoint,
        "split": split_label,
        "task_ids": task_ids,
        "limit": args.limit_tasks,
        "experiment_root": args.output_dir / "sandboxes",
        "output_dir": args.output_dir,
        "save_rollouts": not args.no_save_rollouts,
        "concurrency": concurrency,
        "include_fewshot": not args.no_fewshot,
        "prompt_style": args.prompt_style,
        "truncation_feedback": args.truncation_feedback,
    }
    sampling_overrides = {}
    if args.temperature is not None:
        sampling_overrides["temperature"] = args.temperature
    if args.top_p is not None:
        sampling_overrides["top_p"] = args.top_p
    if args.top_k is not None:
        sampling_overrides["top_k"] = args.top_k
    if sampling_overrides:
        options["sampling_params"] = sampling_overrides
    if args.max_turns is not None:
        options["max_turns"] = args.max_turns
    if args.max_response_tokens_per_turn is not None:
        options["max_response_tokens_per_turn"] = args.max_response_tokens_per_turn
    if args.max_total_tokens is not None:
        options["max_total_tokens"] = args.max_total_tokens
    if args.transcript_budget is not None:
        options["transcript_budget"] = (
            None if args.transcript_budget == 0 else args.transcript_budget
        )
    if args.use_mock:
        tokenizer = MockTokenizer()

        async def generate(**kwargs):
            continuation = (
                "The mock task can be completed now.\n</think>\n"
                "```python\napis.supervisor.complete_task()\n```<|im_end|>"
            )
            return TokenGeneration(tokenizer.encode(continuation))

        return await evaluate_appworld(tokenizer, generate, use_mock=True, **options)

    from transformers import AutoTokenizer

    if remote_urls:
        options["remote_environment_urls"] = remote_urls

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    base_urls = resolve_base_urls(args)
    trust_env = should_trust_env(base_urls)
    limits = httpx.Limits(
        max_connections=max(64, concurrency * 4),
        max_keepalive_connections=max(32, concurrency * 2),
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
        return await evaluate_appworld(tokenizer, generators=generators, **options)


def _holdout_drift(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    records = [
        ReplayRecord.model_validate(row)
        for row in islice(read_jsonl(args.holdout_replay_jsonl), 100)
    ]
    if not records:
        raise ValueError("The holdout replay JSONL has no records.")
    use_cuda = torch.cuda.is_available()
    dtype = torch.float32
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    load_options = {"torch_dtype": dtype}
    if use_cuda:
        load_options["device_map"] = "auto"

    tokenizer = AutoTokenizer.from_pretrained(args.init_model)
    initial = AutoModelForCausalLM.from_pretrained(args.init_model, **load_options)
    tuned = (
        initial
        if args.checkpoint == args.init_model
        else AutoModelForCausalLM.from_pretrained(args.checkpoint, **load_options)
    )
    drift = compute_holdout_kl_drift(
        initial, tuned, tokenizer, records, chunk_size=args.kl_chunk_size
    )
    return drift, len(records)


def _single_turn_commands(args):
    api_base = None
    explicit_urls = _parse_csv(args.base_urls) or _parse_csv(args.base_url)
    if explicit_urls:
        api_base = (
            explicit_urls[0]
            .rstrip("/")
            .removesuffix("/completions")
            .removesuffix("/chat")
        )
        if not api_base.endswith("/v1"):
            api_base += "/v1"
    config = SingleTurnConfig(
        model=(args.model or args.checkpoint) if api_base else args.checkpoint,
        output_path=args.output_dir / "evalscope",
        api_url=f"{api_base}/chat/completions" if api_base else None,
    )
    return {
        "evalscope": build_evalscope_command(config),
        "lm_eval": build_lm_eval_command(
            replace(config, output_path=args.output_dir / "lm_eval", api_url=api_base)
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Hugging Face model ID or checkpoint directory used to load the tokenizer.",
    )
    parser.add_argument("--split", default="test_normal")
    parser.add_argument(
        "--splits-json",
        type=Path,
        help="Optional split manifest (e.g. configs/appworld_project_splits.json) to evaluate a custom task list.",
    )
    parser.add_argument(
        "--split-key",
        default="val",
        help="Key under splits in --splits-json (default: val).",
    )
    parser.add_argument(
        "--remote-env-urls",
        help="Optional comma-separated AppWorld server URLs (or set APPWORLD_ENV_URLS).",
    )
    parser.add_argument(
        "--remote-env-url",
        help="Optional `appworld serve environment` HTTP URL (or set APPWORLD_ENV_URL).",
    )
    rollout_options = parser.add_mutually_exclusive_group()
    rollout_options.add_argument(
        "--export-harbor-dir",
        type=Path,
        help="Export saved rollouts into this Harbor jobs root.",
    )
    rollout_options.add_argument(
        "--no-save-rollouts",
        action="store_true",
        help="Disable writing rollouts.jsonl.gz and bad_cases.jsonl under --output-dir.",
    )
    parser.add_argument(
        "--base-urls",
        help="Comma-separated vLLM completion endpoints for multi-GPU sticky-per-trajectory eval (or set VLLM_BASE_URLS).",
    )
    parser.add_argument(
        "--base-url",
        help="Single vLLM completion endpoint (default: http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Max concurrent evaluation rollouts (default: number of remote sandbox URLs if >1, else 1).",
    )
    parser.add_argument("--api-key", help="Defaults to VLLM_API_KEY or OPENAI_API_KEY.")
    parser.add_argument(
        "--model", help="Served model name if it differs from --checkpoint."
    )
    parser.add_argument("--limit-tasks", type=int)
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature override (default: 0.6).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Sampling top_p override (default: 0.95).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Sampling top_k override (default: 20).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Maximum agent turns per task (default: 50).",
    )
    parser.add_argument(
        "--max-response-tokens-per-turn",
        type=int,
        default=None,
        help="Per-turn generation token cap (default: 8192).",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Maximum model context tokens (default: 65536).",
    )
    parser.add_argument(
        "--transcript-budget",
        type=int,
        default=None,
        help="Table 9 transcript token budget (default: 40960; pass 0 to disable).",
    )
    parser.add_argument(
        "--no-fewshot",
        action="store_true",
        help="Disable the LOOP 1-shot demonstration and use the minimal 0-shot prompt.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=("default", "overflow_guard"),
        default="default",
        help="LOOP prompt variant (default: verbatim LOOP 1-shot; overflow_guard adds concise 3k-token output rules).",
    )
    parser.add_argument(
        "--truncation-feedback",
        choices=("default", "actionable"),
        default="default",
        help="Observation truncation marker style (default or actionable recovery guidance).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/appworld/eval")
    )
    parser.add_argument(
        "--return-token-ids",
        action="store_true",
        help="Require exact continuation token IDs from vLLM.",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Run mock AppWorld with an offline generator. Explicit KL options still load HF models.",
    )
    parser.add_argument("--init-model", help="Initial HF checkpoint for OOD KL drift.")
    parser.add_argument(
        "--holdout-replay-jsonl",
        type=Path,
        help="Measure KL over up to 100 held-out replay records.",
    )
    parser.add_argument("--kl-chunk-size", type=int, default=512)
    parser.add_argument(
        "--emit-single-turn-cmds",
        action="store_true",
        help="Write and print EvalScope and lm-eval command argument lists.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be at least 1.")
    if args.max_turns is not None and args.max_turns < 1:
        parser.error("--max-turns must be positive.")
    if (
        args.max_response_tokens_per_turn is not None
        and args.max_response_tokens_per_turn < 1
    ):
        parser.error("--max-response-tokens-per-turn must be positive.")
    if args.max_total_tokens is not None and args.max_total_tokens < 1:
        parser.error("--max-total-tokens must be positive.")
    if args.transcript_budget is not None and args.transcript_budget < 0:
        parser.error("--transcript-budget must be nonnegative.")
    if bool(args.init_model) != bool(args.holdout_replay_jsonl):
        parser.error(
            "--init-model and --holdout-replay-jsonl must be supplied together."
        )
    if args.kl_chunk_size < 1:
        parser.error("--kl-chunk-size must be positive.")
    load_dotenv()

    summary = asyncio.run(_evaluate(args))
    write_appworld_report(summary, args.output_dir)
    if args.init_model:
        drift, count = _holdout_drift(args)
        summary.ood_kl_drift_nats_x1e3 = drift
        summary.metadata["ood_kl_num_samples"] = count
        write_appworld_report(summary, args.output_dir)
    result = summary.model_dump(mode="json", exclude={"per_task"})
    if args.export_harbor_dir:
        job = export_harbor_job(
            read_jsonl(args.output_dir / "rollouts.jsonl.gz"),
            args.export_harbor_dir,
            model_name=args.checkpoint,
        )
        result.update(
            harbor_job_dir=job["job_dir"], harbor_view_command=job["viewer_command"]
        )
    if args.emit_single_turn_cmds:
        commands = _single_turn_commands(args)
        (args.output_dir / "single_turn_commands.json").write_text(
            json.dumps(commands, indent=2) + "\n", encoding="utf-8"
        )
        result["single_turn_commands"] = commands
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

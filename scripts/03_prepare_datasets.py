"""Format Stage 1 records, audit supervision, and write the Stage 2 task dataset."""

import argparse
import inspect
import json
import logging
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from cot_proxy.data import (
    SimpleWhitespaceTokenizer,
    audit_formatted_samples,
    build_rl_dataset,
    format_replay_sample,
    format_trajectory,
)
from cot_proxy.data.formatting import (
    EMPTY_THINK_PREFILL,
    _is_appworld_record,
    _is_loop_initial_messages,
)
from cot_proxy.env import appworld_env as _appworld_env_module
from cot_proxy.env.appworld_env import load_task_ids
from cot_proxy.env.prompts import build_initial_messages
from cot_proxy.schemas import (
    ReplayRecord,
    TrajectoryRecord,
    load_yaml_config,
    read_jsonl,
    write_jsonl,
)

_MODES = ("cot_proxy", "action_only", "summary_as_cot")


def _resolve_teacher_initial_messages(
    record: TrajectoryRecord,
    *,
    use_loop_prompt: bool,
    use_mock_env: bool,
) -> list[dict[str, str]] | None:
    if not use_loop_prompt:
        return None
    meta_msgs = record.metadata.get("initial_messages") or []
    if _is_loop_initial_messages(meta_msgs):
        return None
    if not _is_appworld_record(record):
        return None
    task_instruction = record.task_instruction or (
        record.turns[0].observation if record.turns else ""
    )
    context: dict[str, Any] = {}
    loader = getattr(_appworld_env_module, "load_task_prompt_context", None)
    if callable(loader) and not use_mock_env:
        try:
            loaded = loader(record.task_id)
            if isinstance(loaded, dict):
                context.update(loaded)
        except Exception:
            logging.debug(
                "Falling back to record metadata for task %s prompt context.",
                record.task_id,
                exc_info=True,
            )
    for key in ("supervisor", "date", "app_descriptions"):
        if key in record.metadata and key not in context:
            context[key] = record.metadata[key]
    kwargs: dict[str, Any] = {"include_fewshot": True}
    params = inspect.signature(build_initial_messages).parameters
    for key in ("supervisor", "date", "app_descriptions"):
        if key in params and key in context:
            kwargs[key] = context[key]
    return build_initial_messages(task_instruction, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sft-config",
        type=Path,
        help="SFT YAML (default: configs/sft_cot_proxy.yaml).",
    )
    parser.add_argument("--raw-teacher-jsonl", type=Path)
    parser.add_argument("--raw-replay-jsonl", type=Path)
    parser.add_argument(
        "--tokenizer", help="Hugging Face tokenizer ID or local directory."
    )
    parser.add_argument("--format-mode", choices=_MODES)
    parser.add_argument("--output-teacher-jsonl", type=Path)
    parser.add_argument("--output-replay-jsonl", type=Path)
    parser.add_argument("--rl-output-parquet", type=Path)
    parser.add_argument("--rl-split", default="train")
    parser.add_argument("--audit-report", type=Path)
    parser.add_argument("--use-mock-tokenizer", action="store_true")
    parser.add_argument("--use-mock-env", action="store_true")
    parser.add_argument(
        "--use-loop-prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Format AppWorld trajectories with the LOOP 1-shot prefix and Output wrapper (default: true).",
    )
    parser.add_argument(
        "--max-observation-tokens",
        type=int,
        default=3000,
        help="Maximum tokens retained per observation turn (<=0 disables clipping).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    load_dotenv()

    config_path = args.sft_config or Path(
        f"configs/sft_{'action_only' if args.format_mode == 'action_only' else 'cot_proxy'}.yaml"
    )
    config = load_yaml_config(config_path)
    configured_mode = config["format_mode"]
    mode = args.format_mode or configured_mode
    formatted_dir = Path("data/formatted") / mode
    raw_teacher = args.raw_teacher_jsonl or Path(
        config.get("raw_teacher_jsonl_path", "data/teacher/appworld_train.jsonl")
    )
    raw_replay = args.raw_replay_jsonl or Path(
        config.get("raw_replay_jsonl_path", "data/replay/train.jsonl")
    )
    teacher_output = args.output_teacher_jsonl or (
        Path(config["teacher_jsonl_path"])
        if mode == configured_mode
        else formatted_dir / "teacher.jsonl"
    )
    replay_output = args.output_replay_jsonl or (
        Path(config["replay_jsonl_path"])
        if mode == configured_mode
        else formatted_dir / "replay.jsonl"
    )
    rl_output = (
        args.rl_output_parquet or Path("data/rl") / f"appworld_{args.rl_split}.parquet"
    )
    audit_path = args.audit_report or teacher_output.with_name("audit.json")
    outputs = [
        path.resolve()
        for path in (teacher_output, replay_output, rl_output, audit_path)
    ]
    if len(set(outputs)) != len(outputs) or {
        raw_teacher.resolve(),
        raw_replay.resolve(),
    }.intersection(outputs):
        parser.error("Use distinct paths for the raw inputs and generated outputs.")

    if args.use_mock_tokenizer:
        tokenizer = SimpleWhitespaceTokenizer()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or config["model"])

    max_length = config["max_length"]
    max_obs_tokens = (
        args.max_observation_tokens if args.max_observation_tokens > 0 else None
    )
    teacher = []
    chatter_turns = chatter_chars = empty_think_blocks = 0
    for item in read_jsonl(raw_teacher):
        record = TrajectoryRecord.model_validate(item)
        initial_messages = _resolve_teacher_initial_messages(
            record,
            use_loop_prompt=args.use_loop_prompt,
            use_mock_env=args.use_mock_env,
        )
        # Match the teacher turns in the CoT-Proxy and action-only comparison.
        matched_turns = (
            format_trajectory(
                record,
                tokenizer,
                max_length,
                mode="cot_proxy",
                initial_messages=initial_messages,
                use_loop_prompt=args.use_loop_prompt,
                max_observation_tokens=max_obs_tokens,
            ).num_turns_kept
            if mode == "action_only"
            else None
        )
        sample = format_trajectory(
            record,
            tokenizer,
            max_length,
            mode=mode,
            max_turns_override=matched_turns,
            initial_messages=initial_messages,
            use_loop_prompt=args.use_loop_prompt,
            max_observation_tokens=max_obs_tokens,
        )
        teacher.append(sample)
        chatter_turns += sum(turn.had_chatter_stripped for turn in record.turns)
        chatter_chars += sum(turn.chatter_chars_stripped for turn in record.turns)
        if sample.input_ids:
            empty_think_blocks += (
                sample.num_summary_missing_turns
                if mode == "summary_as_cot"
                else sample.num_turns_kept
            )

    replay = [
        format_replay_sample(ReplayRecord.model_validate(item), tokenizer, max_length)
        for item in read_jsonl(raw_replay)
    ]
    # Audit before dropping so fully truncated records are counted.
    audit = audit_formatted_samples(teacher + replay)
    kept_teacher = [sample for sample in teacher if sample.input_ids]
    kept_replay = [sample for sample in replay if sample.input_ids]
    dropped_teacher = len(teacher) - len(kept_teacher)
    dropped_replay = len(replay) - len(kept_replay)
    logging.info(
        "Dropped %d teacher and %d replay samples with empty input_ids.",
        dropped_teacher,
        dropped_replay,
    )

    task_ids = load_task_ids(args.rl_split, use_mock=args.use_mock_env)
    rl_rows = build_rl_dataset(
        task_ids, rl_output, split=args.rl_split, use_mock=args.use_mock_env
    )
    write_jsonl(teacher_output, kept_teacher)
    write_jsonl(replay_output, kept_replay)

    expected_think_tokens = empty_think_blocks * len(
        tokenizer.encode(EMPTY_THINK_PREFILL, add_special_tokens=False)
    )
    audit.update(
        format_mode=mode,
        max_length=max_length,
        empty_think_mask_rate=(
            audit["num_masked_think_tokens"] / expected_think_tokens
            if expected_think_tokens
            else None
        ),
        num_empty_think_tokens=expected_think_tokens,
        num_chatter_stripped_turns=chatter_turns,
        num_chatter_stripped_chars=chatter_chars,
        num_dropped_teacher_samples=dropped_teacher,
        num_dropped_replay_samples=dropped_replay,
        num_exported_teacher_samples=len(kept_teacher),
        num_exported_replay_samples=len(kept_replay),
        rl_split=args.rl_split,
        rl_rows=rl_rows,
        rl_output_parquet=str(rl_output),
        teacher_jsonl_path=str(teacher_output),
        replay_jsonl_path=str(replay_output),
    )
    report = json.dumps(audit, indent=2)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

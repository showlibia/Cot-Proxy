"""Collect and journal AppWorld teacher trajectories through a Responses relay."""

import argparse
import json
import logging
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import httpx

from cot_proxy.schemas import load_yaml_config
from cot_proxy.teacher.collector import AppWorldTeacherCollector, CollectorConfig
from cot_proxy.teacher.responses_client import ResponsesAPIClient, ResponsesClientConfig


def _mock_response(request: httpx.Request) -> httpx.Response:
    history = json.loads(request.content)["input"]
    continued = any(item.get("id") == "msg_mock_first" for item in history)
    code = (
        "apis.supervisor.complete_task()" if continued else "print('mock observation')"
    )
    output = [
        {
            "id": "msg_mock_second" if continued else "msg_mock_first",
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": f"Running the action.\n```python\n{code}\n```",
                }
            ],
        }
    ]
    if not continued:
        output.insert(
            0,
            {
                "type": "reasoning",
                "summary": [
                    {"type": "summary_text", "text": "Inspect the current state."}
                ],
            },
        )
    return httpx.Response(200, json={"output": output})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/collect_appworld.yaml")
    )
    parser.add_argument("--split")
    parser.add_argument("--limit-tasks", type=int)
    parser.add_argument("--rollouts-per-task", type=int)
    parser.add_argument(
        "--output", type=Path, help="Override export and use a sibling attempt journal."
    )
    parser.add_argument(
        "--keep-all",
        action="store_true",
        help="Export all scored attempts (disables TGC and truncation filtering).",
    )
    parser.add_argument(
        "--max-observation-chars",
        type=int,
        help="Max characters per environment observation during collection (0 disables truncation).",
    )
    parser.add_argument(
        "--max-truncated-turns",
        type=int,
        help="Max truncated turns allowed in exported trajectories (negative disables filtering).",
    )
    parser.add_argument("--no-carry-encrypted-reasoning", action="store_true")
    parser.add_argument(
        "--remote-env-url",
        help="Optional `appworld serve environment` HTTP URL (or set APPWORLD_ENV_URL).",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Use mock AppWorld and an offline Responses relay.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv()

    config = load_yaml_config(args.config)
    teacher = config.pop("teacher")
    retry = config.pop("retry", {})
    carry = config.get("carry_encrypted_reasoning", True)
    carry_env = os.getenv(
        teacher.get(
            "carry_encrypted_reasoning_env", "TEACHER_CARRY_ENCRYPTED_REASONING"
        )
    )
    if carry_env:
        value = carry_env.strip().lower()
        if value not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            parser.error(
                "The encrypted reasoning environment setting must be a boolean."
            )
        carry = value in {"true", "1", "yes", "on"}
    carry = carry and not args.no_carry_encrypted_reasoning

    original = Path(config["output_jsonl_path"])
    split = args.split or config.get("split", "train")
    alternate_run = args.use_mock or split != config.get("split", "train")
    # Resume from the configured journal when the user names the same live export.
    if args.output is not None:
        config["output_jsonl_path"] = args.output
        if alternate_run or args.output.resolve() != original.resolve():
            config["resume_jsonl_path"] = None
    elif alternate_run:
        prefix = "mock_" if args.use_mock else ""
        config.update(
            output_jsonl_path=original.with_name(f"{prefix}appworld_{split}.jsonl"),
            resume_jsonl_path=None,
        )
    for key, value in (
        ("split", args.split),
        ("task_limit", args.limit_tasks),
        ("rollouts_per_task", args.rollouts_per_task),
    ):
        if value is not None:
            config[key] = value
    remote_env_url = (
        args.remote_env_url
        or config.get("remote_environment_url")
        or os.getenv("APPWORLD_ENV_URL")
        or None
    )
    config.update(
        carry_encrypted_reasoning=carry,
        use_mock=args.use_mock,
        remote_environment_url=None if args.use_mock else remote_env_url,
    )
    if args.max_observation_chars is not None:
        if args.max_observation_chars < 0:
            parser.error("--max-observation-chars must be >= 0 (use 0 to disable).")
        config["max_observation_chars"] = (
            None if args.max_observation_chars == 0 else args.max_observation_chars
        )
    if args.max_truncated_turns is not None:
        config["max_truncated_turns"] = (
            None if args.max_truncated_turns < 0 else args.max_truncated_turns
        )
    if args.keep_all:
        config["filter_tgc_only"] = False
        config["max_truncated_turns"] = None

    if args.use_mock:
        base_url, api_key, model = "https://mock.invalid/v1", "", "mock-teacher"
        transport = httpx.MockTransport(_mock_response)
    else:
        base_url = os.getenv(teacher["base_url_env"], "")
        api_key = os.getenv(teacher["api_key_env"], "")
        model = os.getenv(teacher["model_env"], "")
        if not (base_url and model):
            parser.error(
                f"Set {teacher['base_url_env']} and {teacher['model_env']} for live collection."
            )
        transport = None

    client_config = ResponsesClientConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        reasoning_effort=os.getenv(
            teacher.get("reasoning_effort_env", "TEACHER_REASONING_EFFORT"), "medium"
        ),
        reasoning_summary=os.getenv(
            teacher.get("reasoning_summary_env", "TEACHER_REASONING_SUMMARY"), "auto"
        )
        or None,
        carry_encrypted_reasoning=carry,
        store=teacher.get("store", False),
        timeout_seconds=teacher.get("timeout_seconds", 120),
        max_output_tokens=teacher.get("max_output_tokens"),
        max_retries=retry.get("max_attempts", 5) - 1,
        initial_backoff_seconds=retry.get("initial_backoff_seconds", 1.0),
        max_backoff_seconds=retry.get("max_backoff_seconds", 30.0),
    )
    with (
        redirect_stdout(sys.stderr),
        ResponsesAPIClient(client_config, transport=transport) as client,
    ):
        stats = AppWorldTeacherCollector(CollectorConfig(**config), client).collect()
    print(json.dumps(stats, indent=2))
    if stats["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

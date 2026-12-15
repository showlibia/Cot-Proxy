"""Top up hard/under-represented AppWorld tasks with high-effort resampling."""

import argparse
import json
import logging
import os
from pathlib import Path
import queue

import httpx
from dotenv import load_dotenv

from cot_proxy.env.appworld_env import (
    BaseAppWorldEnv,
    RemoteAppWorldEnv,
    load_task_ids,
)
from cot_proxy.teacher.collector import resolve_attempts_journal_path
from cot_proxy.teacher.responses_client import ResponsesAPIClient, ResponsesClientConfig
from cot_proxy.teacher.topup import TopUpConfig, run_hard_task_topup


class _PooledRemoteEnv(RemoteAppWorldEnv):
    def __init__(
        self,
        task_id: str,
        experiment_name: str,
        *,
        pool: queue.Queue[str],
        max_interactions: int = 50,
    ) -> None:
        self._pool = pool
        self._url: str | None = pool.get()
        try:
            super().__init__(
                task_id,
                experiment_name,
                remote_environment_url=self._url,
                max_interactions=max_interactions,
            )
        except BaseException:
            self._release()
            raise

    def _release(self) -> None:
        if self._url is not None:
            url = self._url
            self._url = None
            self._pool.put(url)

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._release()


def _healthy_env_urls(raw_urls: list[str]) -> list[str]:
    ok: list[str] = []
    with httpx.Client(trust_env=False, timeout=5.0) as client:
        for url in raw_urls:
            try:
                r = client.get(f"{url.rstrip('/')}/")
                r.raise_for_status()
                ok.append(url)
            except Exception:
                pass
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--output",
        type=Path,
        help="Filtered TGC=1 JSONL (defaults to <COT_PROXY_DATA_DIR>/appworld_<split>.jsonl).",
    )
    parser.add_argument(
        "--journal",
        type=Path,
        help="Attempts journal JSONL (defaults to <output_stem>_attempts.jsonl).",
    )
    parser.add_argument("--target-successes", type=int, default=3)
    parser.add_argument("--d3-target-successes", type=int, default=4)
    parser.add_argument("--max-extra-attempts", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument(
        "--max-observation-chars",
        type=int,
        default=10000,
        help="Max characters per environment observation during collection (0 disables truncation).",
    )
    parser.add_argument(
        "--max-truncated-turns",
        type=int,
        default=0,
        help="Max truncated turns allowed for a qualifying success (negative disables filtering).",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="high",
        help="Higher reasoning effort for hard-task top-up (default: high).",
    )
    parser.add_argument("--reasoning-summary", default="detailed")
    parser.add_argument("--no-carry-encrypted-reasoning", action="store_true")
    parser.add_argument(
        "--only-splits-json",
        type=Path,
        help="Optional split manifest (e.g. configs/appworld_project_splits.json) to restrict top-up to a subset.",
    )
    parser.add_argument("--split-key", default="sft")
    parser.add_argument(
        "--remote-env-urls", help="Comma-separated AppWorld server URLs."
    )
    parser.add_argument("--use-mock", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    load_dotenv()

    if args.max_observation_chars < 0:
        parser.error("--max-observation-chars must be >= 0 (use 0 to disable).")
    max_observation_chars = (
        None if args.max_observation_chars == 0 else args.max_observation_chars
    )
    max_truncated_turns = (
        None if args.max_truncated_turns < 0 else args.max_truncated_turns
    )

    data_dir = Path(os.getenv("COT_PROXY_DATA_DIR", r"E:\Cot-Proxy-data\teacher"))
    output = args.output or (data_dir / f"appworld_{args.split}.jsonl")
    journal = args.journal or resolve_attempts_journal_path(output)

    allowed: tuple[str, ...] | None = None
    if args.only_splits_json:
        manifest = json.loads(args.only_splits_json.read_text(encoding="utf-8"))
        allowed = tuple(manifest["splits"][args.split_key])

    task_ids = load_task_ids(args.split, use_mock=args.use_mock)

    env_factory = None
    concurrency = 1
    remote_url: str | None = None
    if not args.use_mock:
        raw_urls_str = (
            args.remote_env_urls
            or os.getenv("APPWORLD_ENV_URLS")
            or os.getenv("APPWORLD_ENV_URL")
            or ""
        )
        raw_urls = [u.strip() for u in raw_urls_str.split(",") if u.strip()]
        healthy = _healthy_env_urls(raw_urls) if raw_urls else []
        if healthy:
            pool: queue.Queue[str] = queue.Queue()
            for u in healthy:
                pool.put(u)
            concurrency = len(healthy)
            remote_url = healthy[0]

            def _factory(tid: str, exp: str) -> BaseAppWorldEnv:
                return _PooledRemoteEnv(
                    tid, exp, pool=pool, max_interactions=args.max_turns
                )

            env_factory = _factory

    carry = not args.no_carry_encrypted_reasoning
    if args.use_mock:
        base_url, api_key, model = "https://mock.invalid/v1", "", "mock-teacher"
        transport = httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "output": [
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": "Solve."}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "```python\napis.supervisor.complete_task()\n```",
                                }
                            ],
                        },
                    ]
                },
            )
        )
    else:
        base_url = os.getenv("TEACHER_BASE_URL", "")
        api_key = os.getenv("TEACHER_API_KEY", "")
        model = os.getenv("TEACHER_MODEL", "")
        if not (base_url and model):
            parser.error("Set TEACHER_BASE_URL and TEACHER_MODEL in .env")
        transport = None

    client_cfg = ResponsesClientConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        reasoning_effort=args.reasoning_effort,
        reasoning_summary=args.reasoning_summary or None,
        carry_encrypted_reasoning=carry,
        timeout_seconds=180.0,
        max_output_tokens=8192,
        max_retries=4,
    )
    topup_cfg = TopUpConfig(
        split=args.split,
        output_jsonl_path=output,
        journal_jsonl_path=journal,
        target_successes=args.target_successes,
        d3_target_successes=args.d3_target_successes,
        max_extra_attempts=args.max_extra_attempts,
        max_turns=args.max_turns,
        max_observation_chars=max_observation_chars,
        max_truncated_turns=max_truncated_turns,
        concurrency=concurrency,
        carry_encrypted_reasoning=carry,
        use_mock=args.use_mock,
        remote_environment_url=remote_url,
        allowed_task_ids=allowed,
    )
    with ResponsesAPIClient(client_cfg, transport=transport) as client:
        stats = run_hard_task_topup(
            topup_cfg,
            client,
            task_ids=task_ids,
            env_factory=env_factory,
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

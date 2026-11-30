"""Watch the local collector service: auto-launch `dev` after `train`, then optionally top up hard tasks."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()


def _wait_for_job(client: httpx.Client, url: str, poll_seconds: float) -> dict:
    while True:
        st = client.get(f"{url}/status").json()
        status = st.get("status")
        split = st.get("split")
        print(
            f"[{time.strftime('%H:%M:%S')}] split={split} status={status} "
            f"attempts={st.get('saved_attempts_on_disk')}/{st.get('target_rollouts')} "
            f"kept={st.get('saved_kept_on_disk')}",
            flush=True,
        )
        if status not in {"running", "stopping"}:
            return st
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collector-url", default="http://127.0.0.1:18765")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--rollouts-per-task", type=int, default=3)
    parser.add_argument(
        "--auto-topup",
        action="store_true",
        help="After both train and dev finish, automatically run 01b_topup_hard_tasks.py on both splits.",
    )
    parser.add_argument("--target-successes", type=int, default=3)
    parser.add_argument("--d3-target-successes", type=int, default=4)
    parser.add_argument("--max-extra-attempts", type=int, default=6)
    args = parser.parse_args()

    url = args.collector_url.rstrip("/")
    base_url = os.getenv("TEACHER_BASE_URL", "http://127.0.0.1:3425/v1")
    api_key = os.getenv("TEACHER_API_KEY", "magpie")
    model = os.getenv("TEACHER_MODEL", "codex/gpt-6.1-sol")
    effort = os.getenv("TEACHER_REASONING_EFFORT", "medium")
    summary = os.getenv("TEACHER_REASONING_SUMMARY", "detailed")
    carry = os.getenv("TEACHER_CARRY_ENCRYPTED_REASONING", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    with httpx.Client(trust_env=False, timeout=30.0) as client:
        st = _wait_for_job(client, url, args.poll_seconds)
        if st.get("status") in {"failed", "stopped"}:
            print(
                f"Stopping watcher because job ended with {st.get('status')}: {st.get('error')}",
                flush=True,
            )
            return

        if st.get("split") != "dev":
            payload = {
                "base_url": base_url,
                "api_key": api_key,
                "model": model,
                "split": "dev",
                "rollouts_per_task": args.rollouts_per_task,
                "max_turns": 50,
                "reasoning_effort": effort,
                "reasoning_summary": summary,
                "carry_encrypted_reasoning": carry,
                "keep_all": False,
                "timeout_seconds": 120.0,
            }
            resp = client.post(f"{url}/collect", json=payload)
            resp.raise_for_status()
            print(
                "Auto-queued dev collection:",
                json.dumps(resp.json(), ensure_ascii=False),
                flush=True,
            )
            st = _wait_for_job(client, url, args.poll_seconds)
            if st.get("status") in {"failed", "stopped"}:
                print(
                    f"Stopping watcher because dev ended with {st.get('status')}: {st.get('error')}",
                    flush=True,
                )
                return

    if args.auto_topup:
        topup_script = Path(__file__).with_name("01b_topup_hard_tasks.py")
        for split in ("train", "dev"):
            print(
                f"[{time.strftime('%H:%M:%S')}] Starting high-effort top-up for split={split}",
                flush=True,
            )
            cmd = [
                sys.executable,
                str(topup_script),
                "--split",
                split,
                "--target-successes",
                str(args.target_successes),
                "--d3-target-successes",
                str(args.d3_target_successes),
                "--max-extra-attempts",
                str(args.max_extra_attempts),
                "--reasoning-effort",
                "high",
            ]
            subprocess.run(cmd, check=True)
        print(
            f"[{time.strftime('%H:%M:%S')}] All train + dev collection and hard-task top-ups completed!",
            flush=True,
        )


if __name__ == "__main__":
    main()

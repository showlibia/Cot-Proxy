"""Watch the local collector service and automatically launch `dev` once `train` completes."""

import argparse
import json
import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collector-url", default="http://127.0.0.1:18765")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--rollouts-per-task", type=int, default=3)
    args = parser.parse_args()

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
        while True:
            st = client.get(f"{args.collector_url.rstrip('/')}/status").json()
            status = st.get("status")
            split = st.get("split")
            print(
                f"[{time.strftime('%H:%M:%S')}] split={split} status={status} "
                f"attempts={st.get('saved_attempts_on_disk')}/{st.get('target_rollouts')} "
                f"kept={st.get('saved_kept_on_disk')}",
                flush=True,
            )
            if status in {"completed", "idle"} and split != "dev":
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
                resp = client.post(
                    f"{args.collector_url.rstrip('/')}/collect", json=payload
                )
                resp.raise_for_status()
                print(
                    "Auto-queued dev collection:",
                    json.dumps(resp.json(), ensure_ascii=False),
                    flush=True,
                )
                return
            if status in {"failed", "stopped"}:
                print(
                    f"Halting watcher because previous job ended with status={status}: {st.get('error')}",
                    flush=True,
                )
                return
            if split == "dev":
                print(
                    "dev collection already active or completed; exiting watcher.",
                    flush=True,
                )
                return
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()

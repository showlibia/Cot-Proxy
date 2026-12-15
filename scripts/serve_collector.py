"""Lightweight local HTTP service for collecting offline AppWorld teacher data.

Run with uvicorn (no heavy web frontend required — Swagger UI is available at /docs):
    .venv/Scripts/python.exe scripts/serve_collector.py --port 8765
"""

import argparse
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from cot_proxy.env.appworld_env import (
    BaseAppWorldEnv,
    RemoteAppWorldEnv,
    load_task_ids,
)
from cot_proxy.schemas import read_jsonl
from cot_proxy.teacher.collector import (
    AppWorldTeacherCollector,
    CollectorConfig,
    resolve_attempts_journal_path,
)
from cot_proxy.teacher.responses_client import ResponsesAPIClient, ResponsesClientConfig

load_dotenv()

DEFAULT_APPWORLD_ENV_URL = os.getenv("APPWORLD_ENV_URL", "http://127.0.0.1:19000")
DEFAULT_DATA_DIR = Path(os.getenv("COT_PROXY_DATA_DIR", r"E:\Cot-Proxy-data\teacher"))


def _configured_env_urls() -> list[str]:
    raw = os.getenv("APPWORLD_ENV_URLS", "").strip()
    if raw:
        urls = [u.strip() for u in raw.split(",") if u.strip()]
        if urls:
            return urls
    return [os.getenv("APPWORLD_ENV_URL", DEFAULT_APPWORLD_ENV_URL)]


class _PooledRemoteAppWorldEnv(RemoteAppWorldEnv):
    """RemoteAppWorldEnv that returns its leased server URL to a pool on close."""

    def __init__(
        self,
        task_id: str,
        experiment_name: str,
        *,
        pool: queue.Queue[str],
        max_interactions: int = 50,
    ) -> None:
        self._pool = pool
        self._leased_url: str | None = pool.get()
        try:
            super().__init__(
                task_id,
                experiment_name,
                remote_environment_url=self._leased_url,
                max_interactions=max_interactions,
            )
        except BaseException:
            self._release_url()
            raise

    def _release_url(self) -> None:
        if self._leased_url is not None:
            url = self._leased_url
            self._leased_url = None
            self._pool.put(url)

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._release_url()


class RelayProbeRequest(BaseModel):
    base_url: str = Field(
        ..., description="Responses API relay base URL, e.g. https://relay.example/v1"
    )
    api_key: str = Field(..., description="API key for the closed-source model relay")
    model: str = Field(..., description="Teacher model identifier")
    reasoning_effort: str = Field(default="medium")
    reasoning_summary: str | None = Field(default="auto")
    carry_encrypted_reasoning: bool = Field(default=True)
    timeout_seconds: float = Field(default=60.0)


class CollectRequest(RelayProbeRequest):
    split: str = Field(default="train")
    limit_tasks: int | None = Field(default=None, ge=1)
    rollouts_per_task: int = Field(default=3, ge=1)
    max_turns: int = Field(default=50, ge=1)
    max_observation_chars: int | None = Field(
        default=10000,
        ge=1,
        description="Max characters per environment observation (null disables truncation)",
    )
    max_truncated_turns: int | None = Field(
        default=0,
        ge=0,
        description="Max truncated turns allowed in exported trajectories (null disables filtering)",
    )
    keep_all: bool = Field(
        default=False,
        description="If true, export all scored attempts (disables TGC and truncation filtering)",
    )
    output_jsonl_path: str | None = Field(
        default=None,
        description="Override output JSONL path (defaults to <COT_PROXY_DATA_DIR>/appworld_<split>.jsonl)",
    )


class _JobState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status: str = "idle"
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.stop_event: threading.Event | None = None
        self.thread: threading.Thread | None = None
        self.output_path: str | None = None
        self.journal_path: str | None = None
        self.model: str | None = None
        self.split: str | None = None
        self.target_rollouts: int | None = None
        self.stats: dict[str, int] | None = None
        self.error: str | None = None


state = _JobState()
app = FastAPI(
    title="CoT-Proxy Offline Data Collector Service",
    description="Submit closed-source Responses API credentials to collect and save AppWorld trajectories locally.",
    version="0.1.0",
)


def _count_jsonl(path_str: str | None) -> int:
    if not path_str:
        return 0
    path = Path(path_str)
    if not path.is_file():
        return 0
    try:
        return sum(1 for _ in read_jsonl(path))
    except Exception:
        return 0


def _check_appworld_server(url: str) -> tuple[bool, str]:
    try:
        resp = httpx.get(f"{url.rstrip('/')}/", timeout=5.0)
        resp.raise_for_status()
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


@app.get("/health")
def health() -> dict[str, Any]:
    env_urls = _configured_env_urls()
    appworld_root = os.getenv("APPWORLD_ROOT", "")
    checks = {url: _check_appworld_server(url) for url in env_urls}
    healthy_urls = [url for url, (ok, _) in checks.items() if ok]
    train_tasks = 0
    task_error: str | None = None
    try:
        train_tasks = len(load_task_ids("train"))
    except Exception as exc:
        task_error = f"{type(exc).__name__}: {exc}"
    return {
        "service": "ready" if healthy_urls and train_tasks > 0 else "degraded",
        "appworld_env_urls": env_urls,
        "healthy_appworld_urls": healthy_urls,
        "appworld_sandbox_ok": len(healthy_urls) > 0,
        "appworld_sandbox_details": {u: detail for u, (_, detail) in checks.items()},
        "appworld_root": appworld_root,
        "train_tasks_available": train_tasks,
        "task_error": task_error,
        "default_output_dir": str(DEFAULT_DATA_DIR),
        "job_status": state.status,
    }


@app.post("/test-relay")
def test_relay(req: RelayProbeRequest) -> dict[str, Any]:
    """Send a minimal 1-turn request to verify relay compatibility before collecting."""
    client_cfg = ResponsesClientConfig(
        base_url=req.base_url,
        api_key=req.api_key,
        model=req.model,
        reasoning_effort=req.reasoning_effort,
        reasoning_summary=req.reasoning_summary,
        carry_encrypted_reasoning=req.carry_encrypted_reasoning,
        timeout_seconds=req.timeout_seconds,
        max_output_tokens=256,
        max_retries=1,
    )
    try:
        with ResponsesAPIClient(client_cfg) as client:
            res = client.create_turn(
                [
                    {
                        "role": "user",
                        "content": "Reply with one Python block: ```python\nprint(2 + 2)\n```",
                    }
                ]
            )
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Relay test failed: {type(exc).__name__}: {exc}"
        ) from exc
    return {
        "ok": True,
        "model": req.model,
        "response_id": res.response_id,
        "has_reasoning_summary": bool(
            res.reasoning_summary and res.reasoning_summary.strip()
        ),
        "reasoning_summary_preview": (res.reasoning_summary or "")[:300],
        "has_encrypted_reasoning": len(res.encrypted_reasoning_items) > 0,
        "text_preview": res.text[:300],
        "usage": res.usage,
    }


@app.post("/collect")
def start_collect(req: CollectRequest) -> dict[str, Any]:
    """Start offline AppWorld trajectory collection in the background and save JSONL to disk."""
    env_urls = _configured_env_urls()
    healthy_urls = [url for url in env_urls if _check_appworld_server(url)[0]]
    if not healthy_urls:
        raise HTTPException(
            status_code=503,
            detail=f"No healthy AppWorld sandbox server among {env_urls}",
        )

    try:
        task_ids = load_task_ids(req.split, limit=req.limit_tasks)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to load split {req.split!r}: {exc}"
        ) from exc

    output_path = (
        Path(req.output_jsonl_path)
        if req.output_jsonl_path
        else DEFAULT_DATA_DIR / f"appworld_{req.split}.jsonl"
    )
    journal_path = resolve_attempts_journal_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with state.lock:
        if state.status in {"running", "stopping"}:
            raise HTTPException(
                status_code=409,
                detail="A collection job is already running. Check GET /status or call POST /stop first.",
            )
        stop_event = threading.Event()
        state.status = "running"
        state.started_at = time.time()
        state.finished_at = None
        state.stop_event = stop_event
        state.output_path = str(output_path)
        state.journal_path = str(journal_path)
        state.model = req.model
        state.split = req.split
        state.target_rollouts = len(task_ids) * req.rollouts_per_task
        state.stats = None
        state.error = None

        def _worker() -> None:
            client_cfg = ResponsesClientConfig(
                base_url=req.base_url,
                api_key=req.api_key,
                model=req.model,
                reasoning_effort=req.reasoning_effort,
                reasoning_summary=req.reasoning_summary,
                carry_encrypted_reasoning=req.carry_encrypted_reasoning,
                timeout_seconds=req.timeout_seconds,
                max_output_tokens=8192,
                max_retries=4,
            )
            url_pool: queue.Queue[str] = queue.Queue()
            for url in healthy_urls:
                url_pool.put(url)

            def _pooled_env_factory(
                task_id: str, experiment_name: str
            ) -> BaseAppWorldEnv:
                return _PooledRemoteAppWorldEnv(
                    task_id,
                    experiment_name,
                    pool=url_pool,
                    max_interactions=req.max_turns,
                )

            collector_cfg = CollectorConfig(
                split=req.split,
                task_limit=req.limit_tasks,
                rollouts_per_task=req.rollouts_per_task,
                max_turns=req.max_turns,
                max_observation_chars=req.max_observation_chars,
                max_truncated_turns=None if req.keep_all else req.max_truncated_turns,
                concurrency=len(healthy_urls),
                filter_tgc_only=not req.keep_all,
                carry_encrypted_reasoning=req.carry_encrypted_reasoning,
                remote_environment_url=healthy_urls[0],
                output_jsonl_path=output_path,
                resume_jsonl_path=journal_path,
            )
            try:
                with ResponsesAPIClient(client_cfg) as client:
                    stats = AppWorldTeacherCollector(
                        collector_cfg, client, env_factory=_pooled_env_factory
                    ).collect(
                        task_ids=task_ids,
                        stop_event=stop_event,
                    )
                with state.lock:
                    state.stats = stats
                    state.status = "stopped" if stop_event.is_set() else "completed"
                    state.finished_at = time.time()
            except Exception as exc:
                with state.lock:
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.status = "failed"
                    state.finished_at = time.time()

        thread = threading.Thread(
            target=_worker, name="cot-proxy-collector", daemon=True
        )
        state.thread = thread
        thread.start()

    return {
        "accepted": True,
        "status": "running",
        "model": req.model,
        "split": req.split,
        "num_tasks": len(task_ids),
        "rollouts_per_task": req.rollouts_per_task,
        "target_rollouts": len(task_ids) * req.rollouts_per_task,
        "concurrency": len(healthy_urls),
        "healthy_appworld_urls": healthy_urls,
        "output_jsonl_path": str(output_path),
        "journal_jsonl_path": str(journal_path),
    }


@app.get("/status")
def status() -> dict[str, Any]:
    with state.lock:
        elapsed = None
        if state.started_at is not None:
            end = state.finished_at if state.finished_at is not None else time.time()
            elapsed = round(end - state.started_at, 1)
        return {
            "status": state.status,
            "model": state.model,
            "split": state.split,
            "target_rollouts": state.target_rollouts,
            "saved_attempts_on_disk": _count_jsonl(state.journal_path),
            "saved_kept_on_disk": _count_jsonl(state.output_path),
            "output_jsonl_path": state.output_path,
            "journal_jsonl_path": state.journal_path,
            "elapsed_seconds": elapsed,
            "stats": state.stats,
            "error": state.error,
        }


@app.post("/stop")
def stop_collect() -> dict[str, Any]:
    """Request graceful stop after the active trajectory completes and checkpoints."""
    with state.lock:
        if state.status != "running" or state.stop_event is None:
            return {"status": state.status, "message": "No running collection job."}
        state.stop_event.set()
        state.status = "stopping"
        return {
            "status": "stopping",
            "message": "Stop requested; will halt cleanly after the active rollout finishes.",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

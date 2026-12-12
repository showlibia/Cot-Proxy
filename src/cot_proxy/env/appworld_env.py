"""A common interface for real and scripted AppWorld rollouts."""

import ast
import json
import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

# The local SDK implements execution timeouts with SIGALRM. Remote workers
# run on Linux even when the HTTP client runs on Windows.
_LOCAL_TIMEOUT = None if os.name == "nt" else 60


@dataclass(frozen=True)
class AppWorldEvalResult:
    tgc: float
    sgc: float
    completed: bool
    details: dict[str, Any] = field(default_factory=dict)


class BaseAppWorldEnv(ABC):
    task_id: str
    experiment_name: str
    task_instruction: str
    closed: bool

    @property
    def task_metadata(self) -> dict[str, Any]:
        """Optional task prompt metadata (supervisor, date, app_descriptions)."""
        return dict(getattr(self, "_task_metadata", {}))

    @abstractmethod
    def step(self, code: str) -> tuple[str, bool]:
        """Execute an action and return its observation and completion flag."""

    @abstractmethod
    def task_completed(self) -> bool:
        """Return whether the agent marked the task complete."""

    @abstractmethod
    def evaluate(self) -> AppWorldEvalResult:
        """Score the current task state."""

    @abstractmethod
    def close(self) -> None:
        """Release the environment's resources."""

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError(f"AppWorld environment for {self.task_id!r} is closed")

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class RealAppWorldEnv(BaseAppWorldEnv):
    """Wrap the optional AppWorld SDK. Run one live world per worker process."""

    # AppWorld initializes a world by closing shared databases and time freezers.
    _world_lock = Lock()

    def __init__(
        self,
        task_id: str,
        experiment_name: str,
        *,
        experiment_root: str | Path = "outputs/appworld",
        max_interactions: int = 50,
        timeout_seconds: int | None = _LOCAL_TIMEOUT,
        **world_options: Any,
    ) -> None:
        from appworld import AppWorld

        for label, value in (
            ("task_id", task_id),
            ("experiment_name", experiment_name),
        ):
            if value in {"", ".", ".."} or Path(value).name != value:
                raise ValueError(f"{label} must be a single path component")

        if not self._world_lock.acquire(blocking=False):
            raise RuntimeError("AppWorld supports one live world per process")
        try:
            root = Path(experiment_root).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            self.experiment_dir = Path(mkdtemp(prefix=f"{experiment_name}-", dir=root))
            self.experiment_name = self.experiment_dir.name
            self.task_id = task_id
            # The SDK joins experiment_name onto its output root. An absolute path
            # places its task logs and evaluation state in this rollout directory.
            self._world = AppWorld(
                task_id=task_id,
                experiment_name=str(self.experiment_dir),
                max_interactions=max_interactions,
                timeout_seconds=timeout_seconds,
                **world_options,
            )
        except BaseException:
            self._world_lock.release()
            raise
        self.closed = False
        try:
            self._task_metadata = _extract_task_object_context(self._world.task)
        except BaseException:
            self.close()
            raise

    @property
    def task_instruction(self) -> str:
        return self._world.task.instruction

    def step(self, code: str) -> tuple[str, bool]:
        self._require_open()
        observation = self._world.execute(code)
        return observation, self.task_completed()

    def task_completed(self) -> bool:
        self._require_open()
        return self._world.task_completed()

    def evaluate(self) -> AppWorldEvalResult:
        completed = self.task_completed()
        tracker = self._world.evaluate(suppress_errors=True)
        tgc = float(tracker.success)
        details = {**tracker.to_dict(), "scenario_id": self._world.task.generator_id}
        # The official SGC metric takes the minimum TGC in each scenario.
        return AppWorldEvalResult(
            tgc=tgc, sgc=tgc, completed=completed, details=details
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._world.close()
        finally:
            self._world_lock.release()


def _calls_complete_task(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            match node.func:
                case ast.Name(id="complete_task") | ast.Attribute(attr="complete_task"):
                    return True
    return False


class MockAppWorldEnv(BaseAppWorldEnv):
    """Replay scripted observations and recognize completion calls in Python actions."""

    def __init__(
        self,
        task_id: str,
        experiment_name: str,
        *,
        script: Sequence[str] = (),
        outcomes: Mapping[str, tuple[float, float]] | None = None,
        task_instruction: str = "Complete the mock AppWorld task.",
        task_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.task_id = task_id
        self.experiment_name = experiment_name
        self.task_instruction = task_instruction
        self._task_metadata = dict(task_metadata or {})
        self.closed = False
        self.call_history: list[str] = []
        self._observations = iter(tuple(script))
        self._outcomes = dict(outcomes or {})
        self._completed = False

    def step(self, code: str) -> tuple[str, bool]:
        self._require_open()
        self.call_history.append(code)
        self._completed = self._completed or _calls_complete_task(code)
        observation = next(self._observations, "Execution successful.")
        return observation, self._completed

    def task_completed(self) -> bool:
        self._require_open()
        return self._completed

    def evaluate(self) -> AppWorldEvalResult:
        completed = self.task_completed()
        default_score = float(completed)
        tgc, sgc = self._outcomes.get(self.task_id, (default_score, default_score))
        return AppWorldEvalResult(tgc, sgc, completed, {"task_id": self.task_id})

    def close(self) -> None:
        self.closed = True


class RemoteAppWorldEnv(BaseAppWorldEnv):
    """Talk to an `appworld serve environment` HTTP server without importing appworld."""

    def __init__(
        self,
        task_id: str,
        experiment_name: str,
        *,
        remote_environment_url: str,
        max_interactions: int = 50,
        timeout_seconds: int | None = 60,
        request_timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
        appworld_root: str | Path | None = None,
        **world_options: Any,
    ) -> None:
        self.task_id = task_id
        self.experiment_name = experiment_name
        self.base_url = remote_environment_url.rstrip("/")
        # AppWorld interrupts each execution. HTTP still needs a finite deadline
        # when that interrupt is disabled or the worker stops responding.
        if request_timeout is None:
            request_timeout = max(float(timeout_seconds or 60) + 30.0, 90.0)
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError("request_timeout must be finite and positive")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(request_timeout, connect=min(5.0, request_timeout)),
            transport=transport,
            trust_env=urlsplit(self.base_url).hostname
            not in {"127.0.0.1", "localhost", "::1"},
        )
        payload = {
            "task_id": task_id,
            "experiment_name": experiment_name,
            "max_interactions": max_interactions,
            "timeout_seconds": timeout_seconds,
            **world_options,
        }
        try:
            response = self._client.post("/initialize", json=payload)
            response.raise_for_status()
            data = response.json()["output"]
            self.task_instruction = str(data.get("instruction", ""))
        except BaseException:
            self._client.close()
            raise
        self.closed = False
        try:
            metadata = load_task_prompt_context(task_id, appworld_root=appworld_root)
            metadata.update(_extract_prompt_context(data))
            self._task_metadata = metadata
        except BaseException:
            self.close()
            raise

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        self._require_open()
        response = self._client.post(path, json=payload)
        response.raise_for_status()
        return response.json()["output"]

    def step(self, code: str) -> tuple[str, bool]:
        observation = str(
            self._post("/execute", {"task_id": self.task_id, "code": code})
        )
        return observation, self.task_completed()

    def task_completed(self) -> bool:
        return bool(self._post("/task_completed", {"task_id": self.task_id}))

    def evaluate(self) -> AppWorldEvalResult:
        completed = self.task_completed()
        raw = self._post(
            "/evaluate",
            {"task_id": self.task_id, "suppress_errors": True, "report": False},
        )
        details = dict(raw) if isinstance(raw, Mapping) else {"raw": raw}
        scenario_id = self.task_id.rsplit("_", 1)[0]
        details.setdefault("scenario_id", scenario_id)
        tgc = float(bool(details.get("success", details.get("passes_fully", False))))
        return AppWorldEvalResult(
            tgc=tgc, sgc=tgc, completed=completed, details=details
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._client.post(
                "/close", json={"task_id": self.task_id}, timeout=15.0
            ).raise_for_status()
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            logger.warning("AppWorld /close failed for %s: %s", self.task_id, exc)
        finally:
            try:
                self._client.close()
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                logger.warning(
                    "AppWorld client close failed for %s: %s", self.task_id, exc
                )


def create_appworld_env(
    task_id: str,
    experiment_name: str,
    use_mock: bool = False,
    *,
    remote_environment_url: str | None = None,
    **kwargs: Any,
) -> BaseAppWorldEnv:
    if use_mock:
        return MockAppWorldEnv(task_id, experiment_name, **kwargs)
    if remote_environment_url:
        kwargs.pop("experiment_root", None)
        return RemoteAppWorldEnv(
            task_id,
            experiment_name,
            remote_environment_url=remote_environment_url,
            **kwargs,
        )
    return RealAppWorldEnv(task_id, experiment_name, **kwargs)


def load_task_ids(
    split: str,
    use_mock: bool = False,
    limit: int | None = None,
    *,
    appworld_root: str | Path | None = None,
) -> list[str]:
    """Load task IDs from APPWORLD_ROOT dataset files, SDK, or mock fixtures."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    if use_mock:
        task_ids = [f"mock-{split}-{index:03d}" for index in range(1, 4)]
    else:
        root = appworld_root or os.getenv("APPWORLD_ROOT")
        dataset_file = (
            Path(root) / "data" / "datasets" / f"{split}.txt" if root else None
        )
        if dataset_file is not None and dataset_file.is_file():
            task_ids = [
                line.strip().split()[0]
                for line in dataset_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            from appworld import load_task_ids as sdk_load_task_ids

            task_ids = sdk_load_task_ids(split)
    return task_ids[:limit]


def _normalize_supervisor(raw: Any) -> dict[str, str] | None:
    if raw is None:
        return None
    fields = ("first_name", "last_name", "email", "phone_number")
    if isinstance(raw, Mapping):
        supervisor = {k: str(raw[k]) for k in fields if raw.get(k) is not None}
    else:
        supervisor = {
            k: str(getattr(raw, k))
            for k in fields
            if getattr(raw, k, None) is not None
        }
    return supervisor or None


def _normalize_date(raw: Any) -> str | None:
    if raw is None:
        return None
    if hasattr(raw, "isoformat"):
        try:
            return str(raw.isoformat(timespec="seconds"))
        except TypeError:
            return str(raw.isoformat())
    text = str(raw).strip()
    return text or None


def _normalize_app_descriptions(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw if raw.strip() else None
    if isinstance(raw, Mapping):
        if not raw:
            return None
        return json.dumps(
            [{"name": str(k), "description": str(v)} for k, v in raw.items()],
            indent=1,
        )
    if isinstance(raw, Sequence):
        items = list(raw)
        return json.dumps(items, indent=1) if items else None
    return None


def _extract_prompt_context(data: Mapping[str, Any]) -> dict[str, Any]:
    context: dict[str, Any] = {}
    supervisor = _normalize_supervisor(data.get("supervisor"))
    if supervisor is not None:
        context["supervisor"] = supervisor
    date = _normalize_date(data.get("date") or data.get("datetime"))
    if date is not None:
        context["date"] = date
    app_descriptions = _normalize_app_descriptions(data.get("app_descriptions"))
    if app_descriptions is not None:
        context["app_descriptions"] = app_descriptions
    return context


def _extract_task_object_context(task: Any) -> dict[str, Any]:
    if task is None:
        return {}
    return _extract_prompt_context(
        {
            "supervisor": getattr(task, "supervisor", None),
            "datetime": getattr(task, "datetime", None),
            "app_descriptions": getattr(task, "app_descriptions", None),
        }
    )


def load_task_prompt_context(
    task_id: str,
    appworld_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load LOOP prompt metadata (supervisor, date, app_descriptions) offline."""
    root = appworld_root or os.getenv("APPWORLD_ROOT")
    if not root:
        return {}
    specs_path = Path(root) / "data" / "tasks" / task_id / "specs.json"
    if not specs_path.is_file():
        return {}
    try:
        specs = json.loads(specs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(specs, Mapping):
        return {}
    return _extract_prompt_context(specs)

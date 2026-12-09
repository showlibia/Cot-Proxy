"""Dependency-optional experiment tracking for Stage 1 SFT."""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

_logger = logging.getLogger(__name__)

SUPPORTED_SFT_LOGGERS: tuple[str, ...] = ("console", "jsonl", "swanlab", "wandb")
DEFAULT_SFT_LOGGERS: tuple[str, ...] = ("console", "jsonl", "swanlab")
DEFAULT_PROJECT_NAME: str = "cot-proxy-appworld"


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def parse_logger_backends(backends: str | Sequence[str]) -> list[str]:
    """Normalize and validate Stage 1 SFT logger backend names."""
    raw_items: Sequence[Any]
    if isinstance(backends, str):
        raw_items = backends.split(",")
    else:
        raw_items = backends

    parsed: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        name = str(item).strip().lower()
        if not name:
            continue
        if name not in SUPPORTED_SFT_LOGGERS:
            supported = ", ".join(SUPPORTED_SFT_LOGGERS)
            raise ValueError(
                f"Unsupported SFT logger backend {name!r}; expected one of: {supported}"
            )
        if name not in seen:
            seen.add(name)
            parsed.append(name)
    return parsed


@dataclass(frozen=True)
class TrackingOptions:
    """Resolved Stage 1 tracking settings after environment overrides."""

    backends: list[str]
    project_name: str
    experiment_name: str | None
    swanlab_mode: str | None


def resolve_tracking_options(
    *,
    logger: str | Sequence[str] = DEFAULT_SFT_LOGGERS,
    project_name: str = DEFAULT_PROJECT_NAME,
    experiment_name: str | None = None,
    swanlab_mode: str | None = None,
    format_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> TrackingOptions:
    """Resolve tracking configuration with environment variable overrides."""
    environ = os.environ if env is None else env

    env_logger = environ.get("SFT_LOGGER")
    if env_logger is not None and env_logger.strip():
        resolved_backends = parse_logger_backends(env_logger)
    else:
        resolved_backends = parse_logger_backends(logger)

    env_project = (environ.get("PROJECT_NAME") or "").strip() or (
        environ.get("SWANLAB_PROJ_NAME") or ""
    ).strip()
    resolved_project = env_project or project_name or DEFAULT_PROJECT_NAME

    env_experiment = (environ.get("EXPERIMENT_NAME") or "").strip()
    default_experiment = f"sft-{format_mode.replace('_', '-')}" if format_mode else None
    resolved_experiment = env_experiment or experiment_name or default_experiment

    env_swanlab_mode = (environ.get("SWANLAB_MODE") or "").strip()
    cfg_swanlab_mode = (
        swanlab_mode.strip()
        if isinstance(swanlab_mode, str) and swanlab_mode.strip()
        else None
    )
    resolved_swanlab_mode = env_swanlab_mode or cfg_swanlab_mode

    return TrackingOptions(
        backends=resolved_backends,
        project_name=resolved_project,
        experiment_name=resolved_experiment,
        swanlab_mode=resolved_swanlab_mode,
    )


def _to_plain_data(value: Any) -> Any:
    """Convert Pydantic/OmegaConf/Path objects into JSON-serializable primitives."""
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _to_plain_data(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(k): _to_plain_data(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple, set)):
        return [_to_plain_data(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "__iter__") and not isinstance(value, (bytes, bytearray)):
        try:
            return [_to_plain_data(v) for v in value]
        except TypeError:
            pass
    if hasattr(value, "__dict__"):
        return {
            str(k): _to_plain_data(v)
            for k, v in vars(value).items()
            if not k.startswith("_")
        }
    return str(value)


def _unwrap_scalar(value: Any) -> Any:
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _sanitize_jsonl_value(value: Any) -> Any:
    value = _unwrap_scalar(value)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return str(value)


def _sanitize_remote_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, raw_value in metrics.items():
        value = _unwrap_scalar(raw_value)
        if isinstance(value, bool):
            payload[key] = int(value)
        elif isinstance(value, int):
            payload[key] = value
        elif isinstance(value, float):
            if math.isfinite(value):
                payload[key] = value
    return payload


def _format_metric_value(value: Any) -> str:
    value = _unwrap_scalar(value)
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value != 0.0 and abs(value) < 1e-3:
            return f"{value:.2e}"
        return f"{value:.4f}"
    return str(value)


def _format_console_line(step: int, metrics: Mapping[str, Any]) -> str:
    parts = [f"{key}={_format_metric_value(val)}" for key, val in metrics.items()]
    body = " ".join(parts)
    return f"[sft step={int(step)}] {body}" if body else f"[sft step={int(step)}]"


class ExperimentTracker:
    """Multi-backend rank-0 experiment tracker for Stage 1 SFT."""

    def __init__(
        self,
        backends: str | Sequence[str] = DEFAULT_SFT_LOGGERS,
        *,
        checkpoint_dir: str | Path | None = None,
        project_name: str = DEFAULT_PROJECT_NAME,
        experiment_name: str | None = None,
        swanlab_mode: str | None = None,
        config: Mapping[str, Any] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._env = os.environ if env is None else env
        requested = parse_logger_backends(backends)

        self.project_name = project_name or DEFAULT_PROJECT_NAME
        self.experiment_name = experiment_name
        env_swanlab_mode = (self._env.get("SWANLAB_MODE") or "").strip()
        cfg_swanlab_mode = (
            swanlab_mode.strip()
            if isinstance(swanlab_mode, str) and swanlab_mode.strip()
            else None
        )
        self.swanlab_mode = env_swanlab_mode or cfg_swanlab_mode
        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir is not None else None
        )
        self.metrics_path: Path | None = None
        self.active_backends: list[str] = []

        self._jsonl_file: TextIO | None = None
        self._swanlab: Any = None
        self._wandb: Any = None
        self._finished = False

        plain_config = _to_plain_data(config) if config is not None else None

        try:
            for backend in requested:
                if backend == "console":
                    self.active_backends.append("console")
                elif backend == "jsonl":
                    self._init_jsonl()
                elif backend == "swanlab":
                    self._init_swanlab(plain_config)
                elif backend == "wandb":
                    self._init_wandb(plain_config)
        except Exception:
            self.finish()
            raise

    def _init_jsonl(self) -> None:
        if self.checkpoint_dir is None:
            raise ValueError("jsonl logger backend requires checkpoint_dir")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.checkpoint_dir / "metrics.jsonl"
        self._jsonl_file = self.metrics_path.open("a", encoding="utf-8", newline="\n")
        self.active_backends.append("jsonl")

    def _init_swanlab(self, plain_config: Any) -> None:
        try:
            swanlab_mod = importlib.import_module("swanlab")
        except ImportError as exc:
            if _is_truthy(self._env.get("SWANLAB_REQUIRED")):
                raise ImportError(
                    "SwanLab logger backend requested with SWANLAB_REQUIRED=1, "
                    "but 'swanlab' is not installed. Install it with `pip install swanlab`."
                ) from exc
            message = (
                "SwanLab logger backend requested, but 'swanlab' is not installed; "
                "continuing with remaining backends. Set SWANLAB_REQUIRED=1 to fail instead."
            )
            warnings.warn(message, RuntimeWarning, stacklevel=3)
            _logger.warning(message)
            return

        init_kwargs: dict[str, Any] = {"project": self.project_name}
        if self.experiment_name:
            init_kwargs["experiment_name"] = self.experiment_name
        if plain_config is not None:
            init_kwargs["config"] = plain_config
        if self.swanlab_mode:
            init_kwargs["mode"] = self.swanlab_mode

        swanlab_mod.init(**init_kwargs)
        self._swanlab = swanlab_mod
        self.active_backends.append("swanlab")

    def _init_wandb(self, plain_config: Any) -> None:
        try:
            wandb_mod = importlib.import_module("wandb")
        except ImportError as exc:
            if _is_truthy(self._env.get("WANDB_REQUIRED")):
                raise ImportError(
                    "W&B logger backend requested with WANDB_REQUIRED=1, "
                    "but 'wandb' is not installed. Install it with `pip install wandb`."
                ) from exc
            message = (
                "W&B logger backend requested, but 'wandb' is not installed; "
                "continuing with remaining backends."
            )
            warnings.warn(message, RuntimeWarning, stacklevel=3)
            _logger.warning(message)
            return

        init_kwargs: dict[str, Any] = {"project": self.project_name}
        if self.experiment_name:
            init_kwargs["name"] = self.experiment_name
        if plain_config is not None:
            init_kwargs["config"] = plain_config
        env_wandb_mode = (self._env.get("WANDB_MODE") or "").strip()
        if env_wandb_mode:
            init_kwargs["mode"] = env_wandb_mode

        wandb_mod.init(**init_kwargs)
        self._wandb = wandb_mod
        self.active_backends.append("wandb")

    def log(self, metrics: Mapping[str, Any], step: int) -> None:
        """Record step metrics across all active tracking backends."""
        if self._finished:
            return

        step_int = int(step)
        if "console" in self.active_backends:
            print(_format_console_line(step_int, metrics), flush=True)

        if self._jsonl_file is not None:
            record: dict[str, Any] = {
                "step": step_int,
                "timestamp": time.time(),
            }
            for key, value in metrics.items():
                record[key] = _sanitize_jsonl_value(value)
            self._jsonl_file.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            )
            self._jsonl_file.flush()

        if self._swanlab is not None or self._wandb is not None:
            remote_payload = _sanitize_remote_metrics(metrics)
            if remote_payload:
                if self._swanlab is not None:
                    self._swanlab.log(remote_payload, step=step_int)
                if self._wandb is not None:
                    self._wandb.log(remote_payload, step=step_int)

    def finish(self) -> None:
        """Flush and close all active backends; safe to call in a finally block."""
        if self._finished:
            return
        self._finished = True

        if self._jsonl_file is not None:
            try:
                self._jsonl_file.flush()
                self._jsonl_file.close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                _logger.warning("Failed to close metrics.jsonl cleanly: %s", exc)
            finally:
                self._jsonl_file = None

        if self._swanlab is not None:
            try:
                self._swanlab.finish()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                _logger.warning("swanlab.finish() raised an error: %s", exc)
            finally:
                self._swanlab = None

        if self._wandb is not None:
            try:
                self._wandb.finish()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                _logger.warning("wandb.finish() raised an error: %s", exc)
            finally:
                self._wandb = None

    def __enter__(self) -> ExperimentTracker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.finish()


def build_sft_tracker(
    config: Any,
    *,
    checkpoint_dir: str | Path,
    env: Mapping[str, str] | None = None,
) -> ExperimentTracker:
    """Create an ExperimentTracker from a CoTProxySFTConfig or OmegaConf node."""
    options = resolve_tracking_options(
        logger=getattr(config, "logger", DEFAULT_SFT_LOGGERS),
        project_name=getattr(config, "project_name", DEFAULT_PROJECT_NAME),
        experiment_name=getattr(config, "experiment_name", None),
        swanlab_mode=getattr(config, "swanlab_mode", None),
        format_mode=getattr(config, "format_mode", None),
        env=env,
    )
    plain_config = _to_plain_data(config)
    return ExperimentTracker(
        options.backends,
        checkpoint_dir=checkpoint_dir,
        project_name=options.project_name,
        experiment_name=options.experiment_name,
        swanlab_mode=options.swanlab_mode,
        config=plain_config if isinstance(plain_config, Mapping) else None,
        env=env,
    )

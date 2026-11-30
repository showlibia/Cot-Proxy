"""Build benchmark commands and parse their JSON results."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_BENCHMARKS = ("aime25", "ifeval", "mmlu_pro")


def _benchmark_name(name: str) -> str:
    key = name.lower().replace("-", "_").replace(" ", "")
    return "mmlu_pro" if key == "leaderboard_mmlu_pro" else key


@dataclass(frozen=True)
class SingleTurnConfig:
    model: str
    output_path: str | Path = "outputs/single_turn"
    benchmarks: tuple[str, ...] = _BENCHMARKS
    batch_size: int = 1
    limit: int | None = None
    api_url: str | None = None
    lm_eval_backend: str = "hf"
    apply_chat_template: bool = True
    generation_config: dict[str, Any] = field(default_factory=dict)
    dataset_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = tuple(_benchmark_name(name) for name in self.benchmarks)
        if not names or any(name not in _BENCHMARKS for name in names):
            raise ValueError(f"Choose benchmarks from {_BENCHMARKS}")
        if self.batch_size < 1 or (self.limit is not None and self.limit < 1):
            raise ValueError("Batch size and benchmark limit must be positive")
        object.__setattr__(self, "benchmarks", names)


def build_evalscope_command(config: SingleTurnConfig) -> list[str]:
    """Build an EvalScope CLI argument list for a checkpoint or API endpoint."""
    command = [
        "evalscope",
        "eval",
        "--model",
        config.model,
        "--datasets",
        *config.benchmarks,
        "--work-dir",
        str(config.output_path),
        "--eval-batch-size",
        str(config.batch_size),
    ]
    if config.api_url:
        command.extend(["--eval-type", "openai_api", "--api-url", config.api_url])
    if config.limit is not None:
        command.extend(["--limit", str(config.limit)])
    if config.generation_config:
        command.extend(["--generation-config", json.dumps(config.generation_config)])
    if config.dataset_args:
        command.extend(["--dataset-args", json.dumps(config.dataset_args)])
    return command + list(config.extra_args)


def build_lm_eval_command(config: SingleTurnConfig) -> list[str]:
    """Build an lm-eval CLI argument list using the native benchmark tasks."""
    backend = config.lm_eval_backend
    model_args = f"pretrained={config.model}"
    if config.api_url:
        backend = "local-completions"
        base_url = config.api_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url += "/completions"
        model_args = f"model={config.model},base_url={base_url}"
    command = [
        "lm-eval",
        "run",
        "--model",
        backend,
        "--model_args",
        model_args,
        "--tasks",
        ",".join(config.benchmarks),
        "--output_path",
        str(config.output_path),
        "--batch_size",
        str(config.batch_size),
    ]
    if config.apply_chat_template:
        command.append("--apply_chat_template")
    if config.limit is not None:
        command.extend(["--limit", str(config.limit)])
    if config.generation_config:
        options = dict(config.generation_config)
        if "max_tokens" in options:
            options.setdefault("max_gen_toks", options.pop("max_tokens"))
        command.extend(
            ["--gen_kwargs", *(f"{key}={value!r}" for key, value in options.items())]
        )
    return command + list(config.extra_args)


def _is_score(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _evalscope_metric_name(metric: Mapping[str, Any]) -> str | None:
    identity = metric.get("identity")
    if identity:
        dimensions = ",".join(
            f"{key}={json.dumps(value, ensure_ascii=False)}"
            for key, value in sorted(identity.get("dimensions", {}).items())
        )
        suffix = f"[{dimensions}]" if dimensions else ""
        return f"{identity['name']}:{identity['aggregation']}{suffix}"
    return metric.get("name")


def parse_single_turn_results(
    source: str | Path | Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """Read an lm-eval result or EvalScope report with scores in native units."""
    if isinstance(source, Mapping):
        payload = source
    else:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    if "results" in payload:
        # lm-eval metric names include their filter after a comma.
        return {
            _benchmark_name(name): {
                key: float(value)
                for key, value in metrics.items()
                if _is_score(value) and "_stderr" not in key
            }
            for name, metrics in (
                payload.get("groups", {}) | payload["results"]
            ).items()
        }
    name = payload.get("dataset_name")
    if not name:
        raise ValueError("Expected an EvalScope report or an lm-eval results object")
    scores = {}
    if _is_score(payload.get("score")):
        scores["score"] = float(payload["score"])
    for metric in payload.get("metrics", []):
        key = _evalscope_metric_name(metric)
        if key and _is_score(metric.get("score")):
            scores[key] = float(metric["score"])
    return {_benchmark_name(name): scores}

"""Sample source-balanced replay prompts and generate initial-student responses."""

import hashlib
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import Any

from ..schemas import ReplayRecord, load_yaml_config, write_jsonl
from .formatting import render_replay_prompt, split_thinking_prefill

_IM_END = "<|im_end|>"


@dataclass(frozen=True)
class ReplaySourceConfig:
    name: str
    dataset: str | None = None
    split: str = "train"
    prompt_field: str = "prompt"
    weight: float = 0.5
    filters: dict[str, Any] = field(default_factory=dict)


def _default_sources() -> tuple[ReplaySourceConfig, ...]:
    return (
        ReplaySourceConfig(
            "OpenR1-Math", "open-r1/OpenR1-Math-220k", prompt_field="problem"
        ),
        ReplaySourceConfig(
            "OpenAssistant",
            "OpenAssistant/oasst1",
            prompt_field="text",
            filters={"role": "prompter", "lang": "en", "parent_id": None},
        ),
    )


@dataclass(frozen=True)
class ReplaySamplingConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 16384


@dataclass(frozen=True)
class ReplayGeneration:
    text: str
    finish_reason: str | None = None


@dataclass(frozen=True)
class OODReplayConfig:
    model: str = "Qwen/Qwen3-4B-Thinking-2507"
    sources: Sequence[ReplaySourceConfig] = field(default_factory=_default_sources)
    train_samples: int = 1000
    holdout_drift_samples: int = 100
    seed: int = 42
    train_jsonl_path: str | Path = "data/replay/train.jsonl"
    holdout_jsonl_path: str | Path = "data/replay/holdout.jsonl"
    sampling: ReplaySamplingConfig = field(default_factory=ReplaySamplingConfig)
    require_closed_think: bool = True
    require_stop_finish: bool = True
    oversample_factor: float = 1.5

    @property
    def top_k(self) -> int:
        return self.sampling.top_k

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OODReplayConfig":
        data = dict(load_yaml_config(path))
        if "sources" in data:
            data["sources"] = tuple(
                ReplaySourceConfig(**source) for source in data["sources"]
            )
        top_level_top_k = data.pop("top_k", None)
        sampling_data = dict(data.get("sampling", {}))
        if top_level_top_k is not None and "top_k" not in sampling_data:
            sampling_data["top_k"] = top_level_top_k
        if "sampling" in data or top_level_top_k is not None:
            data["sampling"] = ReplaySamplingConfig(**sampling_data)
        return cls(**data)


ReplayGenerator = Callable[[list[str]], Sequence[str | ReplayGeneration]]
SourceLoader = Callable[[ReplaySourceConfig], Iterable[Mapping[str, Any] | str]]


def _load_source(source: ReplaySourceConfig) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset

    if not source.dataset:
        raise ValueError(f"Missing dataset for replay source {source.name!r}")
    return load_dataset(source.dataset, split=source.split, streaming=True)


def _generate_responses(
    config: OODReplayConfig, prompts: list[str]
) -> list[ReplayGeneration]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=config.model, seed=config.seed)
    tokenizer = llm.get_tokenizer()
    rendered_prompts = [render_replay_prompt(tokenizer, prompt) for prompt in prompts]
    prompt_inputs = [
        {"prompt_token_ids": tokenizer.encode(prompt, add_special_tokens=False)}
        for prompt in rendered_prompts
    ]
    sampling = SamplingParams(
        temperature=config.sampling.temperature,
        top_p=config.sampling.top_p,
        top_k=config.top_k,
        max_tokens=config.sampling.max_tokens,
        skip_special_tokens=False,
    )
    results = llm.generate(prompt_inputs, sampling)
    responses: list[ReplayGeneration] = []
    for rendered, result in zip(rendered_prompts, results, strict=True):
        _, prefill = split_thinking_prefill(rendered)
        output = result.outputs[0]
        response = output.text
        finish_reason = getattr(output, "finish_reason", None)
        if prefill and not response.lstrip().startswith("<think>"):
            response = prefill + response
        if finish_reason == "stop" and not response.endswith(_IM_END):
            response = response + _IM_END
        responses.append(ReplayGeneration(text=response, finish_reason=finish_reason))
    return responses


def _allocate(total: int, weights: Sequence[float]) -> list[int]:
    total_weight = sum(weights)
    exact = [total * weight / total_weight for weight in weights]
    counts = [int(value) for value in exact]
    ranked = sorted(
        range(len(weights)), key=lambda idx: exact[idx] - counts[idx], reverse=True
    )
    for idx in ranked[: total - sum(counts)]:
        counts[idx] += 1
    return counts


def _sample_prompts(
    source: ReplaySourceConfig,
    rows: Iterable[Mapping[str, Any] | str],
    count: int,
    rng: random.Random,
    selected: set[str],
    *,
    max_count: int | None = None,
) -> list[tuple[str, str]]:
    """Reservoir-sample unique prompt digests without storing unselected text."""
    target = max(count, max_count if max_count is not None else count)
    prompts: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in rows:
        if isinstance(row, str):
            value = row
        else:
            if any(
                row.get(key) != expected for key, expected in source.filters.items()
            ):
                continue
            value = row.get(source.prompt_field)
        if not isinstance(value, str) or not (prompt := value.strip()):
            continue
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if digest in selected or digest in seen:
            continue
        seen.add(digest)
        if len(prompts) < target:
            prompts.append((digest, prompt))
        elif (idx := rng.randrange(len(seen))) < target:
            prompts[idx] = (digest, prompt)
    if len(prompts) < count:
        raise ValueError(
            f"Replay source {source.name!r} has {len(prompts)} eligible prompts, needs {count}"
        )
    rng.shuffle(prompts)
    selected.update(digest for digest, _ in prompts)
    return prompts


def _unpack_generation(item: Any) -> tuple[Any, str | None]:
    if isinstance(item, ReplayGeneration):
        return item.text, item.finish_reason
    if isinstance(item, str):
        return item, None
    if isinstance(item, Mapping):
        return item.get("text"), item.get("finish_reason")
    if hasattr(item, "text"):
        return item.text, getattr(item, "finish_reason", None)
    return item, None


def build_ood_replay(
    config: OODReplayConfig | str | Path,
    *,
    generator: ReplayGenerator | None = None,
    source_loader: SourceLoader | None = None,
) -> dict[str, Any]:
    """Write deterministic train and holdout replay JSONL and report source counts.

    An injected source loader can yield rows or prefiltered strings. The
    optional generator receives the sampled candidate prompts in a single
    ordered batch and may return either raw strings or ``ReplayGeneration``
    instances carrying ``finish_reason``.
    """
    if isinstance(config, (str, Path)):
        config = OODReplayConfig.from_yaml(config)
    if min(config.train_samples, config.holdout_drift_samples) < 0:
        raise ValueError("Replay sample counts must be nonnegative")
    if config.oversample_factor < 1.0:
        raise ValueError("oversample_factor must be at least 1.0")
    train_path, holdout_path = (
        Path(config.train_jsonl_path),
        Path(config.holdout_jsonl_path),
    )
    if train_path.resolve() == holdout_path.resolve():
        raise ValueError("Train and holdout outputs must be distinct")
    sources = config.sources
    weights = [source.weight for source in sources]
    names = {source.name for source in sources}
    if (
        len(names) != len(sources)
        or not weights
        or min(weights) < 0
        or sum(weights) <= 0
    ):
        raise ValueError(
            "Replay sources need unique names and nonnegative weights with positive total"
        )
    load_source = source_loader or _load_source
    rng = random.Random(config.seed)
    train_counts = _allocate(config.train_samples, weights)
    holdout_counts = _allocate(config.holdout_drift_samples, weights)
    selected: set[str] = set()
    filtering_enabled = config.require_closed_think or config.require_stop_finish
    candidates: list[tuple[str, str, str]] = []
    source_targets: dict[str, tuple[int, int]] = {}
    for source, train_count, holdout_count in zip(
        sources, train_counts, holdout_counts, strict=True
    ):
        needed = train_count + holdout_count
        source_targets[source.name] = (train_count, holdout_count)
        if needed:
            target = (
                max(needed, ceil(needed * config.oversample_factor))
                if filtering_enabled
                else needed
            )
            examples = _sample_prompts(
                source, load_source(source), needed, rng, selected, max_count=target
            )
            candidates.extend(
                (source.name, digest, prompt) for digest, prompt in examples
            )

    prompts = [prompt for _, _, prompt in candidates]
    responses = (
        (
            generator(prompts)
            if generator is not None
            else _generate_responses(config, prompts)
        )
        if prompts
        else []
    )
    if len(responses) != len(candidates):
        raise ValueError(
            "Replay generation must return one response per candidate prompt"
        )

    accepted_by_source: dict[str, list[tuple[str, str, str]]] = {
        source.name: [] for source in sources
    }
    rejected_blank = rejected_non_stop = rejected_unclosed_think = 0
    for (source_name, digest, prompt), raw_response in zip(
        candidates, responses, strict=True
    ):
        text, finish_reason = _unpack_generation(raw_response)
        if not isinstance(text, str) or not text.strip():
            rejected_blank += 1
            continue
        if (
            config.require_stop_finish
            and finish_reason is not None
            and finish_reason != "stop"
        ):
            rejected_non_stop += 1
            continue
        if config.require_closed_think and "</think>" not in text:
            rejected_unclosed_think += 1
            continue
        train_count, holdout_count = source_targets[source_name]
        if len(accepted_by_source[source_name]) < train_count + holdout_count:
            accepted_by_source[source_name].append((digest, prompt, text))

    for source in sources:
        train_count, holdout_count = source_targets[source.name]
        needed = train_count + holdout_count
        got = len(accepted_by_source[source.name])
        if got < needed:
            raise ValueError(
                f"Replay source {source.name!r} yielded {got}/{needed} valid responses "
                f"(rejected: blank={rejected_blank}, non_stop={rejected_non_stop}, "
                f"unclosed_think={rejected_unclosed_think})"
            )

    by_split: dict[str, list[ReplayRecord]] = {"train": [], "holdout": []}
    for source in sources:
        train_count, holdout_count = source_targets[source.name]
        accepted = accepted_by_source[source.name]
        for digest, prompt, text in accepted[:train_count]:
            by_split["train"].append(
                ReplayRecord(
                    sample_id=f"ood-{digest}",
                    source=source.name,
                    prompt=prompt,
                    response=text,
                    model_name=config.model,
                    split="train",
                )
            )
        for digest, prompt, text in accepted[train_count : train_count + holdout_count]:
            by_split["holdout"].append(
                ReplayRecord(
                    sample_id=f"ood-{digest}",
                    source=source.name,
                    prompt=prompt,
                    response=text,
                    model_name=config.model,
                    split="holdout",
                )
            )
    for records in by_split.values():
        rng.shuffle(records)

    write_jsonl(train_path, by_split["train"])
    write_jsonl(holdout_path, by_split["holdout"])
    return {
        "train_samples": len(by_split["train"]),
        "holdout_drift_samples": len(by_split["holdout"]),
        "candidates_generated": len(candidates),
        "rejected_blank": rejected_blank,
        "rejected_non_stop": rejected_non_stop,
        "rejected_unclosed_think": rejected_unclosed_think,
        "source_counts": {
            split: dict(Counter(record.source for record in records))
            for split, records in by_split.items()
        },
    }

"""Sample source-balanced replay prompts and generate initial-student responses."""

import hashlib
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..schemas import ReplayRecord, load_yaml_config, write_jsonl
from .formatting import render_replay_prompt, split_thinking_prefill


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
    max_tokens: int = 4096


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

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OODReplayConfig":
        data = load_yaml_config(path)
        if "sources" in data:
            data["sources"] = tuple(
                ReplaySourceConfig(**source) for source in data["sources"]
            )
        if "sampling" in data:
            data["sampling"] = ReplaySamplingConfig(**data["sampling"])
        return cls(**data)


ReplayGenerator = Callable[[list[str]], Sequence[str]]
SourceLoader = Callable[[ReplaySourceConfig], Iterable[Mapping[str, Any] | str]]


def _load_source(source: ReplaySourceConfig) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset

    if not source.dataset:
        raise ValueError(f"Missing dataset for replay source {source.name!r}")
    return load_dataset(source.dataset, split=source.split, streaming=True)


def _generate_responses(config: OODReplayConfig, prompts: list[str]) -> list[str]:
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
        max_tokens=config.sampling.max_tokens,
        skip_special_tokens=False,
    )
    results = llm.generate(prompt_inputs, sampling)
    responses = []
    for rendered, result in zip(rendered_prompts, results, strict=True):
        _, prefill = split_thinking_prefill(rendered)
        response = result.outputs[0].text
        if prefill and not response.lstrip().startswith("<think>"):
            response = prefill + response
        responses.append(response)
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
) -> list[tuple[str, str]]:
    """Reservoir-sample unique prompt digests without storing unselected text."""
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
        if len(prompts) < count:
            prompts.append((digest, prompt))
        elif (idx := rng.randrange(len(seen))) < count:
            prompts[idx] = (digest, prompt)
    if len(prompts) < count:
        raise ValueError(
            f"Replay source {source.name!r} has {len(prompts)} eligible prompts, needs {count}"
        )
    rng.shuffle(prompts)
    selected.update(digest for digest, _ in prompts)
    return prompts


def build_ood_replay(
    config: OODReplayConfig | str | Path,
    *,
    generator: ReplayGenerator | None = None,
    source_loader: SourceLoader | None = None,
) -> dict[str, Any]:
    """Write deterministic train and holdout replay JSONL and report source counts.

    An injected source loader can yield rows or prefiltered strings. The
    optional generator receives the sampled prompts in a single ordered batch.
    """
    if isinstance(config, (str, Path)):
        config = OODReplayConfig.from_yaml(config)
    if min(config.train_samples, config.holdout_drift_samples) < 0:
        raise ValueError("Replay sample counts must be nonnegative")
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
    splits: dict[str, list[tuple[str, str, str]]] = {"train": [], "holdout": []}
    for source, train_count, holdout_count in zip(
        sources, train_counts, holdout_counts, strict=True
    ):
        count = train_count + holdout_count
        if count:
            examples = _sample_prompts(
                source, load_source(source), count, rng, selected
            )
            splits["train"].extend(
                (source.name, digest, prompt)
                for digest, prompt in examples[:train_count]
            )
            splits["holdout"].extend(
                (source.name, digest, prompt)
                for digest, prompt in examples[train_count:]
            )
    for examples in splits.values():
        rng.shuffle(examples)
    entries = [
        (split, source, digest, prompt)
        for split, examples in splits.items()
        for source, digest, prompt in examples
    ]
    prompts = [prompt for _, _, _, prompt in entries]
    responses = (
        (
            generator(prompts)
            if generator is not None
            else _generate_responses(config, prompts)
        )
        if prompts
        else []
    )
    if len(responses) != len(entries) or any(
        not isinstance(response, str) or not response.strip() for response in responses
    ):
        raise ValueError(
            "Replay generation must return one nonblank response per prompt"
        )

    by_split: dict[str, list[ReplayRecord]] = {"train": [], "holdout": []}
    for (split, source, digest, prompt), response in zip(
        entries, responses, strict=True
    ):
        by_split[split].append(
            ReplayRecord(
                sample_id=f"ood-{digest}",
                source=source,
                prompt=prompt,
                response=response,
                model_name=config.model,
                split=split,
            )
        )
    write_jsonl(train_path, by_split["train"])
    write_jsonl(holdout_path, by_split["holdout"])
    return {
        "train_samples": len(by_split["train"]),
        "holdout_drift_samples": len(by_split["holdout"]),
        "source_counts": {
            split: dict(Counter(record.source for record in records))
            for split, records in by_split.items()
        },
    }

"""Formatted teacher and replay data for fixed-composition SFT updates."""

from collections.abc import Iterable, Iterator, Sequence
from math import ceil
from pathlib import Path
from typing import Literal, TypedDict

import torch
from torch.utils.data import Dataset, Sampler
from torch.nn.utils.rnn import pad_sequence

from cot_proxy.schemas import FormattedSample, read_jsonl


class SampleItem(TypedDict):
    sample_type: Literal["teacher", "replay"]
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]


SampleSource = str | Path | Iterable[FormattedSample]


def _read_samples(source: SampleSource, sample_type: str) -> list[FormattedSample]:
    samples = (
        [FormattedSample.model_validate(record) for record in read_jsonl(source)]
        if isinstance(source, (str, Path))
        else list(source)
    )
    for sample in samples:
        if sample.sample_type != sample_type:
            raise ValueError(f"{sample.sample_id}: expected {sample_type} sample")
        if (
            not len(sample.input_ids)
            == len(sample.labels)
            == len(sample.attention_mask)
        ):
            raise ValueError(f"{sample.sample_id}: token fields have different lengths")
    return samples


class MixedReplayDataset(Dataset[SampleItem]):
    """Index the teacher pool followed by the replay pool."""

    def __init__(
        self, teacher_samples: SampleSource, replay_samples: SampleSource = ()
    ) -> None:
        teacher = _read_samples(teacher_samples, "teacher")
        replay = _read_samples(replay_samples, "replay")
        self.samples = teacher + replay
        self.teacher_indices = range(len(teacher))
        self.replay_indices = range(len(teacher), len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> SampleItem:
        sample = self.samples[index]
        return {
            "sample_type": sample.sample_type,
            "input_ids": sample.input_ids,
            "labels": sample.labels,
            "attention_mask": sample.attention_mask,
        }


class MixedRatioBatchSampler(Sampler[list[int]]):
    """Cover each enabled pool per epoch, cycling to fill the final update."""

    def __init__(
        self,
        dataset: MixedReplayDataset,
        teacher_per_step: int = 17,
        replay_per_step: int = 3,
        seed: int = 42,
    ) -> None:
        self.pools = (dataset.teacher_indices, dataset.replay_indices)
        self.counts = (teacher_per_step, replay_per_step)
        if min(self.counts) < 0 or sum(self.counts) == 0:
            raise ValueError("sample counts must be nonnegative with a positive sum")
        for pool, count in zip(self.pools, self.counts, strict=True):
            if count and not pool:
                raise ValueError(
                    "each enabled sample pool must contain at least one sample"
                )
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return max(
            ceil(len(pool) / count)
            for pool, count in zip(self.pools, self.counts, strict=True)
            if count
        )

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)

        def cycle_pool(pool: range) -> Iterator[int]:
            while True:
                for index in torch.randperm(len(pool), generator=generator).tolist():
                    yield pool[index]

        streams = [cycle_pool(pool) for pool in self.pools]
        for _ in range(len(self)):
            batch = [
                next(stream)
                for stream, count in zip(streams, self.counts, strict=True)
                for _ in range(count)
            ]
            yield [
                batch[index]
                for index in torch.randperm(len(batch), generator=generator)
            ]


class CoTProxyDataCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, samples: Sequence[SampleItem]) -> dict:
        sample_types = [sample["sample_type"] for sample in samples]
        batch = {
            field: pad_sequence(
                [
                    torch.as_tensor(sample[field], dtype=torch.long)
                    for sample in samples
                ],
                batch_first=True,
                padding_value=padding,
            )
            for field, padding in (
                ("input_ids", self.pad_token_id),
                ("labels", -100),
                ("attention_mask", 0),
            )
        }
        batch["is_replay"] = torch.tensor(
            [sample_type == "replay" for sample_type in sample_types], dtype=torch.bool
        )
        batch["sample_types"] = sample_types
        return batch

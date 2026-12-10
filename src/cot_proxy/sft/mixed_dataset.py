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
    """Cover each enabled pool deterministically with fixed per-step ratios.

    With ``epoch_anchor="teacher"`` (matching CoT-Proxy Table 8), each epoch
    completes one without-replacement pass over the teacher pool (cycling only
    to fill the final update) while advancing a continuous strided
    without-replacement stream over the replay pool across epochs. On AppWorld
    (270 teacher trajectories, 17 teacher + 3 replay per update, 8 epochs),
    this yields ``ceil(270 / 17) * 8 = 16 * 8 = 128`` updates, matching Table 8.
    """

    def __init__(
        self,
        dataset: MixedReplayDataset,
        teacher_per_step: int = 17,
        replay_per_step: int = 3,
        seed: int = 42,
        epoch_anchor: Literal["max", "teacher"] = "max",
    ) -> None:
        self.pools = (dataset.teacher_indices, dataset.replay_indices)
        self.counts = (teacher_per_step, replay_per_step)
        if min(self.counts) < 0 or sum(self.counts) == 0:
            raise ValueError("sample counts must be nonnegative with a positive sum")
        if epoch_anchor not in ("max", "teacher"):
            raise ValueError("epoch_anchor must be 'max' or 'teacher'")
        for pool, count in zip(self.pools, self.counts, strict=True):
            if count and not pool:
                raise ValueError(
                    "each enabled sample pool must contain at least one sample"
                )
        self.seed = seed
        self.epoch_anchor = epoch_anchor
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        if self.epoch_anchor == "teacher" and self.counts[0] > 0:
            return ceil(len(self.pools[0]) / self.counts[0])
        return max(
            ceil(len(pool) / count)
            for pool, count in zip(self.pools, self.counts, strict=True)
            if count
        )

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        steps = len(self)

        def cycle_pool(pool: range) -> Iterator[int]:
            while True:
                for index in torch.randperm(len(pool), generator=generator).tolist():
                    yield pool[index]

        def strided_pool(pool: range, count: int) -> Iterator[int]:
            total_draws = steps * count
            if not total_draws:
                return
            pool_size = len(pool)
            start = self.epoch * total_draws
            end = start + total_draws
            first_cycle = start // pool_size
            last_cycle = (end - 1) // pool_size
            for cycle in range(first_cycle, last_cycle + 1):
                cycle_generator = torch.Generator().manual_seed(self.seed + cycle)
                perm = torch.randperm(pool_size, generator=cycle_generator).tolist()
                lo = start - cycle * pool_size if cycle == first_cycle else 0
                hi = end - cycle * pool_size if cycle == last_cycle else pool_size
                for index in perm[lo:hi]:
                    yield pool[index]

        if self.epoch_anchor == "teacher" and self.counts[0] > 0:
            streams = [
                cycle_pool(self.pools[0]),
                strided_pool(self.pools[1], self.counts[1]),
            ]
        else:
            streams = [cycle_pool(pool) for pool in self.pools]
        for _ in range(steps):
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

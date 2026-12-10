import json
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cot_proxy.schemas import FormattedSample, write_jsonl
from cot_proxy.sft.losses import (
    chunked_forward_kl,
    compute_cot_proxy_loss,
    compute_reference_logits_with_disabled_adapter,
)
from cot_proxy.sft.merge_lora import merge_lora_checkpoint
from cot_proxy.sft.mixed_dataset import (
    CoTProxyDataCollator,
    MixedRatioBatchSampler,
    MixedReplayDataset,
)
from cot_proxy.sft.verl_sft_trainer import (
    CoTProxyFSDPSFTTrainer,
    CoTProxySFTConfig,
    _RankBatchSampler,
)


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 512])
def test_chunked_forward_kl_matches_direct_and_pytorch(chunk_size):
    generator = torch.Generator().manual_seed(7)
    student = torch.randn(3, 13, 23, generator=generator).bfloat16().requires_grad_()
    reference = torch.randn(3, 13, 23, generator=generator).bfloat16().requires_grad_()
    mask = torch.rand(3, 13, generator=generator) > 0.4

    student_logp = student.float().log_softmax(-1)
    reference_logp = reference.detach().float().log_softmax(-1)
    direct = (
        (reference_logp.exp() * (reference_logp - student_logp)).sum(-1)[mask].mean()
    )
    expected = F.kl_div(
        student_logp[mask], reference_logp.exp()[mask], reduction="batchmean"
    )
    actual = chunked_forward_kl(student, reference, mask, chunk_size)
    torch.testing.assert_close(actual, direct)
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, student)[0]
    expected_grad = torch.autograd.grad(direct, student)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert reference.grad is None


def test_chunked_kl_does_not_save_float32_vocab_activations():
    student = torch.randn(2, 17, 19, dtype=torch.bfloat16).requires_grad_()
    reference = torch.randn_like(student)
    mask = torch.ones(2, 17, dtype=torch.bool)

    def pack(tensor):
        assert tensor.dtype != torch.float32 or tensor.ndim < 2
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = chunked_forward_kl(student, reference, mask, chunk_size=3)
        loss.backward()
    assert student.grad is not None


def test_eq1_causal_shift_token_counts_and_masked_gradients():
    generator = torch.Generator().manual_seed(19)
    student = torch.randn(4, 10, 13, generator=generator, requires_grad=True)
    reference = torch.randn(4, 10, 13, generator=generator)
    # Positions 1:5 in each teacher row represent the masked empty think block.
    labels = torch.tensor(
        [
            [0, -100, -100, -100, -100, 4, 5, 6, -100, 7],
            [0, -100, -100, -100, -100, 3, -100, -100, -100, -100],
            [0, -100, 7, 3, 8, 2, -100, -100, 7, -100],
            [0, -100, -100, -100, -100, -100, -100, -100, 1, -100],
        ]
    )
    replay = torch.tensor([False, False, True, True])
    shifted = student[:, :-1]
    targets = labels[:, 1:]
    valid = targets != -100
    teacher_mask = valid & ~replay[:, None]
    replay_mask = valid & replay[:, None]
    expected_ce = F.cross_entropy(shifted[teacher_mask], targets[teacher_mask])
    expected_kl = F.kl_div(
        shifted[replay_mask].log_softmax(-1),
        reference[:, :-1][replay_mask].softmax(-1),
        reduction="batchmean",
    )
    result = compute_cot_proxy_loss(
        student, reference, labels, replay, kl_chunk_size=3, kl_loss_weight=0.75
    )
    assert (result.teacher_tokens, result.replay_tokens) == (5, 6)
    torch.testing.assert_close(result.teacher_ce_loss, expected_ce)
    torch.testing.assert_close(result.replay_kl_loss, expected_kl)
    torch.testing.assert_close(result.total_loss, expected_ce + 0.75 * expected_kl)

    accumulated = [
        compute_cot_proxy_loss(
            student[row : row + 1],
            reference[row : row + 1],
            labels[row : row + 1],
            replay[row : row + 1],
            normalization=(5, 6),
            kl_loss_weight=0.75,
            kl_chunk_size=3,
        ).total_loss
        for row in range(len(labels))
    ]
    full_grad = torch.autograd.grad(result.total_loss, student)[0]
    accumulated_grad = torch.autograd.grad(sum(accumulated), student)[0]
    torch.testing.assert_close(full_grad, accumulated_grad)
    assert full_grad[:, :-1][targets == -100].count_nonzero() == 0
    assert full_grad[:, -1].count_nonzero() == 0
    assert (full_grad[:, :-1][targets != -100].abs().sum(dim=-1) > 0).all()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("label", [-100, 2])
def test_single_pool_and_empty_supervision(replay, label):
    student = torch.randn(2, 3, 5, requires_grad=True)
    labels = torch.full((2, 3), label)
    reference = torch.randn_like(student) if replay and label != -100 else None
    result = compute_cot_proxy_loss(
        student, reference, labels, torch.full((2,), replay)
    )
    count = 4 if label != -100 else 0
    assert result.teacher_tokens == (0 if replay else count)
    assert result.replay_tokens == (count if replay else 0)
    if replay or not count:
        assert result.teacher_ce_loss.item() == 0
    if not replay or not count:
        assert result.replay_kl_loss.item() == 0
    result.total_loss.backward()
    if not count:
        assert result.total_loss.item() == 0
        assert student.grad.count_nonzero() == 0


class TinyAdapterModel(nn.Module):
    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(70)
        self.register_buffer("base", torch.randn(9, 9, generator=generator))
        self.adapter = nn.Embedding(9, 9)
        self.active_adapter = "distilled"
        self.adapters_enabled = True
        self.forward_modes = []

    @contextmanager
    def disable_adapter(self):
        enabled = self.adapters_enabled
        self.adapters_enabled = False
        try:
            yield
        finally:
            self.adapters_enabled = enabled

    def forward(self, input_ids, attention_mask=None):
        self.forward_modes.append(
            (self.adapters_enabled, self.training, torch.is_grad_enabled())
        )
        logits = self.base[input_ids]
        if self.adapters_enabled:
            logits = logits + self.adapter(input_ids)
        return SimpleNamespace(logits=logits)


def test_reference_logits_and_cpu_trainer_step():
    model = TinyAdapterModel().train()
    model.adapter.eval()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4], [-100, 6, 7, -100]]),
        "is_replay": torch.tensor([False, True]),
    }
    p_init_logits = model.base[batch["input_ids"]]
    ref_logits = compute_reference_logits_with_disabled_adapter(
        model, batch["input_ids"], batch["attention_mask"]
    )
    assert torch.equal(ref_logits, p_init_logits)
    assert model.training and not model.adapter.training
    assert model.active_adapter == "distilled" and model.adapters_enabled
    assert model.forward_modes == [(False, False, False)]

    result = CoTProxyFSDPSFTTrainer.compute_step_loss(
        model, batch, kl_chunk_size=1, kl_loss_weight=0.5
    )
    student_logits = p_init_logits + model.adapter(batch["input_ids"])
    expected = compute_cot_proxy_loss(
        student_logits,
        p_init_logits,
        batch["labels"],
        batch["is_replay"],
        kl_loss_weight=0.5,
    )
    assert model.forward_modes[-2:] == [(False, False, False), (True, True, True)]
    assert (result.teacher_tokens, result.replay_tokens) == (2, 2)
    torch.testing.assert_close(result.total_loss, expected.total_loss)
    result.total_loss.backward()
    assert model.adapter.weight.grad is not None
    assert model.adapter.weight.grad.abs().sum() > 0


def test_separate_reference_fallback():
    student = nn.Module()
    reference = TinyAdapterModel()
    reference.adapters_enabled = False
    input_ids = torch.tensor([[1, 4, 5]])
    result = compute_reference_logits_with_disabled_adapter(
        student, input_ids, ref_model=reference
    )
    assert torch.equal(result, reference.base[input_ids])
    assert reference.training
    assert reference.forward_modes == [(False, False, False)]


def test_optimizer_step_uses_whole_step_token_counts(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: None)
    dataset = MixedReplayDataset(
        [_sample(0, "teacher", 5), _sample(1, "teacher", 2)],
        [_sample(0, "replay", 3)],
    )
    batch = CoTProxyDataCollator(pad_token_id=0)([dataset[i] for i in range(3)])
    trainer = CoTProxyFSDPSFTTrainer.__new__(CoTProxyFSDPSFTTrainer)
    trainer.config = SimpleNamespace(
        cot_proxy=CoTProxySFTConfig(
            fsdp={"strategy": "fsdp"}, max_grad_norm=100.0, kl_chunk_size=3
        )
    )
    trainer.device_name = "cpu"
    model = trainer.fsdp_model = TinyAdapterModel()
    expected_model = deepcopy(model)
    model.clip_grad_norm_ = lambda max_norm: nn.utils.clip_grad_norm_(
        model.parameters(), max_norm
    )
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lambda step: 1.0
    )

    expected_optimizer = torch.optim.SGD(expected_model.parameters(), lr=0.1)
    expected = trainer.compute_step_loss(expected_model, batch)
    expected.total_loss.backward()
    expected_optimizer.step()

    metrics = trainer.training_step(batch)
    torch.testing.assert_close(model.adapter.weight, expected_model.adapter.weight)
    assert metrics["loss"] == pytest.approx(expected.total_loss.item())
    assert metrics["teacher_ce"] == pytest.approx(expected.teacher_ce_loss.item())
    assert metrics["replay_kl"] == pytest.approx(expected.replay_kl_loss.item())


def _sample(index, kind, length=3):
    ids = list(range(1, length + 1))
    return FormattedSample(
        sample_id=f"{kind}-{index}",
        sample_type=kind,
        input_ids=ids,
        labels=[-100, *ids[1:]],
        attention_mask=[1] * length,
    )


def test_sampler_ratio_coverage_and_epoch_determinism(tmp_path):
    teacher = [_sample(index, "teacher") for index in range(43)]
    replay = [_sample(index, "replay") for index in range(4)]
    teacher_path = tmp_path / "teacher.jsonl"
    write_jsonl(teacher_path, teacher)
    dataset = MixedReplayDataset(teacher_path, replay)
    sampler = MixedRatioBatchSampler(dataset, seed=29)
    other = MixedRatioBatchSampler(dataset, seed=29)
    first = list(sampler)
    assert len(sampler) == len(first) == 3
    assert first == list(other) == list(sampler)
    for epoch in range(4):
        sampler.set_epoch(epoch)
        other.set_epoch(epoch)
        batches = list(sampler)
        assert batches == list(other)
        if epoch:
            assert batches != first
        for batch in batches:
            assert Counter(dataset[index]["sample_type"] for index in batch) == {
                "teacher": 17,
                "replay": 3,
            }
        assert set(index for batch in batches for index in batch) == set(range(47))


def test_sampler_epoch_anchor_teacher_length_ratio_and_distinct_replay():
    dataset = MixedReplayDataset(
        [_sample(index, "teacher") for index in range(252)],
        [_sample(index, "replay") for index in range(1000)],
    )
    max_sampler = MixedRatioBatchSampler(dataset, seed=42)
    assert len(max_sampler) == 334

    sampler = MixedRatioBatchSampler(dataset, seed=42, epoch_anchor="teacher")
    other = MixedRatioBatchSampler(dataset, seed=42, epoch_anchor="teacher")
    assert len(sampler) == 15

    replay_draws = []
    for epoch in range(8):
        sampler.set_epoch(epoch)
        other.set_epoch(epoch)
        batches = list(sampler)
        assert len(batches) == 15
        assert batches == list(other)
        epoch_teacher = set()
        for batch in batches:
            assert Counter(dataset[index]["sample_type"] for index in batch) == {
                "teacher": 17,
                "replay": 3,
            }
            for index in batch:
                if dataset[index]["sample_type"] == "teacher":
                    epoch_teacher.add(index)
                else:
                    replay_draws.append(index)
        assert epoch_teacher == set(range(252))

    assert len(replay_draws) == 8 * 15 * 3 == 360
    assert len(set(replay_draws)) == 360


def test_sampler_epoch_anchor_teacher_wraps_replay_pool_cleanly():
    dataset = MixedReplayDataset(
        [_sample(index, "teacher") for index in range(34)],
        [_sample(index, "replay") for index in range(10)],
    )
    sampler = MixedRatioBatchSampler(
        dataset, teacher_per_step=17, replay_per_step=3, seed=7, epoch_anchor="teacher"
    )
    assert len(sampler) == 2

    replay_draws = []
    for epoch in range(4):
        sampler.set_epoch(epoch)
        for batch in sampler:
            replay_draws.extend(
                index for index in batch if dataset[index]["sample_type"] == "replay"
            )

    assert len(replay_draws) == 24
    assert len(set(replay_draws[:9])) == 9
    assert set(replay_draws[:12]) == set(range(34, 44))
    counts = Counter(replay_draws)
    assert set(counts) == set(range(34, 44))
    assert sorted(counts.values()) == [2] * 6 + [3] * 4


def test_sampler_epoch_anchor_teacher_replay_only_fallback():
    dataset = MixedReplayDataset((), [_sample(index, "replay") for index in range(7)])
    sampler = MixedRatioBatchSampler(
        dataset, teacher_per_step=0, replay_per_step=3, seed=7, epoch_anchor="teacher"
    )
    assert len(sampler) == 3
    batches = list(sampler)
    assert len(batches) == 3
    assert set(index for batch in batches for index in batch) == set(range(7))


def test_rank_partition_preserves_global_ratio_for_eight_gpus():
    dataset = MixedReplayDataset(
        [_sample(index, "teacher") for index in range(22)],
        [_sample(index, "replay") for index in range(5)],
    )
    sampler = MixedRatioBatchSampler(dataset)
    dummy = len(dataset)
    partitions = [_RankBatchSampler(sampler, rank, 8, dummy) for rank in range(8)]
    for global_batch, *local_batches in zip(sampler, *partitions, strict=True):
        assert all(len(batch) == 3 for batch in local_batches)
        indices = [
            index for batch in local_batches for index in batch if index != dummy
        ]
        assert Counter(indices) == Counter(global_batch)


def test_collator_pads_all_fields_and_keeps_sample_alignment():
    dataset = MixedReplayDataset([_sample(0, "teacher", 4)], [_sample(0, "replay", 2)])
    batch = CoTProxyDataCollator(pad_token_id=99)([dataset[1], dataset[0]])
    assert batch["sample_types"] == ["replay", "teacher"]
    assert batch["is_replay"].dtype == torch.bool
    assert batch["is_replay"].tolist() == [True, False]
    assert batch["input_ids"].tolist() == [[1, 2, 99, 99], [1, 2, 3, 4]]
    assert batch["labels"].tolist() == [[-100, 2, -100, -100], [-100, 2, 3, 4]]
    assert batch["attention_mask"].tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]


@pytest.mark.parametrize("mode", ["cot_proxy", "action_only"])
def test_sft_yaml_config(mode):
    root = Path(__file__).resolve().parents[1]
    config = CoTProxySFTConfig.from_yaml(root / "configs" / f"sft_{mode}.yaml")
    assert config.format_mode == mode
    assert config.epochs == 8
    assert config.epoch_anchor == "teacher"
    assert config.max_length == 32768
    assert config.lr_scheduler_type == "constant_with_warmup"
    assert config.warmup_steps == 2
    assert config.save_adapter_every_epoch is True
    assert config.fsdp.strategy == "fsdp2"
    assert (config.teacher_per_step, config.replay_per_step) == (17, 3)


def test_sampler_appworld_270_trajectories_8_epochs_matches_table8_128_updates():
    dataset = MixedReplayDataset(
        [_sample(index, "teacher") for index in range(270)],
        [_sample(index, "replay") for index in range(1000)],
    )
    sampler = MixedRatioBatchSampler(
        dataset, teacher_per_step=17, replay_per_step=3, seed=42, epoch_anchor="teacher"
    )
    assert len(sampler) == 16
    total_updates = 0
    replay_draws = []
    for epoch in range(8):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        total_updates += len(batches)
        for batch in batches:
            replay_draws.extend(
                idx for idx in batch if dataset[idx]["sample_type"] == "replay"
            )
    assert total_updates == 128
    assert len(replay_draws) == 128 * 3 == 384
    assert len(set(replay_draws)) == 384


@pytest.mark.parametrize("safe_serialization", [True, False])
def test_merge_lora_with_injected_loader(tmp_path, safe_serialization):
    class Stub:
        def merge_and_unload(self):
            self.merged = True
            return self

        def save_pretrained(self, path, safe_serialization):
            assert self.merged
            (path / "config.json").write_text("{}", encoding="utf-8")
            name = "model.safetensors" if safe_serialization else "pytorch_model.bin"
            (path / name).write_bytes(b"weights")

    class Tokenizer:
        def save_pretrained(self, path):
            (path / "tokenizer.json").write_text("{}", encoding="utf-8")

    def load(base_model, adapter, dtype):
        assert (base_model, adapter, dtype) == ("student", "stage1/adapter", "bfloat16")
        return Stub(), Tokenizer()

    export = merge_lora_checkpoint(
        "student",
        "stage1/adapter",
        tmp_path,
        loader=load,
        safe_serialization=safe_serialization,
    )
    assert export == tmp_path
    metadata = json.loads(
        (export / "cot_proxy_merge_meta.json").read_text(encoding="utf-8")
    )
    assert metadata["adapter_path"] == "stage1/adapter"
    assert metadata["safe_serialization"] is safe_serialization

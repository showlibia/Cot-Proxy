"""Train CoT-Proxy adapters with veRL FSDP.

Launch with torchrun --nproc-per-node=N -m cot_proxy.sft.verl_sft_trainer CONFIG.
Both data paths must contain formatted samples.
"""

import argparse
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from math import ceil, isfinite
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist
from pydantic import BaseModel, Field, field_validator
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, Sampler

from cot_proxy.schemas import load_yaml_config

from .losses import (
    LossBreakdown,
    _forward_logits,
    compute_cot_proxy_loss,
    compute_reference_logits_with_disabled_adapter,
)
from .mixed_dataset import (
    CoTProxyDataCollator,
    MixedRatioBatchSampler,
    MixedReplayDataset,
)
from .tracking import (
    build_sft_tracker,
    parse_logger_backends,
    resolve_tracking_options,
)

_VERL_IMPORT_ERROR = None
try:
    from verl.trainer.fsdp_sft_trainer import FSDPSFTTrainer
except (ImportError, OSError, RuntimeError) as exc:
    _VERL_IMPORT_ERROR = exc

    class FSDPSFTTrainer:
        """Allow CPU-only access to compute_step_loss."""


class FSDPConfig(BaseModel):
    strategy: Literal["fsdp", "fsdp2"] = "fsdp2"
    model_dtype: Literal["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"] = (
        "bf16"
    )
    fsdp_size: int = -1
    param_offload: bool = False
    optimizer_offload: bool = False


class CoTProxySFTConfig(BaseModel):
    model: str = "Qwen/Qwen3-4B-Thinking-2507"
    format_mode: Literal["cot_proxy", "action_only", "summary_as_cot"] = "cot_proxy"
    epochs: int = Field(default=8, gt=0)
    epoch_anchor: Literal["teacher", "max"] = "teacher"
    max_length: int = Field(default=32768, gt=1)
    lora_rank: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_target_modules: str | list[str] = "all-linear"
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    replay_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    teacher_per_step: int = Field(default=17, ge=0)
    replay_per_step: int = Field(default=3, ge=0)
    kl_chunk_size: int = Field(default=512, gt=0)
    kl_loss_weight: float = Field(default=1.0, ge=0.0)
    learning_rate: float = Field(default=0.00003, gt=0.0)
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = Field(default=1e-8, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    lr_scheduler_type: Literal["constant_with_warmup", "cosine"] = (
        "constant_with_warmup"
    )
    warmup_steps: int | None = Field(default=2, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    seed: int = 42
    teacher_jsonl_path: Path = Path("data/teacher/appworld_train.jsonl")
    replay_jsonl_path: Path = Path("data/replay/train.jsonl")
    checkpoint_root: Path = Path("checkpoints/sft")
    save_adapter_every_epoch: bool = True
    logger: list[str] = Field(default_factory=lambda: ["console", "jsonl", "swanlab"])
    project_name: str = "cot-proxy-appworld"
    experiment_name: str | None = None
    swanlab_mode: str | None = None
    micro_batch_size_per_gpu: int = Field(default=1, gt=0)
    enable_gradient_checkpointing: bool = True
    use_remove_padding: bool = True
    fsdp: FSDPConfig = Field(default_factory=FSDPConfig)

    @field_validator("adam_betas")
    @classmethod
    def _validate_adam_betas(cls, value: tuple[float, float]) -> tuple[float, float]:
        beta1, beta2 = value
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("adam_betas must contain two floats in [0.0, 1.0)")
        return (float(beta1), float(beta2))

    @field_validator("logger")
    @classmethod
    def _validate_logger(cls, value: list[str]) -> list[str]:
        return parse_logger_backends(value)

    def with_env_overrides(
        self, env: Mapping[str, str] | None = None
    ) -> "CoTProxySFTConfig":
        options = resolve_tracking_options(
            logger=self.logger,
            project_name=self.project_name,
            experiment_name=self.experiment_name,
            swanlab_mode=self.swanlab_mode,
            format_mode=self.format_mode,
            env=env,
        )
        return self.model_copy(
            update={
                "logger": options.backends,
                "project_name": options.project_name,
                "experiment_name": options.experiment_name,
                "swanlab_mode": options.swanlab_mode,
            }
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CoTProxySFTConfig":
        return cls.model_validate(load_yaml_config(path))


class _RankBatchSampler(Sampler[list[int]]):
    def __init__(
        self, sampler: MixedRatioBatchSampler, rank: int, size: int, dummy: int
    ):
        self.sampler = sampler
        self.rank = rank
        self.size = size
        self.dummy = dummy
        self.local_size = ceil(sum(sampler.counts) / size)

    def set_epoch(self, epoch: int) -> None:
        self.sampler.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.sampler)

    def __iter__(self) -> Iterator[list[int]]:
        for batch in self.sampler:
            local = batch[self.rank :: self.size]
            yield local + [self.dummy] * (self.local_size - len(local))


def _supervised_counts(batch: Mapping[str, Tensor]) -> Tensor:
    valid = batch["labels"][:, 1:] != -100
    replay = batch["is_replay"][:, None]
    return torch.stack(((valid & ~replay).sum(), (valid & replay).sum()))


def _wrap_peft_lora(base_model: nn.Module, config: CoTProxySFTConfig) -> nn.Module:
    """Attach fp32 LoRA adapters onto a lower-precision base model (Table 8)."""
    from peft import LoraConfig, TaskType, get_peft_model

    model = get_peft_model(
        base_model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            target_modules=config.lora_target_modules,
            lora_dropout=config.lora_dropout,
            bias="none",
        ),
        autocast_adapter_dtype=True,
    )
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.dtype != torch.float32:
            parameter.data = parameter.data.to(torch.float32)
    return model


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    lr_scheduler_type: Literal["constant_with_warmup", "cosine"],
    warmup_steps: int | None,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    if lr_scheduler_type == "constant_with_warmup":
        num_warmup_steps = warmup_steps if warmup_steps is not None else 2

        # optimizer.step() runs before lr_scheduler.step(): step index 0 is
        # optimizer update 1, so warm up as (step + 1) / num_warmup_steps to
        # avoid wasting update 1 at lr=0.0.
        def _constant_with_warmup(step: int) -> float:
            if num_warmup_steps <= 0:
                return 1.0
            if step < num_warmup_steps:
                return float(step + 1) / float(num_warmup_steps)
            return 1.0

        return torch.optim.lr_scheduler.LambdaLR(optimizer, _constant_with_warmup)
    if lr_scheduler_type == "cosine":
        from verl.utils.torch_functional import get_cosine_schedule_with_warmup

        num_warmup_steps = (
            warmup_steps if warmup_steps is not None else int(0.1 * total_steps)
        )
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
        )
    raise ValueError(f"Unsupported lr_scheduler_type: {lr_scheduler_type!r}")


class CoTProxyFSDPSFTTrainer(FSDPSFTTrainer):
    """Replace veRL's CE step with globally token-normalized CE and replay KL."""

    @staticmethod
    def compute_step_loss(
        model: nn.Module,
        batch: Mapping[str, Tensor],
        kl_chunk_size: int = 512,
        kl_loss_weight: float = 1.0,
        *,
        ref_model: nn.Module | None = None,
        normalization: tuple[int, int] | None = None,
        reference_required: bool | None = None,
    ) -> LossBreakdown:
        input_ids, attention_mask = batch["input_ids"], batch.get("attention_mask")
        labels, is_replay = batch["labels"], batch["is_replay"].bool()
        if reference_required is None:
            reference_required = bool(
                ((labels[:, 1:] != -100) & is_replay[:, None]).any()
            )
        reference_logits = None
        if reference_required:
            reference_logits = compute_reference_logits_with_disabled_adapter(
                model, input_ids, attention_mask, ref_model=ref_model
            )
        return compute_cot_proxy_loss(
            _forward_logits(model, input_ids, attention_mask),
            reference_logits,
            labels,
            is_replay,
            kl_chunk_size=kl_chunk_size,
            kl_loss_weight=kl_loss_weight,
            normalization=normalization,
        )

    def _normalize_config_bsz(self):
        self.config.data.train_batch_size = ceil(
            self.config.data.train_batch_size / dist.get_world_size()
        )

    def _build_dataloader(self, train_dataset, val_dataset):
        from torchdata.stateful_dataloader import StatefulDataLoader

        config = self.config.cot_proxy
        sampler = MixedRatioBatchSampler(
            train_dataset,
            config.teacher_per_step,
            config.replay_per_step,
            config.seed,
            epoch_anchor=config.epoch_anchor,
        )
        self.train_sampler = _RankBatchSampler(
            sampler, dist.get_rank(), dist.get_world_size(), len(train_dataset)
        )
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("tokenizer must provide a pad or EOS token")
        # Even when the global batch is indivisible by world size, all ranks
        # perform the same number of FSDP forwards/backwards.
        dummy = {
            "sample_type": "teacher",
            "input_ids": [pad_id],
            "labels": [-100],
            "attention_mask": [1],
        }
        self.train_dataloader = StatefulDataLoader(
            ConcatDataset([train_dataset, [dummy]]),
            batch_sampler=self.train_sampler,
            collate_fn=CoTProxyDataCollator(pad_id),
            pin_memory=True,
        )

    def _build_model_optimizer(self):
        from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel
        from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
        from transformers import AutoConfig, AutoModelForCausalLM
        from verl.utils.fsdp_utils import (
            CPUOffloadPolicy,
            MixedPrecisionPolicy,
            apply_fsdp2,
            fsdp2_load_full_state_dict,
            get_fsdp_wrap_policy,
            get_init_weight_context_manager,
            init_fn,
        )
        from verl.utils.torch_dtypes import PrecisionType

        config = self.config.cot_proxy
        dtype = PrecisionType.to_dtype(config.fsdp.model_dtype)
        model_config = AutoConfig.from_pretrained(config.model)
        model_config.use_cache = False
        init_context = get_init_weight_context_manager(
            use_meta_tensor=not model_config.tie_word_embeddings, mesh=self.device_mesh
        )
        with init_context():
            base_model = AutoModelForCausalLM.from_pretrained(
                config.model,
                config=model_config,
                torch_dtype=dtype,
                attn_implementation="flash_attention_2"
                if dtype != torch.float32
                else "sdpa",
            )
            self.model = _wrap_peft_lora(base_model, config)
        if config.enable_gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        if config.fsdp.strategy == "fsdp2":
            from torch.distributed.fsdp import fully_shard

            offload = CPUOffloadPolicy() if config.fsdp.param_offload else None
            fsdp_kwargs = {
                "mesh": self.device_mesh,
                "mp_policy": MixedPrecisionPolicy(
                    param_dtype=dtype, reduce_dtype=torch.float32
                ),
                "reshard_after_forward": True,
            }
            if offload is not None:
                fsdp_kwargs["offload_policy"] = offload
            full_state = self.model.state_dict() if dist.get_rank() == 0 else {}
            # Shard fp32 LoRA leaves separately so FSDP2 does not cast fp32
            # adapter gradients down to the frozen bf16 base param_dtype.
            lora_fsdp_kwargs = {
                **fsdp_kwargs,
                "mp_policy": MixedPrecisionPolicy(
                    param_dtype=None, reduce_dtype=torch.float32
                ),
            }
            for module in self.model.modules():
                local_params = list(module.parameters(recurse=False))
                if local_params and all(
                    p.requires_grad and p.dtype == torch.float32
                    for p in local_params
                ):
                    fully_shard(module, **lora_fsdp_kwargs)
            apply_fsdp2(self.model, fsdp_kwargs, {})
            fsdp2_load_full_state_dict(
                self.model, full_state, self.device_mesh, offload
            )
            self.fsdp_model = self.model
        else:
            sharding = (
                ShardingStrategy.HYBRID_SHARD
                if self.device_mesh.ndim == 2
                else ShardingStrategy.FULL_SHARD
            )
            self.fsdp_model = FullyShardedDataParallel(
                self.model,
                device_mesh=self.device_mesh,
                device_id=torch.cuda.current_device(),
                auto_wrap_policy=get_fsdp_wrap_policy(self.model, is_lora=True),
                param_init_fn=init_fn,
                sharding_strategy=sharding,
                cpu_offload=CPUOffload(offload_params=config.fsdp.param_offload),
                mixed_precision=MixedPrecision(
                    param_dtype=dtype, reduce_dtype=torch.float32
                ),
                sync_module_states=True,
                use_orig_params=True,
            )
        self.optimizer = torch.optim.AdamW(
            (
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ),
            lr=config.learning_rate,
            betas=config.adam_betas,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )
        self.steps_per_epoch = len(self.train_dataloader)
        self.total_steps = self.steps_per_epoch * config.epochs
        self.lr_scheduler = _build_lr_scheduler(
            self.optimizer,
            lr_scheduler_type=config.lr_scheduler_type,
            warmup_steps=config.warmup_steps,
            total_steps=self.total_steps,
        )

    def _compute_loss_and_backward(
        self,
        batch,
        do_backward=True,
        *,
        normalization=None,
        reference_required=None,
        metrics=None,
    ):
        config = self.config.cot_proxy
        if normalization is None:
            counts = _supervised_counts(batch).to(self.device_name)
            dist.all_reduce(counts)
            normalization = tuple(counts.tolist())
            reference_required = bool(normalization[1])
        loss = self.compute_step_loss(
            self.fsdp_model,
            batch,
            config.kl_chunk_size,
            config.kl_loss_weight,
            normalization=normalization,
            reference_required=reference_required,
        )
        # FSDP averages gradients across ranks. Recover the global token sum.
        scaled_loss = loss.total_loss * dist.get_world_size()
        if do_backward:
            scaled_loss.backward()
        if metrics is not None:
            metrics.add_(
                torch.stack(
                    (loss.total_loss, loss.teacher_ce_loss, loss.replay_kl_loss)
                ).detach()
            )
        return scaled_loss

    def training_step(self, batch):
        config = self.config.cot_proxy
        self.fsdp_model.train()
        self.optimizer.zero_grad(set_to_none=True)
        size = config.micro_batch_size_per_gpu
        micro_batches = [
            {
                name: batch[name][start : start + size]
                for name in ("input_ids", "attention_mask", "labels", "is_replay")
            }
            for start in range(0, batch["input_ids"].size(0), size)
        ]
        global_counts = torch.stack(
            [_supervised_counts(micro) for micro in micro_batches]
        ).to(self.device_name)
        dist.all_reduce(global_counts)
        token_counts = global_counts.cpu()
        normalization = tuple(token_counts.sum(dim=0).tolist())
        active_steps = [
            i for i, counts in enumerate(token_counts.tolist()) if any(counts)
        ]
        loss_sum = torch.zeros(3, device=self.device_name)
        for index in active_steps:
            micro = micro_batches[index]
            if config.use_remove_padding:
                # Trim batch padding before moving each microbatch to the GPU.
                columns = micro["attention_mask"].any(dim=0).nonzero().flatten()
                length = int(columns[-1]) + 1 if columns.numel() else 1
                for name in ("input_ids", "attention_mask", "labels"):
                    micro[name] = micro[name][:, :length]
            needs_accumulation = (
                config.fsdp.strategy == "fsdp"
                and config.fsdp.param_offload
                and index != active_steps[-1]
            )
            context = self.fsdp_model.no_sync() if needs_accumulation else nullcontext()
            with context:
                self._compute_loss_and_backward(
                    {name: value.to(self.device_name) for name, value in micro.items()},
                    normalization=normalization,
                    reference_required=bool(token_counts[index, 1]),
                    metrics=loss_sum,
                )

        current_lr = (
            float(self.optimizer.param_groups[0]["lr"])
            if self.optimizer.param_groups
            else 0.0
        )
        grad_norm_value = 0.0
        step_skipped = 1
        if active_steps:
            if config.fsdp.strategy == "fsdp":
                grad_norm = self.fsdp_model.clip_grad_norm_(config.max_grad_norm)
            else:
                from verl.utils.fsdp_utils import fsdp2_clip_grad_norm_

                grad_norm = fsdp2_clip_grad_norm_(
                    self.fsdp_model.parameters(), config.max_grad_norm
                )
            grad_norm_value = (
                float(grad_norm.item())
                if isinstance(grad_norm, Tensor)
                else float(grad_norm)
            )
            if isfinite(grad_norm_value):
                self._optimizer_step()
                step_skipped = 0
            else:
                self.optimizer.zero_grad(set_to_none=True)
                step_skipped = 1
            self.lr_scheduler.step()
        dist.all_reduce(loss_sum)
        loss, teacher_ce, replay_kl = loss_sum.tolist()
        return {
            "loss": float(loss),
            "teacher_ce": float(teacher_ce),
            "replay_kl": float(replay_kl),
            "grad_norm": grad_norm_value,
            "lr": current_lr,
            "step_skipped": step_skipped,
        }

    def _optimizer_step(self):
        settings = self.config.cot_proxy.fsdp
        if not settings.optimizer_offload or settings.param_offload:
            self.optimizer.step()
            return

        for parameter, state in self.optimizer.state.items():
            for name, value in state.items():
                if name != "step" and isinstance(value, Tensor):
                    state[name] = value.to(parameter.device)
        try:
            self.optimizer.step()
        finally:
            for state in self.optimizer.state.values():
                for name, value in state.items():
                    if name != "step" and isinstance(value, Tensor):
                        state[name] = value.to("cpu")

    def _export_adapter(self, adapter_path: Path) -> Path:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        adapter_state = get_model_state_dict(
            self.fsdp_model,
            options=StateDictOptions(
                full_state_dict=True, cpu_offload=True, ignore_frozen_params=True
            ),
        )
        if dist.get_rank() == 0:
            self.model.save_pretrained(
                adapter_path, state_dict=adapter_state, save_embedding_layers=False
            )
            self.tokenizer.save_pretrained(adapter_path)
        dist.barrier()
        return adapter_path

    def fit(self) -> Path:
        from tqdm import tqdm

        rank = dist.get_rank()
        config = self.config.cot_proxy
        start_epoch = self.resume_global_step // self.steps_per_epoch
        global_step = int(self.resume_global_step)
        checkpoint_dir = Path(self.config.trainer.default_local_dir)
        tracker = (
            build_sft_tracker(config, checkpoint_dir=checkpoint_dir)
            if rank == 0
            else None
        )
        try:
            for epoch in range(start_epoch, config.epochs):
                self.train_sampler.set_epoch(epoch)
                progress = tqdm(
                    self.train_dataloader,
                    desc=f"Epoch {epoch + 1}/{config.epochs}",
                    disable=rank != 0,
                )
                for step_in_epoch, batch in enumerate(progress, start=1):
                    step_start = time.perf_counter()
                    metrics = self.training_step(batch)
                    step_time_s = time.perf_counter() - step_start
                    global_step += 1
                    if rank == 0:
                        progress.set_postfix(metrics)
                        if tracker is not None:
                            tracker.log(
                                {
                                    "train/loss": metrics["loss"],
                                    "train/teacher_ce": metrics["teacher_ce"],
                                    "train/replay_kl": metrics["replay_kl"],
                                    "train/grad_norm": metrics["grad_norm"],
                                    "train/lr": metrics["lr"],
                                    "train/epoch": epoch
                                    + step_in_epoch / max(self.steps_per_epoch, 1),
                                    "train/step_time_s": step_time_s,
                                    "train/step_skipped": metrics["step_skipped"],
                                },
                                step=global_step,
                            )
                self.save_checkpoint(step=(epoch + 1) * self.steps_per_epoch)
                if config.save_adapter_every_epoch:
                    self._export_adapter(checkpoint_dir / f"adapter_epoch_{epoch + 1}")

            adapter_path = checkpoint_dir / "adapter"
            self._export_adapter(adapter_path)
            return adapter_path
        finally:
            if tracker is not None:
                tracker.finish()


def run_sft_training(config_path: str | Path) -> Path:
    """Train with torchrun and return the exported PEFT adapter directory."""
    config = CoTProxySFTConfig.from_yaml(config_path).with_env_overrides()
    if _VERL_IMPORT_ERROR is not None:
        raise RuntimeError(
            "CoT-Proxy training requires veRL with verl.trainer.fsdp_sft_trainer "
            "(available in veRL v0.7.0) and its GPU dependencies"
        ) from _VERL_IMPORT_ERROR
    if not torch.cuda.is_available():
        raise RuntimeError("CoT-Proxy FSDP training requires CUDA")

    from omegaconf import OmegaConf
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoTokenizer

    dataset = MixedReplayDataset(
        config.teacher_jsonl_path if config.teacher_per_step else (),
        config.replay_jsonl_path if config.replay_per_step else (),
    )
    for sample in dataset.samples:
        if not 0 < len(sample.input_ids) <= config.max_length:
            raise ValueError(
                f"{sample.sample_id}: expected 1 to {config.max_length} tokens"
            )

    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    owns_process_group = not dist.is_initialized()
    if owns_process_group:
        dist.init_process_group("nccl")
    try:
        torch.manual_seed(config.seed)
        world_size = dist.get_world_size()
        shard_size = (
            world_size if config.fsdp.fsdp_size == -1 else config.fsdp.fsdp_size
        )
        if shard_size <= 0 or world_size % shard_size:
            raise ValueError("fsdp_size must be -1 or a positive divisor of world size")
        if shard_size < world_size:
            device_mesh = init_device_mesh(
                "cuda",
                (world_size // shard_size, shard_size),
                mesh_dim_names=("dp", "fsdp"),
            )
        else:
            device_mesh = init_device_mesh(
                "cuda", (world_size,), mesh_dim_names=("fsdp",)
            )

        verl_config = OmegaConf.create(
            {
                "cot_proxy": config.model_dump(mode="json"),
                "data": {
                    "chat_template": None,
                    "train_batch_size": config.teacher_per_step
                    + config.replay_per_step,
                },
                "model": {"lora_rank": config.lora_rank},
                "trainer": {
                    "device": "cuda",
                    "resume_mode": "auto",
                    "default_local_dir": str(
                        config.checkpoint_root / config.format_mode
                    ),
                    "max_ckpt_to_keep": 1,
                },
            }
        )
        tokenizer = AutoTokenizer.from_pretrained(config.model)
        trainer = CoTProxyFSDPSFTTrainer(
            verl_config, device_mesh, None, tokenizer, dataset, None
        )
        return trainer.fit()
    finally:
        if owns_process_group:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_path", type=Path)
    run_sft_training(parser.parse_args().config_path)

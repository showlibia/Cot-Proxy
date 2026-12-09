import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from cot_proxy.sft.tracking import (
    ExperimentTracker,
    build_sft_tracker,
    parse_logger_backends,
    resolve_tracking_options,
)
from cot_proxy.sft.verl_sft_trainer import CoTProxyFSDPSFTTrainer, CoTProxySFTConfig


def _make_fake_swanlab():
    events: dict[str, list] = {"init": [], "log": [], "finish": 0}
    module = ModuleType("swanlab")

    def init(**kwargs):
        events["init"].append(kwargs)
        return SimpleNamespace(**kwargs)

    def log(data, step=None):
        events["log"].append((step, dict(data)))

    def finish():
        events["finish"] += 1

    module.init = init  # type: ignore[attr-defined]
    module.log = log  # type: ignore[attr-defined]
    module.finish = finish  # type: ignore[attr-defined]
    return module, events


def _make_fake_wandb():
    events: dict[str, list] = {"init": [], "log": [], "finish": 0}
    module = ModuleType("wandb")

    def init(**kwargs):
        events["init"].append(kwargs)
        return SimpleNamespace(**kwargs)

    def log(data, step=None):
        events["log"].append((step, dict(data)))

    def finish():
        events["finish"] += 1

    module.init = init  # type: ignore[attr-defined]
    module.log = log  # type: ignore[attr-defined]
    module.finish = finish  # type: ignore[attr-defined]
    return module, events


def test_jsonl_metric_writing_and_non_finite_sanitization(tmp_path):
    tracker = ExperimentTracker(
        backends=["jsonl"],
        checkpoint_dir=tmp_path,
        project_name="cot-proxy-appworld",
        experiment_name="unit-jsonl",
    )
    assert tracker.active_backends == ["jsonl"]
    assert tracker.metrics_path == tmp_path / "metrics.jsonl"

    tracker.log(
        {
            "train/loss": 1.25,
            "train/teacher_ce": 1.0,
            "train/replay_kl": 0.25,
            "train/grad_norm": 0.42,
            "train/lr": 3e-5,
            "train/step_skipped": 0,
        },
        step=1,
    )
    tracker.log(
        {
            "train/loss": 2.5,
            "train/grad_norm": float("inf"),
            "train/lr": 3e-5,
            "train/step_skipped": 1,
        },
        step=2,
    )
    tracker.finish()
    tracker.finish()  # idempotent

    lines = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["step"] == 1
    assert isinstance(first["timestamp"], float)
    assert first["train/loss"] == pytest.approx(1.25)
    assert first["train/grad_norm"] == pytest.approx(0.42)
    assert first["train/step_skipped"] == 0

    assert second["step"] == 2
    assert second["train/grad_norm"] is None
    assert second["train/step_skipped"] == 1


def test_mocked_swanlab_init_log_finish(tmp_path, monkeypatch, capsys):
    fake_swanlab, events = _make_fake_swanlab()
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)
    monkeypatch.delenv("SWANLAB_MODE", raising=False)

    tracker = ExperimentTracker(
        backends=["console", "jsonl", "swanlab"],
        checkpoint_dir=tmp_path,
        project_name="cot-proxy-appworld",
        experiment_name="sft-cot-proxy",
        swanlab_mode="local",
        config={"epochs": 8, "checkpoint_root": tmp_path},
    )
    assert tracker.active_backends == ["console", "jsonl", "swanlab"]
    assert events["init"] == [
        {
            "project": "cot-proxy-appworld",
            "experiment_name": "sft-cot-proxy",
            "config": {"epochs": 8, "checkpoint_root": str(tmp_path)},
            "mode": "local",
        }
    ]

    tracker.log(
        {
            "train/loss": 0.75,
            "train/grad_norm": float("nan"),
            "train/step_skipped": 1,
        },
        step=3,
    )
    tracker.finish()
    tracker.finish()

    assert events["log"] == [(3, {"train/loss": 0.75, "train/step_skipped": 1})]
    assert events["finish"] == 1
    stdout = capsys.readouterr().out
    assert "[sft step=3]" in stdout
    assert "train/loss=0.7500" in stdout
    assert "train/grad_norm=nan" in stdout


def test_swanlab_missing_graceful_fallback_and_required_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "swanlab", None)
    monkeypatch.delenv("SWANLAB_REQUIRED", raising=False)

    with pytest.warns(RuntimeWarning, match="swanlab"):
        tracker = ExperimentTracker(
            backends=["jsonl", "swanlab"],
            checkpoint_dir=tmp_path,
        )
    assert tracker.active_backends == ["jsonl"]
    tracker.log({"train/loss": 0.5}, step=1)
    tracker.finish()
    records = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(records) == 1
    assert records[0]["train/loss"] == pytest.approx(0.5)

    monkeypatch.setenv("SWANLAB_REQUIRED", "1")
    with pytest.raises(ImportError, match="SWANLAB_REQUIRED=1"):
        ExperimentTracker(
            backends=["jsonl", "swanlab"],
            checkpoint_dir=tmp_path,
        )


def test_wandb_mocked_and_missing_fallback(tmp_path, monkeypatch):
    fake_wandb, events = _make_fake_wandb()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setenv("WANDB_MODE", "offline")

    tracker = ExperimentTracker(
        backends=["wandb"],
        project_name="cot-proxy-appworld",
        experiment_name="sft-wandb",
    )
    assert tracker.active_backends == ["wandb"]
    assert events["init"] == [
        {
            "project": "cot-proxy-appworld",
            "name": "sft-wandb",
            "mode": "offline",
        }
    ]
    tracker.log({"train/loss": 0.9}, step=1)
    tracker.finish()
    assert events["log"] == [(1, {"train/loss": 0.9})]
    assert events["finish"] == 1

    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.delenv("WANDB_REQUIRED", raising=False)
    with pytest.warns(RuntimeWarning, match="wandb"):
        fallback = ExperimentTracker(backends=["console", "wandb"])
    assert fallback.active_backends == ["console"]
    fallback.finish()


def test_env_var_overrides_and_validation(tmp_path, monkeypatch):
    fake_swanlab, events = _make_fake_swanlab()
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)

    cfg = CoTProxySFTConfig()
    env = {
        "SFT_LOGGER": "jsonl, swanlab",
        "SWANLAB_PROJ_NAME": "swan-proj",
        "EXPERIMENT_NAME": "custom-run",
        "SWANLAB_MODE": "offline",
    }
    overridden = cfg.with_env_overrides(env=env)
    assert overridden.logger == ["jsonl", "swanlab"]
    assert overridden.project_name == "swan-proj"
    assert overridden.experiment_name == "custom-run"
    assert overridden.swanlab_mode == "offline"

    # PROJECT_NAME takes precedence over SWANLAB_PROJ_NAME.
    opts = resolve_tracking_options(
        logger=cfg.logger,
        project_name=cfg.project_name,
        experiment_name=cfg.experiment_name,
        swanlab_mode=cfg.swanlab_mode,
        format_mode="action_only",
        env={"PROJECT_NAME": "main-proj", "SWANLAB_PROJ_NAME": "fallback-proj"},
    )
    assert opts.project_name == "main-proj"
    assert opts.experiment_name == "sft-action-only"

    tracker = build_sft_tracker(cfg, checkpoint_dir=tmp_path, env=env)
    assert tracker.active_backends == ["jsonl", "swanlab"]
    assert events["init"][0]["project"] == "swan-proj"
    assert events["init"][0]["experiment_name"] == "custom-run"
    assert events["init"][0]["mode"] == "offline"
    tracker.finish()

    with pytest.raises(ValueError, match="Unsupported SFT logger backend"):
        parse_logger_backends("console,unknown_backend")


@pytest.mark.parametrize(
    ("mode", "expected_experiment"),
    [("cot_proxy", "sft-cot-proxy"), ("action_only", "sft-action-only")],
)
def test_sft_config_yaml_loading_tracking_fields(mode, expected_experiment):
    root = Path(__file__).resolve().parents[1]
    config = CoTProxySFTConfig.from_yaml(root / "configs" / f"sft_{mode}.yaml")
    assert config.logger == ["console", "jsonl", "swanlab"]
    assert config.project_name == "cot-proxy-appworld"
    assert config.experiment_name == expected_experiment
    assert config.swanlab_mode is None


class _TinyLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 8)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.embed(input_ids))


def test_training_step_returns_grad_norm_lr_and_step_skipped(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: None)

    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "labels": torch.tensor([[-100, 2, 3]]),
        "is_replay": torch.tensor([False]),
    }

    trainer = CoTProxyFSDPSFTTrainer.__new__(CoTProxyFSDPSFTTrainer)
    trainer.config = SimpleNamespace(
        cot_proxy=CoTProxySFTConfig(fsdp={"strategy": "fsdp"}, max_grad_norm=10.0)
    )
    trainer.device_name = "cpu"
    model = trainer.fsdp_model = _TinyLinearModel()
    model.clip_grad_norm_ = lambda max_norm: nn.utils.clip_grad_norm_(
        model.parameters(), max_norm
    )
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lambda step: 0.5
    )

    metrics = trainer.training_step(batch)
    assert set(metrics) >= {
        "loss",
        "teacher_ce",
        "replay_kl",
        "grad_norm",
        "lr",
        "step_skipped",
    }
    assert math.isfinite(metrics["grad_norm"]) and metrics["grad_norm"] > 0.0
    assert metrics["lr"] == pytest.approx(0.025)
    assert metrics["step_skipped"] == 0

    # Non-finite gradient norm skips optimizer step and reports step_skipped=1.
    before = model.embed.weight.detach().clone()
    model.clip_grad_norm_ = lambda max_norm: torch.tensor(float("inf"))
    skipped = trainer.training_step(batch)
    assert math.isinf(skipped["grad_norm"])
    assert skipped["step_skipped"] == 1
    assert torch.equal(model.embed.weight, before)


def test_fit_logs_on_rank0_only_and_finishes_on_error(tmp_path, monkeypatch):
    fake_swanlab, events = _make_fake_swanlab()
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)
    monkeypatch.delenv("SFT_LOGGER", raising=False)
    monkeypatch.delenv("SWANLAB_MODE", raising=False)

    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    import torch.distributed.checkpoint.state_dict as sd_mod

    monkeypatch.setattr(sd_mod, "get_model_state_dict", lambda model, options: {})

    class _DummySampler:
        def set_epoch(self, epoch):
            self.epoch = epoch

    class _DummySaveable:
        def save_pretrained(self, path, **kwargs):
            Path(path).mkdir(parents=True, exist_ok=True)

    def _build_stub_trainer(
        ckpt_dir: Path, rank: int, *, fail_on_step: int | None = None
    ):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        trainer = CoTProxyFSDPSFTTrainer.__new__(CoTProxyFSDPSFTTrainer)
        trainer.config = SimpleNamespace(
            cot_proxy=CoTProxySFTConfig(
                epochs=1,
                logger=["jsonl", "swanlab"],
                project_name="cot-proxy-appworld",
                experiment_name="fit-test",
                swanlab_mode="local",
            ),
            trainer=SimpleNamespace(default_local_dir=str(ckpt_dir)),
        )
        trainer.resume_global_step = 0
        trainer.steps_per_epoch = 2
        trainer.train_sampler = _DummySampler()
        trainer.train_dataloader = ["batch-1", "batch-2"]
        trainer.fsdp_model = object()
        trainer.model = _DummySaveable()
        trainer.tokenizer = _DummySaveable()
        trainer.save_checkpoint = lambda step: None

        calls = 0

        def fake_step(batch):
            nonlocal calls
            calls += 1
            if fail_on_step == calls:
                raise RuntimeError("boom")
            return {
                "loss": 1.0 / calls,
                "teacher_ce": 0.8 / calls,
                "replay_kl": 0.2 / calls,
                "grad_norm": 0.5,
                "lr": 3e-5,
                "step_skipped": 0,
            }

        trainer.training_step = fake_step
        return trainer

    # Rank 1 must not initialize tracker or write metrics.jsonl.
    rank1_dir = tmp_path / "rank1"
    rank1_trainer = _build_stub_trainer(rank1_dir, rank=1)
    rank1_trainer.fit()
    assert not (rank1_dir / "metrics.jsonl").exists()
    assert events["init"] == []

    # Rank 0 logs every step and finishes cleanly.
    rank0_dir = tmp_path / "rank0"
    rank0_trainer = _build_stub_trainer(rank0_dir, rank=0)
    adapter_path = rank0_trainer.fit()
    assert adapter_path == rank0_dir / "adapter"
    assert len(events["init"]) == 1
    assert len(events["log"]) == 2
    assert events["finish"] == 1

    records = [
        json.loads(line)
        for line in (rank0_dir / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [r["step"] for r in records] == [1, 2]
    expected_keys = {
        "train/loss",
        "train/teacher_ce",
        "train/replay_kl",
        "train/grad_norm",
        "train/lr",
        "train/epoch",
        "train/step_time_s",
        "train/step_skipped",
    }
    assert expected_keys.issubset(records[0].keys())
    assert records[0]["train/epoch"] == pytest.approx(0.5)
    assert records[1]["train/epoch"] == pytest.approx(1.0)

    # Error mid-training still calls tracker.finish() via try ... finally.
    err_dir = tmp_path / "err"
    err_trainer = _build_stub_trainer(err_dir, rank=0, fail_on_step=2)
    with pytest.raises(RuntimeError, match="boom"):
        err_trainer.fit()
    assert events["finish"] == 2

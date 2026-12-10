import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from cot_proxy.data.formatting import SimpleWhitespaceTokenizer
from cot_proxy.data.ood_replay import (
    OODReplayConfig,
    ReplayGeneration,
    ReplaySamplingConfig,
    ReplaySourceConfig,
    _generate_responses,
    build_ood_replay,
)
from cot_proxy.schemas import read_jsonl


def test_ood_replay_yaml_config_matches_paper_defaults():
    root = Path(__file__).resolve().parents[1]
    config = OODReplayConfig.from_yaml(root / "configs" / "ood_replay.yaml")
    assert config.train_samples == 1000
    assert config.holdout_drift_samples == 100
    assert config.top_k == 20
    assert config.sampling.top_k == 20
    assert config.sampling.temperature == pytest.approx(0.6)
    assert config.sampling.top_p == pytest.approx(0.95)
    assert config.sampling.max_tokens == 16384
    assert config.require_closed_think is True
    assert config.require_stop_finish is True
    assert config.oversample_factor == pytest.approx(1.5)


def test_ood_replay_oversamples_and_filters_incomplete_generations(tmp_path):
    config = OODReplayConfig(
        sources=(
            ReplaySourceConfig("OpenR1-Math", prompt_field="problem", weight=0.5),
            ReplaySourceConfig("OpenAssistant", prompt_field="text", weight=0.5),
        ),
        train_samples=4,
        holdout_drift_samples=2,
        train_jsonl_path=tmp_path / "train.jsonl",
        holdout_jsonl_path=tmp_path / "holdout.jsonl",
        oversample_factor=2.0,
        require_closed_think=True,
        require_stop_finish=True,
    )

    def load(source):
        return (f"{source.name} prompt {idx}" for idx in range(20))

    seen_prompts: list[str] = []

    def generate(prompts):
        seen_prompts.extend(prompts)
        outputs: list[ReplayGeneration] = []
        for idx, prompt in enumerate(prompts):
            if idx % 4 == 0:
                # Truncated inside <think> without </think>.
                outputs.append(
                    ReplayGeneration(
                        text=f"<think>\nUnclosed reasoning for {prompt}",
                        finish_reason="stop",
                    )
                )
            elif idx % 4 == 2:
                # Closed </think> but hit length cap (finish_reason != stop).
                outputs.append(
                    ReplayGeneration(
                        text=f"<think>\nDone.\n</think>\n\nCut off {prompt}",
                        finish_reason="length",
                    )
                )
            else:
                outputs.append(
                    ReplayGeneration(
                        text=f"<think>\nComplete.\n</think>\n\nAnswer {prompt}<|im_end|>",
                        finish_reason="stop",
                    )
                )
        return outputs

    stats = build_ood_replay(config, generator=generate, source_loader=load)
    # 3 needed per source * 2.0 oversample = 6 candidates per source = 12 total.
    assert len(seen_prompts) == 12
    assert stats["candidates_generated"] == 12
    assert stats["train_samples"] == 4
    assert stats["holdout_drift_samples"] == 2
    assert stats["rejected_unclosed_think"] == 3
    assert stats["rejected_non_stop"] == 3
    assert stats["source_counts"] == {
        "train": {"OpenR1-Math": 2, "OpenAssistant": 2},
        "holdout": {"OpenR1-Math": 1, "OpenAssistant": 1},
    }
    rows = [
        *read_jsonl(config.train_jsonl_path),
        *read_jsonl(config.holdout_jsonl_path),
    ]
    assert len(rows) == 6
    assert all("</think>" in row["response"] for row in rows)
    assert all(row["response"].endswith("<|im_end|>") for row in rows)


def test_ood_replay_raises_when_too_few_valid_generations(tmp_path):
    config = OODReplayConfig(
        sources=(ReplaySourceConfig("OpenR1-Math", weight=1.0),),
        train_samples=3,
        holdout_drift_samples=1,
        train_jsonl_path=tmp_path / "train.jsonl",
        holdout_jsonl_path=tmp_path / "holdout.jsonl",
        oversample_factor=1.5,
    )

    def load(_source):
        return (f"prompt {idx}" for idx in range(10))

    def generate(prompts):
        return [
            f"<think>\nNever closes {p}" if idx < 4 else f"<think>\nOk.\n</think>\n\n{p}"
            for idx, p in enumerate(prompts)
        ]

    with pytest.raises(ValueError, match="unclosed_think=4"):
        build_ood_replay(config, generator=generate, source_loader=load)


def test_vllm_generate_responses_forwards_top_k_and_appends_im_end_on_stop(monkeypatch):
    captured: dict[str, object] = {}

    class _ThinkingTokenizer(SimpleWhitespaceTokenizer):
        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking
        ):
            return f"<|im_start|>user\n{messages[-1]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n"

    class _FakeLLM:
        def __init__(self, *, model, seed):
            captured["model"] = model
            captured["seed"] = seed
            self._tokenizer = _ThinkingTokenizer()

        def get_tokenizer(self):
            return self._tokenizer

        def generate(self, prompt_inputs, sampling):
            captured["prompt_inputs"] = prompt_inputs
            captured["sampling"] = sampling
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            text="Reasoning 1.\n</think>\n\nAns 1.",
                            finish_reason="stop",
                        )
                    ]
                ),
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            text="<think>\nReasoning 2.\n</think>\n\nAns 2.<|im_end|>",
                            finish_reason="stop",
                        )
                    ]
                ),
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            text="Truncated reasoning 3.",
                            finish_reason="length",
                        )
                    ]
                ),
            ]

    def _fake_sampling_params(**kwargs):
        return SimpleNamespace(**kwargs)

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = _fake_sampling_params  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    config = OODReplayConfig(
        model="Qwen/Qwen3-4B-Thinking-2507",
        seed=7,
        sampling=ReplaySamplingConfig(
            temperature=0.6, top_p=0.95, top_k=20, max_tokens=16384
        ),
    )
    generations = _generate_responses(config, ["p1", "p2", "p3"])
    assert captured["sampling"].top_k == 20
    assert captured["sampling"].max_tokens == 16384
    assert captured["sampling"].skip_special_tokens is False
    assert generations == [
        ReplayGeneration(
            text="<think>\nReasoning 1.\n</think>\n\nAns 1.<|im_end|>",
            finish_reason="stop",
        ),
        ReplayGeneration(
            text="<think>\nReasoning 2.\n</think>\n\nAns 2.<|im_end|>",
            finish_reason="stop",
        ),
        ReplayGeneration(
            text="<think>\nTruncated reasoning 3.",
            finish_reason="length",
        ),
    ]

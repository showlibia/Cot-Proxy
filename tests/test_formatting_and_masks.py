import pytest

from cot_proxy.data import (
    SimpleWhitespaceTokenizer,
    audit_formatted_samples,
    format_replay_sample,
    format_trajectory,
)
from cot_proxy.env.prompts import APPWORLD_SYSTEM_PROMPT, build_initial_messages
from cot_proxy.schemas import ReplayRecord, TrajectoryRecord, TurnRecord

END = "<|im_end|>"
PREFILL = "<|im_start|>assistant\n<think>\n\n</think>\n"


def teacher_record():
    return TrajectoryRecord(
        trajectory_id="task:0",
        task_id="task",
        rollout_idx=0,
        system_prompt="System.",
        task_instruction="Instruction.",
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Instruction.",
                raw_response="Chatter!",
                code="print(1)",
                reasoning_summary="Inspect.",
            ),
            TurnRecord(
                turn_idx=1,
                observation="Observation.",
                raw_response="Never train this.",
                code="complete_task()",
                reasoning_summary="  ",
            ),
        ],
    )


@pytest.mark.parametrize("mode", ["cot_proxy", "action_only", "summary_as_cot"])
def test_every_turn_has_exact_chatml_and_masks(mode):
    tokenizer = SimpleWhitespaceTokenizer()
    sample = format_trajectory(teacher_record(), tokenizer, 500, mode)
    block = "```python\nprint(1)\n```"
    prefix, summary = PREFILL, ""
    if mode == "cot_proxy":
        summary = "<summary>Inspect.</summary>\n"
    if mode == "summary_as_cot":
        prefix = "<|im_start|>assistant\n"
        summary = "<think>\nInspect.\n</think>\n"
    first_target = f"{summary}{block}{END}"
    second_target = f"```python\ncomplete_task()\n```{END}"
    spans = [
        (f"<|im_start|>system\nSystem.{END}\n", False),
        (f"<|im_start|>user\nInstruction.{END}\n{prefix}", False),
        (first_target, True),
        (f"\n<|im_start|>user\nObservation.{END}\n{PREFILL}", False),
        (second_target, True),
    ]
    pos = 0
    for text, supervised in spans:
        rendered = ""
        while len(rendered) < len(text):
            token = sample.input_ids[pos]
            assert sample.labels[pos] == (token if supervised else -100)
            pos += 1
            rendered += tokenizer.decode([token])
        assert rendered == text
    assert pos == len(sample.input_ids)
    assert sample.attention_mask == [1] * pos
    assert sample.num_turns_kept == 2
    assert sample.num_summary_missing_turns == 1


def test_complete_turn_truncation_and_matched_turn_budget():
    tokenizer = SimpleWhitespaceTokenizer()
    record = teacher_record()
    first = format_trajectory(record, tokenizer, 500, max_turns_override=1)
    full = format_trajectory(record, tokenizer, 500)
    truncated = format_trajectory(record, tokenizer, len(full.input_ids) - 1)
    assert truncated.input_ids == first.input_ids
    assert truncated.labels == first.labels
    assert truncated.num_turns_kept == 1
    assert truncated.num_turns_total == 2
    assert (
        format_trajectory(record, tokenizer, len(first.input_ids) - 1).input_ids == []
    )
    aligned = format_trajectory(
        record,
        tokenizer,
        500,
        "action_only",
        max_turns_override=truncated.num_turns_kept,
    )
    assert aligned.num_turns_kept == 1
    assert tokenizer.decode(aligned.input_ids).endswith(
        f"```python\nprint(1)\n```{END}"
    )
    audit = audit_formatted_samples([truncated, aligned, full])
    assert audit["num_truncated_samples"] == 2
    assert audit["num_truncated_turns"] == 2
    assert audit["num_summary_missing_turns"] == 1
    assert audit["num_supervised_tokens"] == sum(
        sample.num_supervised_tokens for sample in [truncated, aligned, full]
    )
    assert 0 < audit["mask_rate"] < 1


class _NativeThinkingTokenizer(SimpleWhitespaceTokenizer):
    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        assert not tokenize and add_generation_prompt and enable_thinking
        return "Native " + messages[-1]["content"] + "\n" + "<think>\n"


@pytest.mark.parametrize("has_opener", [True, False])
def test_replay_supervises_native_thinking_and_answer(has_opener):
    tokenizer = _NativeThinkingTokenizer()
    continuation = "Reason about it.\n</think>\n\nAnswer."
    response = f"<think>\n{continuation}"
    record = ReplayRecord(
        sample_id="replay",
        source="math",
        prompt="Question?",
        response=response if has_opener else continuation,
    )
    sample = format_replay_sample(record, tokenizer, 500)
    assert tokenizer.decode(sample.input_ids) == f"Native Question?\n{response}"
    assert (
        tokenizer.decode([label for label in sample.labels if label != -100])
        == response
    )
    assert (
        tokenizer.decode(
            [
                token
                for token, label in zip(sample.input_ids, sample.labels, strict=True)
                if label == -100
            ]
        )
        == "Native Question?\n"
    )
    assert sample.num_masked_think_tokens == 0
    truncated = format_replay_sample(record, tokenizer, len(sample.input_ids) - 1)
    assert truncated.input_ids == []
    assert audit_formatted_samples([truncated])["num_truncated_samples"] == 1


def test_huggingface_fast_tokenizer_mask_boundary():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    backend = tokenizers.ByteLevelBPETokenizer(add_prefix_space=False)
    backend.train_from_iterator(
        [PREFILL + "<summary>Inspect.</summary>\n```python\nprint(1)\n```"] * 5,
        vocab_size=450,
        special_tokens=["<|im_start|>", END],
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend._tokenizer,
        additional_special_tokens=["<|im_start|>", END],
    )
    sample = format_trajectory(teacher_record(), tokenizer, 500, max_turns_override=1)
    assert tokenizer.decode(
        sample.input_ids, clean_up_tokenization_spaces=False
    ).endswith(f"{PREFILL}<summary>Inspect.</summary>\n```python\nprint(1)\n```{END}")
    assert (
        tokenizer.decode(
            [label for label in sample.labels if label != -100],
            clean_up_tokenization_spaces=False,
        )
        == f"<summary>Inspect.</summary>\n```python\nprint(1)\n```{END}"
    )


@pytest.mark.parametrize("mode", ["cot_proxy", "action_only", "summary_as_cot"])
def test_format_trajectory_strips_legacy_fewshot_and_normalizes_appworld_prompt(mode):
    tokenizer = SimpleWhitespaceTokenizer()
    legacy_system = (
        APPWORLD_SYSTEM_PROMPT
        + ' If the task is impossible, call apis.supervisor.complete_task(status="fail").'
    )
    legacy_initial = build_initial_messages("Check Venmo.", include_fewshot=True)
    legacy_initial[0] = {"role": "system", "content": legacy_system}
    record = TrajectoryRecord(
        trajectory_id="legacy:0",
        task_id="legacy",
        rollout_idx=0,
        system_prompt=legacy_system,
        task_instruction="Check Venmo.",
        metadata={"initial_messages": legacy_initial},
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Check Venmo.",
                raw_response="```python\nprint(apis.api_docs.show_app_descriptions())\n```",
                code="print(apis.api_docs.show_app_descriptions())",
                reasoning_summary="Inspect apps.",
            ),
            TurnRecord(
                turn_idx=1,
                observation='{"venmo": "Pay friends"}',
                raw_response='```python\napis.supervisor.complete_task(answer=42, status="success")\n```',
                code='apis.supervisor.complete_task(answer=42, status="success")',
                reasoning_summary=None,
            ),
        ],
    )
    sample = format_trajectory(record, tokenizer, 1000, mode)
    decoded = tokenizer.decode(sample.input_ids)
    supervised = tokenizer.decode([lbl for lbl in sample.labels if lbl != -100])

    assert decoded.startswith(
        f"<|im_start|>system\n{APPWORLD_SYSTEM_PROMPT}{END}\n"
        f"<|im_start|>user\nCheck Venmo.{END}\n"
    )
    assert "Environment output (abridged)" not in decoded
    assert 'status="fail"' not in decoded
    assert "impossible" not in decoded.lower()
    assert "apis.supervisor.complete_task()" not in decoded
    assert "apis.supervisor.complete_task()" not in supervised

    expected_empty_thinks = (
        sample.num_summary_missing_turns
        if mode == "summary_as_cot"
        else sample.num_turns_kept
    )
    assert decoded.count("<think>\n\n</think>\n") == expected_empty_thinks
    assert sample.num_masked_think_tokens == expected_empty_thinks * len(
        tokenizer.encode("<think>\n\n</think>\n", add_special_tokens=False)
    )


def test_format_trajectory_preserves_custom_non_appworld_system_prompt():
    tokenizer = SimpleWhitespaceTokenizer()
    record = teacher_record().model_copy(
        update={
            "metadata": {
                "initial_messages": [
                    {"role": "system", "content": "Custom sandbox prompt."},
                    {"role": "user", "content": "Fake example."},
                    {"role": "assistant", "content": "```python\nprint('fake')\n```"},
                    {"role": "user", "content": "Instruction."},
                ]
            }
        }
    )
    sample = format_trajectory(record, tokenizer, 500, "cot_proxy")
    decoded = tokenizer.decode(sample.input_ids)
    assert decoded.startswith(
        f"<|im_start|>system\nCustom sandbox prompt.{END}\n"
        f"<|im_start|>user\nInstruction.{END}\n"
    )
    assert "Fake example." not in decoded
    assert "print('fake')" not in decoded

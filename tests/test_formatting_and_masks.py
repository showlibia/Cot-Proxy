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
PREFILL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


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
    second_summary = "<summary></summary>\n" if mode == "cot_proxy" else ""
    second_target = f"{second_summary}```python\ncomplete_task()\n```{END}"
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
    continuation = f"Reason about it.\n</think>\n\nAnswer.{END}"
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
        == continuation
    )
    assert (
        tokenizer.decode(
            [
                token
                for token, label in zip(sample.input_ids, sample.labels, strict=True)
                if label == -100
            ]
        )
        == "Native Question?\n<think>\n"
    )
    assert sample.num_masked_think_tokens == 0
    truncated = format_replay_sample(record, tokenizer, len(sample.input_ids) - 1)
    assert truncated.input_ids == []
    assert audit_formatted_samples([truncated])["num_truncated_samples"] == 1


def test_replay_masks_think_opener_without_template_prefill_and_masks_trailing_newline():
    tokenizer = SimpleWhitespaceTokenizer()
    continuation = f"Step 1.\n</think>\n\n42{END}"
    record = ReplayRecord(
        sample_id="replay-plain",
        source="math",
        prompt="6 * 7?",
        response=f"<think>\n{continuation}\n",
    )
    sample = format_replay_sample(record, tokenizer, 500)
    supervised = tokenizer.decode([label for label in sample.labels if label != -100])
    masked = tokenizer.decode(
        [
            token
            for token, label in zip(sample.input_ids, sample.labels, strict=True)
            if label == -100
        ]
    )
    assert supervised == continuation
    assert masked == (
        f"<|im_start|>user\n6 * 7?{END}\n<|im_start|>assistant\n<think>\n\n"
    )
    assert sample.labels[-1] == -100
    assert tokenizer.decode([sample.input_ids[-1]]) == "\n"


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
    legacy_initial = [
        {"role": "system", "content": legacy_system},
        {
            "role": "user",
            "content": "Inspect the available apps and then mark the task complete.",
        },
        {
            "role": "assistant",
            "content": "```python\nprint(apis.api_docs.show_app_descriptions())\n```",
        },
        {
            "role": "user",
            "content": 'Environment output (abridged)\n{"api_docs": "Discover"}',
        },
        {
            "role": "assistant",
            "content": "```python\napis.supervisor.complete_task()\n```",
        },
        {"role": "user", "content": "Check Venmo."},
    ]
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
    if mode == "cot_proxy":
        assert "<summary></summary>\n" in supervised

    expected_empty_thinks = (
        sample.num_summary_missing_turns
        if mode == "summary_as_cot"
        else sample.num_turns_kept
    )
    assert decoded.count("<think>\n\n</think>\n\n") == expected_empty_thinks
    assert sample.num_masked_think_tokens == expected_empty_thinks * len(
        tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    )


def test_format_trajectory_preserves_loop_prefix_masks_demo_and_wraps_observations():
    tokenizer = SimpleWhitespaceTokenizer()
    loop_initial = [
        {
            "role": "system",
            "content": "You are a helpful assistant with tool calling capabilities.",
        },
        {
            "role": "user",
            "content": "Task: How many playlists do I have in Spotify?",
        },
        {
            "role": "assistant",
            "content": "Okay.\nCode:\n```python\nprint(1)\n```",
        },
        {"role": "user", "content": "Output:\n```\n1\n```"},
        {"role": "user", "content": "**Key instructions**:\n(1) End code blocks."},
        {
            "role": "user",
            "content": "Today's date is: 2023-05-18T12:00:00\nTask: Check Venmo.",
        },
    ]
    record = TrajectoryRecord(
        trajectory_id="loop:0",
        task_id="loop_task",
        rollout_idx=0,
        system_prompt=loop_initial[0]["content"],
        task_instruction="Check Venmo.",
        metadata={"initial_messages": loop_initial},
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Check Venmo.",
                raw_response="```python\nprint('a')\n```",
                code="print('a')",
                reasoning_summary="Check apps.",
            ),
            TurnRecord(
                turn_idx=1,
                observation="raw output line",
                raw_response="```python\nprint('b')\n```",
                code="print('b')",
                reasoning_summary=None,
            ),
            TurnRecord(
                turn_idx=2,
                observation="Output:\n```\nalready wrapped\n```",
                raw_response="```python\ncomplete_task()\n```",
                code="complete_task()",
                reasoning_summary="Finish.",
            ),
        ],
    )
    sample = format_trajectory(record, tokenizer, 4000, "cot_proxy")
    decoded = tokenizer.decode(sample.input_ids)
    supervised = tokenizer.decode([lbl for lbl in sample.labels if lbl != -100])
    assert "How many playlists do I have in Spotify?" in decoded
    assert "**Key instructions**" in decoded
    assert "Today's date is: 2023-05-18T12:00:00\nTask: Check Venmo." in decoded
    # Static demo assistant turn must stay un-supervised and without fake <think>.
    assert "How many playlists" not in supervised
    assert "Okay." not in supervised
    assert decoded.count("<think>\n\n</think>\n\n") == 3
    # Turn 1 raw observation is wrapped; Turn 2 already-wrapped observation is not double-wrapped.
    assert "<|im_start|>user\nOutput:\n```\nraw output line\n```<|im_end|>\n" in decoded
    assert "<|im_start|>user\nOutput:\n```\nalready wrapped\n```<|im_end|>\n" in decoded
    assert "Output:\n```\nOutput:\n```" not in decoded
    assert "<summary></summary>\n```python\nprint('b')\n```" in supervised


def test_format_trajectory_clips_long_observations_and_supports_custom_wrapper():
    tokenizer = SimpleWhitespaceTokenizer()
    long_obs = "\n".join(f"line_{i} payload_value_{i}" for i in range(40))
    record = TrajectoryRecord(
        trajectory_id="clip:0",
        task_id="clip",
        rollout_idx=0,
        system_prompt="System.",
        task_instruction="Do work.",
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Do work.",
                raw_response="```python\nprint(1)\n```",
                code="print(1)",
                reasoning_summary="Start.",
            ),
            TurnRecord(
                turn_idx=1,
                observation=long_obs,
                raw_response="```python\ncomplete_task()\n```",
                code="complete_task()",
                reasoning_summary="Done.",
            ),
        ],
    )
    sample = format_trajectory(
        record,
        tokenizer,
        2000,
        "cot_proxy",
        max_observation_tokens=30,
        observation_wrapper=lambda obs: f"Wrapped:\n{obs}",
    )
    decoded = tokenizer.decode(sample.input_ids)
    assert "Wrapped:\nline_0" in decoded
    assert "Execution output is too long and is not fully shown." in decoded
    assert "line_39" not in decoded
    assert build_initial_messages("Check.", include_fewshot=False)[0]["role"] == "system"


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

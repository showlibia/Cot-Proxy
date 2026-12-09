"""Render CoT-Proxy training examples with explicit supervision boundaries."""

import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from ..env.action_parser import format_clean_code_block
from ..env.prompts import APPWORLD_SYSTEM_PROMPT
from ..schemas import FormattedSample, ReplayRecord, TrajectoryRecord

FormatMode = Literal["cot_proxy", "action_only", "summary_as_cot"]
_IGNORE = -100
_END = "<|im_end|>"
_ASSISTANT = "<|im_start|>assistant\n"
_EMPTY_THINK = "<think>\n\n</think>\n"


class TokenizerProtocol(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


class SimpleWhitespaceTokenizer:
    """A lossless toy tokenizer that keeps whitespace and markup for CPU tests."""

    def __init__(self) -> None:
        self._vocabulary: dict[str, int] = {}
        self._pieces: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in re.findall(r"<[^<>\s]+>|\s+|[^<\s]+|<", text):
            if piece not in self._vocabulary:
                self._vocabulary[piece] = len(self._pieces)
                self._pieces.append(piece)
            ids.append(self._vocabulary[piece])
        return ids

    def decode(self, input_ids: list[int]) -> str:
        return "".join(self._pieces[token_id] for token_id in input_ids)


@dataclass
class _Tokens:
    tokenizer: TokenizerProtocol
    ids: list[int] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    masked_think_tokens: int = 0

    def add(
        self, text: str, *, supervise: bool = False, masked_think: bool = False
    ) -> None:
        # Encoding at the mask boundary prevents a single BPE token from straddling it.
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        self.ids.extend(ids)
        self.labels.extend(ids if supervise else [_IGNORE] * len(ids))
        if masked_think:
            self.masked_think_tokens += len(ids)

    def extend(self, other: "_Tokens") -> None:
        self.ids.extend(other.ids)
        self.labels.extend(other.labels)
        self.masked_think_tokens += other.masked_think_tokens


def _message(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content}{_END}\n"


def _assistant(
    tokens: _Tokens, code: str, summary: str | None, mode: FormatMode
) -> None:
    tokens.add(_ASSISTANT)
    action = format_clean_code_block(code)
    if mode == "summary_as_cot" and summary:
        tokens.add(f"<think>\n{summary}\n</think>\n{action}{_END}", supervise=True)
        return
    tokens.add(_EMPTY_THINK, masked_think=True)
    summary_prefix = (
        f"<summary>{summary}</summary>\n" if mode == "cot_proxy" and summary else ""
    )
    tokens.add(f"{summary_prefix}{action}{_END}", supervise=True)


def _resolve_system_prompt(record: TrajectoryRecord) -> str | None:
    initial_messages = record.metadata.get("initial_messages") or []
    system_prompt = next(
        (
            str(message["content"])
            for message in initial_messages
            if message.get("role") == "system" and message.get("content")
        ),
        None,
    )
    if not system_prompt:
        system_prompt = record.system_prompt or None
    if system_prompt and "AppWorld" in system_prompt:
        return APPWORLD_SYSTEM_PROMPT
    return system_prompt


def format_trajectory(
    record: TrajectoryRecord,
    tokenizer: TokenizerProtocol,
    max_length: int,
    mode: FormatMode = "cot_proxy",
    *,
    max_turns_override: int | None = None,
) -> FormattedSample:
    """Format the longest complete prefix of one teacher trajectory.

    For matched comparisons, pass the CoT-Proxy sample's retained turn count
    as `max_turns_override` when formatting its action-only counterpart.
    """
    if mode not in ("cot_proxy", "action_only", "summary_as_cot"):
        raise ValueError(f"Unknown format mode: {mode!r}")
    if max_length < 1 or (max_turns_override is not None and max_turns_override < 0):
        raise ValueError(
            "max_length must be positive and max_turns_override nonnegative"
        )

    tokens = _Tokens(tokenizer)
    system_prompt = _resolve_system_prompt(record)
    if system_prompt:
        tokens.add(_message("system", system_prompt))

    kept = missing = 0
    for turn in record.turns[:max_turns_override]:
        summary = turn.reasoning_summary
        if summary is not None and not summary.strip():
            summary = None
        span = _Tokens(tokenizer)
        if kept:
            span.add("\n")
        observation = turn.observation
        if not kept and not observation:
            observation = record.task_instruction
        span.add(_message("user", observation))
        _assistant(span, turn.code, summary, mode)
        if len(tokens.ids) + len(span.ids) > max_length:
            break
        tokens.extend(span)
        kept += 1
        missing += summary is None

    if not kept:
        tokens = _Tokens(tokenizer)
    return _sample(
        record.trajectory_id,
        "teacher",
        tokens,
        num_turns_kept=kept,
        num_turns_total=len(record.turns),
        num_summary_missing_turns=missing,
        metadata={"format_mode": mode, "task_id": record.task_id},
    )


def render_replay_prompt(
    tokenizer: TokenizerProtocol, prompt: str, system_prompt: str | None = None
) -> str:
    """Render the native generation prefix used both for replay and sampling."""
    messages = [{"role": "user", "content": prompt}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    template = getattr(tokenizer, "apply_chat_template", None)
    if template is not None and getattr(tokenizer, "chat_template", True):
        return template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
    return "".join(_message(m["role"], m["content"]) for m in messages) + _ASSISTANT


def split_thinking_prefill(prompt: str) -> tuple[str, str]:
    """Separate a native thinking opener from the preceding chat prompt."""
    match = re.search(r"<think>[\r\n]*\Z", prompt)
    return (prompt[: match.start()], match[0]) if match else (prompt, "")


def format_replay_sample(
    record: ReplayRecord, tokenizer: TokenizerProtocol, max_length: int
) -> FormattedSample:
    """Mask the prompt and retain the complete native student response for KL."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    prompt, think_prefill = split_thinking_prefill(
        render_replay_prompt(tokenizer, record.prompt, record.system_prompt)
    )
    response = record.response
    # Some thinking templates emit the opening tag as part of generation's prefix.
    if think_prefill and not response.lstrip().startswith("<think>"):
        response = think_prefill + response
    tokens = _Tokens(tokenizer)
    tokens.add(prompt)
    tokens.add(response, supervise=True)
    truncated = len(tokens.ids) > max_length
    if truncated or not response.strip():
        tokens = _Tokens(tokenizer)
    return _sample(
        record.sample_id,
        "replay",
        tokens,
        metadata={
            "source": record.source,
            "split": record.split,
            "truncated": truncated,
        },
    )


def _sample(
    sample_id: str,
    sample_type: Literal["teacher", "replay"],
    tokens: _Tokens,
    **fields: Any,
) -> FormattedSample:
    return FormattedSample(
        sample_id=sample_id,
        sample_type=sample_type,
        input_ids=tokens.ids,
        labels=tokens.labels,
        attention_mask=[1] * len(tokens.ids),
        num_supervised_tokens=sum(label != _IGNORE for label in tokens.labels),
        num_masked_think_tokens=tokens.masked_think_tokens,
        **fields,
    )


def audit_formatted_samples(samples: list[FormattedSample]) -> dict[str, Any]:
    """Aggregate token masks, missing summaries, and complete-turn truncation."""
    total = sum(len(sample.labels) for sample in samples)
    supervised = sum(label != _IGNORE for sample in samples for label in sample.labels)
    missed_turns = sum(
        sample.num_turns_total - sample.num_turns_kept for sample in samples
    )
    return {
        "num_samples": len(samples),
        "num_tokens": total,
        "num_supervised_tokens": supervised,
        "num_masked_tokens": total - supervised,
        "mask_rate": (total - supervised) / total if total else 0.0,
        "num_masked_think_tokens": sum(s.num_masked_think_tokens for s in samples),
        "num_summary_missing_turns": sum(s.num_summary_missing_turns for s in samples),
        "num_truncated_samples": sum(
            s.num_turns_kept < s.num_turns_total or bool(s.metadata.get("truncated"))
            for s in samples
        ),
        "num_truncated_turns": missed_turns,
        "num_empty_samples": sum(not s.input_ids for s in samples),
    }

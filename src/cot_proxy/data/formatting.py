"""Render CoT-Proxy training examples with explicit supervision boundaries."""

import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from ..env import prompts as _prompts_module
from ..env.action_parser import format_clean_code_block
from ..env.prompts import APPWORLD_SYSTEM_PROMPT, build_initial_messages
from ..schemas import FormattedSample, ReplayRecord, TrajectoryRecord

FormatMode = Literal["cot_proxy", "action_only", "summary_as_cot"]
_IGNORE = -100
_END = "<|im_end|>"
_ASSISTANT = "<|im_start|>assistant\n"
_EMPTY_THINK = "<think>\n\n</think>\n\n"
EMPTY_THINK_PREFILL = _EMPTY_THINK
_OBS_TRUNCATION_SUFFIX = "\n...\nExecution output is too long and is not fully shown."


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
        f"<summary>{summary or ''}</summary>\n" if mode == "cot_proxy" else ""
    )
    tokens.add(f"{summary_prefix}{action}{_END}", supervise=True)


def _decode_token_ids(tokenizer: TokenizerProtocol, ids: list[int]) -> str:
    decode = getattr(tokenizer, "decode", None)
    if decode is None:
        raise TypeError("Tokenizer must implement decode() to truncate observations")
    try:
        return decode(ids, skip_special_tokens=False)
    except TypeError:
        return decode(ids)


def _truncate_observation(
    observation: str,
    tokenizer: TokenizerProtocol,
    max_observation_tokens: int | None,
) -> str:
    if max_observation_tokens is None or not observation:
        return observation
    if max_observation_tokens < 1:
        raise ValueError("max_observation_tokens must be positive when set")
    ids = tokenizer.encode(observation, add_special_tokens=False)
    if len(ids) <= max_observation_tokens:
        return observation
    suffix_ids = tokenizer.encode(_OBS_TRUNCATION_SUFFIX, add_special_tokens=False)
    budget = max(0, max_observation_tokens - len(suffix_ids))
    if budget == 0:
        return _OBS_TRUNCATION_SUFFIX.lstrip("\n")
    prefix = _decode_token_ids(tokenizer, ids[:budget])
    cut = prefix.rfind("\n")
    if cut == -1:
        cut = prefix.rfind(" ")
    if cut > 0:
        prefix = prefix[:cut]
    return prefix + _OBS_TRUNCATION_SUFFIX


def _unwrap_loop_observation(observation: str) -> tuple[str, bool]:
    match = re.fullmatch(
        r"Output:\r?\n```\r?\n(.*?)\r?\n```\s*", observation, flags=re.DOTALL
    )
    if match:
        return match.group(1), True
    return observation, False


def _wrap_loop_observation(observation: str) -> str:
    wrapper = getattr(_prompts_module, "format_appworld_observation", None)
    if callable(wrapper):
        return wrapper(observation, use_loop_format=True)
    return f"Output:\n```\n{observation}\n```"


def _format_observation(
    observation: str,
    tokenizer: TokenizerProtocol,
    *,
    max_observation_tokens: int | None,
    observation_wrapper: Callable[[str], str] | None,
    wrap_loop: bool,
) -> str:
    inner, was_wrapped = _unwrap_loop_observation(observation)
    truncated = _truncate_observation(inner, tokenizer, max_observation_tokens)
    if observation_wrapper is not None:
        return observation_wrapper(truncated)
    if wrap_loop or was_wrapped:
        return _wrap_loop_observation(truncated)
    return truncated


def _is_legacy_abridged_fewshot(messages: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        "Environment output (abridged)" in str(msg.get("content", ""))
        for msg in messages
    )


def _is_loop_initial_messages(messages: Sequence[Mapping[str, Any]]) -> bool:
    if len(messages) <= 2 or _is_legacy_abridged_fewshot(messages):
        return False
    return any(
        "Key instructions" in str(msg.get("content", ""))
        or "How many playlists do I have in Spotify?" in str(msg.get("content", ""))
        or "tool calling capabilities" in str(msg.get("content", ""))
        for msg in messages
    )


def _is_appworld_record(record: TrajectoryRecord) -> bool:
    if "AppWorld" in (record.system_prompt or ""):
        return True
    meta_msgs = record.metadata.get("initial_messages") or []
    if _is_loop_initial_messages(meta_msgs):
        return True
    return any(
        "AppWorld" in str(msg.get("content", ""))
        for msg in meta_msgs
        if msg.get("role") == "system"
    )


def _build_loop_initial_messages(record: TrajectoryRecord) -> list[dict[str, str]]:
    task_instruction = record.task_instruction or (
        record.turns[0].observation if record.turns else ""
    )
    kwargs: dict[str, Any] = {"include_fewshot": True}
    params = inspect.signature(build_initial_messages).parameters
    for key in ("supervisor", "date", "app_descriptions"):
        if key in params and key in record.metadata:
            kwargs[key] = record.metadata[key]
    return build_initial_messages(task_instruction, **kwargs)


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


def _resolve_prefix_messages(
    record: TrajectoryRecord,
    initial_messages: Sequence[Mapping[str, str]] | None,
    use_loop_prompt: bool | None,
) -> tuple[list[dict[str, str]], bool]:
    if initial_messages is not None:
        normalized = [
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in initial_messages
        ]
        is_loop = (
            bool(use_loop_prompt)
            if use_loop_prompt is not None
            else _is_loop_initial_messages(normalized)
        )
        return normalized, is_loop

    meta_messages = record.metadata.get("initial_messages") or []
    if _is_loop_initial_messages(meta_messages) and use_loop_prompt is not False:
        normalized = [
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in meta_messages
        ]
        return normalized, True

    if use_loop_prompt is True and _is_appworld_record(record):
        return _build_loop_initial_messages(record), True

    system_prompt = _resolve_system_prompt(record)
    return (
        [{"role": "system", "content": system_prompt}] if system_prompt else [],
        False,
    )


def format_trajectory(
    record: TrajectoryRecord,
    tokenizer: TokenizerProtocol,
    max_length: int,
    mode: FormatMode = "cot_proxy",
    *,
    max_turns_override: int | None = None,
    initial_messages: Sequence[Mapping[str, str]] | None = None,
    use_loop_prompt: bool | None = None,
    observation_wrapper: Callable[[str], str] | None = None,
    max_observation_tokens: int | None = 3000,
) -> FormattedSample:
    """Format the longest complete prefix of one teacher trajectory.

    For matched comparisons, pass the CoT-Proxy sample's retained turn count
    as `max_turns_override` when formatting its action-only counterpart.
    When a multi-turn LOOP 1-shot prefix is provided (via ``initial_messages``,
    ``record.metadata["initial_messages"]``, or ``use_loop_prompt=True`` on
    AppWorld records), all system and 1-shot demonstration turns are masked
    with ``-100`` and subsequent observations are clipped and wrapped to match
    the LOOP harness.
    """
    if mode not in ("cot_proxy", "action_only", "summary_as_cot"):
        raise ValueError(f"Unknown format mode: {mode!r}")
    if max_length < 1 or (max_turns_override is not None and max_turns_override < 0):
        raise ValueError(
            "max_length must be positive and max_turns_override nonnegative"
        )

    prefix_messages, is_loop = _resolve_prefix_messages(
        record, initial_messages, use_loop_prompt
    )
    if prefix_messages and prefix_messages[-1]["role"] == "user":
        static_prefix = prefix_messages[:-1]
        first_turn_user: str | None = prefix_messages[-1]["content"]
    else:
        static_prefix = prefix_messages
        first_turn_user = None

    tokens = _Tokens(tokenizer)
    for message in static_prefix:
        tokens.add(_message(message["role"], message["content"]))

    kept = missing = 0
    for turn in record.turns[:max_turns_override]:
        summary = turn.reasoning_summary
        if summary is not None and not summary.strip():
            summary = None
        span = _Tokens(tokenizer)
        if kept:
            span.add("\n")
        if not kept:
            observation = (
                first_turn_user
                if first_turn_user is not None
                else (turn.observation or record.task_instruction)
            )
        else:
            observation = _format_observation(
                turn.observation,
                tokenizer,
                max_observation_tokens=max_observation_tokens,
                observation_wrapper=observation_wrapper,
                wrap_loop=is_loop,
            )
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
    """Mask prompt + `<think>\\n` prefill and supervise only the student continuation."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    prompt, think_prefill = split_thinking_prefill(
        render_replay_prompt(tokenizer, record.prompt, record.system_prompt)
    )
    response = record.response
    opener_pattern = (
        r"^\s*<think>(?:\r?\n)?" if think_prefill else r"^<think>(?:\r?\n)?"
    )
    opener_match = re.match(opener_pattern, response)
    if opener_match:
        masked_prefill = think_prefill or opener_match.group(0)
        continuation = response[opener_match.end() :]
    else:
        masked_prefill = think_prefill
        continuation = response
    trailing = ""
    if continuation.endswith(f"{_END}\r\n"):
        continuation, trailing = continuation[:-2], "\r\n"
    elif continuation.endswith(f"{_END}\n"):
        continuation, trailing = continuation[:-1], "\n"
    tokens = _Tokens(tokenizer)
    tokens.add(prompt + masked_prefill)
    tokens.add(continuation, supervise=True)
    if trailing:
        tokens.add(trailing)
    truncated = len(tokens.ids) > max_length
    if truncated or not continuation.strip():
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

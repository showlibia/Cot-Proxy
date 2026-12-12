"""Token-in-token-out rollouts for the Qwen ChatML AppWorld policy."""

import asyncio
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4
from weakref import WeakValueDictionary

import httpx

from ..env.action_parser import detect_summary_leakage, extract_python_action
from ..env.appworld_env import AppWorldEvalResult, BaseAppWorldEnv, create_appworld_env
from ..env.prompts import (
    OBSERVATION_TRUNCATION_MESSAGE,
    build_initial_messages,
    format_appworld_observation,
)
from ..schemas import append_jsonl
from .reward import compute_score

try:
    from verl.experimental.agent_loop.agent_loop import (
        AgentLoopBase,
        AgentLoopMetrics,
        AgentLoopOutput,
    )
except ModuleNotFoundError as exc:
    if exc.name != "verl":
        raise

    class AgentLoopBase:
        """Stand-in for local evaluation without the optional verl runtime."""

    @dataclass
    class AgentLoopMetrics:
        generate_sequences: float = 0.0
        tool_calls: float = 0.0
        compute_score: float = 0.0

    @dataclass
    class AgentLoopOutput:
        prompt_ids: list[int]
        response_ids: list[int]
        response_mask: list[int]
        metrics: AgentLoopMetrics
        response_logprobs: list[float] | None = None
        reward_score: float | None = None
        num_turns: int = 0
        extra_fields: dict[str, Any] = field(default_factory=dict)


logger = logging.getLogger(__name__)
_TURN_END = "<|im_end|>"
_ASSISTANT_HEADER = "<|im_start|>assistant\n"
_THINK_START = "<think>"
_THINK_END = "</think>"
_THINK_PREFILL = f"{_THINK_START}\n"
_TEMPLATE_THINK_SUFFIX = re.compile(r"<think>\s*(?:</think>\s*)?\Z")
_WORLD_LOCKS: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakValueDictionary()
)

EnvFactory = Callable[..., BaseAppWorldEnv]
RolloutLogMode = Literal["off", "failures_only", "all"]
_REMOTE_POOLS: WeakValueDictionary[tuple, asyncio.Queue[str]] = WeakValueDictionary()
_LOG_LOCKS: dict[Path, threading.Lock] = {}
_LOG_LOCKS_GUARD = threading.Lock()
_EXECUTION_TIMEOUT = re.compile(
    r"Execution failed\. Traceback:\n(?:Exception: )?Execution timed out after \d+ seconds\."
)
_TRACEBACK_MARKERS = ("Traceback (most recent call last):", "Execution failed.")


def _log_lock_for(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _LOG_LOCKS_GUARD:
        lock = _LOG_LOCKS.get(resolved)
        if lock is None:
            lock = _LOG_LOCKS[resolved] = threading.Lock()
        return lock


def _extract_think_text(action_text: str) -> str:
    if action_text.startswith(_THINK_START) and _THINK_END in action_text:
        return action_text.removeprefix(_THINK_START).partition(_THINK_END)[0].strip()
    if action_text.startswith(_THINK_START):
        return action_text.removeprefix(_THINK_START).strip()
    return ""


def _extract_eval_failures(details: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    for key in ("fails", "failed_tests", "failures"):
        raw = details.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, Mapping):
                    label = (
                        item.get("label")
                        or item.get("requirement")
                        or item.get("message")
                        or item.get("name")
                    )
                    failures.append(str(label) if label else str(item))
                else:
                    failures.append(str(item))
        elif isinstance(raw, Mapping):
            for name, detail in raw.items():
                failures.append(f"{name}: {detail}")
    return failures[:20]


async def _world_call(remote: bool, fn: Callable, *args: Any, **kwargs: Any) -> Any:
    if not remote:
        return fn(*args, **kwargs)
    # A cancelled HTTP operation still runs in its thread. Drain it before
    # closing the client or leasing the same server to another trajectory.
    pending = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
    cancelled = False
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if not cancelled:
                raise
    if cancelled:
        if not pending.cancelled():
            pending.exception()  # drain a raced HTTP failure without losing cancellation
        raise asyncio.CancelledError
    return pending.result()


@dataclass
class TokenGeneration:
    """Output shape shared with verl's token generation server."""

    token_ids: list[int]
    log_probs: list[float] | None = None


def _token_index(tokens: list[int], marker: list[int], start: int = 0) -> int | None:
    if not marker:
        return None
    for index in range(start, len(tokens) - len(marker) + 1):
        if tokens[index : index + len(marker)] == marker:
            return index
    return None


class AppWorldAgentLoop(AgentLoopBase):
    """Keep assistant history in the exact form emitted by the rollout engine.

    The generation server must accept a per-request max_tokens override, as
    supported by the vLLM server in verl 0.7.0.
    """

    def __init__(
        self,
        trainer_config: Any = None,
        server_manager: Any = None,
        tokenizer: Any = None,
        processor: Any = None,
        *,
        max_turns: int = 50,
        max_response_tokens_per_turn: int = 4096,
        max_total_tokens: int = 32768,
        max_observation_tokens: int = 3000,
        transcript_budget: int | None = None,
        wall_clock_limit_seconds: float | None = None,
        remote_environment_urls: str | Sequence[str] | None = None,
        experiment_prefix: str = "rl_rollout",
        experiment_root: str | Path = "outputs/appworld/rl",
        enable_thinking: bool | None = None,
        prefill_think_start: bool = True,
        include_fewshot: bool = True,
        use_mock: bool = False,
        env_factory: EnvFactory | None = None,
        rollout_log_path: str | Path | None = None,
        rollout_log_mode: RolloutLogMode | None = None,
        on_rollout: Callable[[dict[str, Any]], None] | None = None,
        unclosed_think_step_penalty: float = 0.0,
        unclosed_think_max_penalty: float = 0.20,
        **verl_kwargs: Any,
    ) -> None:
        if (
            min(
                max_turns,
                max_response_tokens_per_turn,
                max_total_tokens,
                max_observation_tokens,
            )
            < 1
        ):
            raise ValueError("AppWorld rollout budgets must be positive")
        if transcript_budget is not None and transcript_budget < 1:
            raise ValueError("transcript_budget must be positive when set")
        if wall_clock_limit_seconds is not None and wall_clock_limit_seconds <= 0:
            raise ValueError("wall_clock_limit_seconds must be positive when set")
        if not (0.0 <= unclosed_think_step_penalty <= 1.0):
            raise ValueError("unclosed_think_step_penalty must lie in [0.0, 1.0]")
        if not (0.0 <= unclosed_think_max_penalty < 1.0):
            raise ValueError("unclosed_think_max_penalty must lie in [0.0, 1.0)")
        if tokenizer is None or server_manager is None:
            raise ValueError("AppWorld rollouts require a tokenizer and server manager")
        self.apply_chat_template_kwargs: dict[str, Any] = {}
        self.rollout_config = None
        if trainer_config is not None and hasattr(AgentLoopBase, "run"):
            super().__init__(
                trainer_config=trainer_config,
                server_manager=server_manager,
                tokenizer=tokenizer,
                processor=processor,
                **verl_kwargs,
            )
            self.rollout_config = self.config.actor_rollout_ref.rollout
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.max_turns = max_turns
        self.max_response_tokens_per_turn = max_response_tokens_per_turn
        self.max_total_tokens = max_total_tokens
        self.max_observation_tokens = max_observation_tokens
        self.transcript_budget = transcript_budget
        self.wall_clock_limit_seconds = wall_clock_limit_seconds
        self.unclosed_think_step_penalty = float(unclosed_think_step_penalty)
        self.unclosed_think_max_penalty = float(unclosed_think_max_penalty)
        self.experiment_prefix = experiment_prefix
        self.enable_thinking = (
            self.apply_chat_template_kwargs.get("enable_thinking", True)
            if enable_thinking is None
            else enable_thinking
        )
        self.think_prefill = (
            _THINK_PREFILL if self.enable_thinking and prefill_think_start else ""
        )
        self.include_fewshot = include_fewshot
        urls = (
            remote_environment_urls
            or os.getenv("APPWORLD_ENV_URLS")
            or os.getenv("APPWORLD_ENV_URL")
            or ()
        )
        if isinstance(urls, str):
            urls = urls.split(",")
        self.remote_urls = (
            tuple(sorted({url.strip().rstrip("/") for url in urls if url.strip()}))
            if env_factory is None and not use_mock
            else ()
        )
        if (
            self.remote_urls
            and self.rollout_config
            and self.rollout_config.agent.num_workers != 1
        ):
            raise ValueError(
                "A shared AppWorld endpoint pool requires rollout.agent.num_workers=1"
            )
        self._serialize_worlds = (
            env_factory is None and not use_mock and not self.remote_urls
        )
        raw_log_path = rollout_log_path or os.getenv("ROLLOUT_LOG_PATH") or None
        self.rollout_log_path = Path(raw_log_path) if raw_log_path else None
        raw_log_mode = (
            rollout_log_mode
            or os.getenv("ROLLOUT_LOG_MODE")
            or ("failures_only" if self.rollout_log_path else "off")
        )
        if raw_log_mode not in ("off", "failures_only", "all"):
            raise ValueError(
                "rollout_log_mode must be 'off', 'failures_only', or 'all'"
            )
        self.rollout_log_mode: RolloutLogMode = raw_log_mode
        self.on_rollout = on_rollout
        if env_factory is not None:
            self.env_factory = env_factory
        elif use_mock:
            self.env_factory = partial(create_appworld_env, use_mock=True)
        else:
            self.env_factory = partial(
                create_appworld_env,
                experiment_root=experiment_root,
                max_interactions=max_turns,
            )

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _initial_prompt(self, messages: list[dict[str, str]]) -> tuple[list[int], str]:
        options = {
            **self.apply_chat_template_kwargs,
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": self.enable_thinking,
        }
        prompt = self.tokenizer.apply_chat_template(messages, **options)
        suffix = _TEMPLATE_THINK_SUFFIX.search(prompt)
        if self.enable_thinking:
            prompt = _TEMPLATE_THINK_SUFFIX.sub("", prompt) + self.think_prefill
            return self._encode(prompt), self.think_prefill
        return self._encode(prompt), suffix[0] if suffix else ""

    def _observation_ids(
        self, observation: str, generated_text: str, think_prefill: str
    ) -> tuple[list[int], bool]:
        # EOS can be included in the returned model tokens or omitted by the backend.
        if generated_text.endswith(f"{_TURN_END}\n"):
            separator = ""
        elif generated_text.endswith(_TURN_END):
            separator = "\n"
        else:
            separator = f"{_TURN_END}\n"
        prefix = f"{separator}<|im_start|>user\n"
        suffix = f"{_TURN_END}\n{_ASSISTANT_HEADER}{think_prefill}"
        formatted = format_appworld_observation(
            observation, use_loop_format=self.include_fewshot
        )
        content = self._encode(formatted)
        if len(content) <= self.max_observation_tokens:
            return self._encode(prefix + formatted + suffix), False

        wrapper_tokens = (
            len(self._encode("Output:\n```\n")) + len(self._encode("\n```"))
            if self.include_fewshot
            else 0
        )
        available = self.max_observation_tokens - wrapper_tokens
        marker_text: str | None = None
        marker_ids: list[int] = []
        for candidate in (OBSERVATION_TRUNCATION_MESSAGE, "\n[output truncated]", "…"):
            encoded = self._encode(candidate)
            if len(encoded) <= available:
                marker_text = candidate
                marker_ids = encoded
                break
        if marker_text is None:
            raise ValueError("max_observation_tokens must fit a truncation marker")

        keep = available - len(marker_ids)
        raw_tokens = self._encode(observation)
        if keep <= 0:
            kept_text = ""
        else:
            approx_text = self.tokenizer.decode(
                raw_tokens[:keep], skip_special_tokens=False
            )
            cutoff = min(len(approx_text), len(observation))
            split_idx = observation.rfind("\n", 0, cutoff)
            if split_idx == -1:
                split_idx = observation.rfind(" ", 0, cutoff)
            kept_text = observation[:split_idx] if split_idx > 0 else approx_text

        truncated_body = format_appworld_observation(
            kept_text + marker_text, use_loop_format=self.include_fewshot
        )
        if len(self._encode(truncated_body)) > self.max_observation_tokens:
            lo, hi = 0, min(keep, len(raw_tokens))
            best_text = ""
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = self.tokenizer.decode(
                    raw_tokens[:mid], skip_special_tokens=False
                )
                cand_body = format_appworld_observation(
                    candidate + marker_text, use_loop_format=self.include_fewshot
                )
                if len(self._encode(cand_body)) <= self.max_observation_tokens:
                    best_text = candidate
                    lo = mid + 1
                else:
                    hi = mid - 1
            truncated_body = format_appworld_observation(
                best_text + marker_text, use_loop_format=self.include_fewshot
            )
        return self._encode(prefix + truncated_body + suffix), True

    @staticmethod
    def _think_stats(
        action_text: str,
        generated_ids: list[int],
        start_ids: list[int],
        end_ids: list[int],
        prefilled: bool,
    ) -> tuple[int, int] | None:
        if not action_text.startswith(_THINK_START) or _THINK_END not in action_text:
            return None
        content = action_text.removeprefix(_THINK_START).partition(_THINK_END)[0]
        start = 0
        if not prefilled:
            start_index = _token_index(generated_ids, start_ids)
            if start_index is None:
                return len(content), 0
            start = start_index + len(start_ids)
        end = _token_index(generated_ids, end_ids, start)
        return len(content), end - start if end is not None else 0

    async def run(
        self, sampling_params: dict[str, Any], **kwargs: Any
    ) -> AgentLoopOutput:
        extra_info = kwargs.get("extra_info") or {}
        task_id = kwargs.get("task_id") or extra_info.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("AppWorld rollout requires a task_id")
        raw_prompt = kwargs.get("raw_prompt", kwargs.get("prompt"))
        scenario_id = kwargs.get("scenario_id") or extra_info.get("scenario_id")
        if self.remote_urls:
            key = (asyncio.get_running_loop(), self.remote_urls)
            pool = _REMOTE_POOLS.get(key)
            if pool is None:
                pool = _REMOTE_POOLS[key] = asyncio.Queue()
                for url in self.remote_urls:
                    pool.put_nowait(url)
            url = await pool.get()
            cooldown = False
            try:
                output = await self._run_task(
                    task_id, scenario_id, raw_prompt, sampling_params, url
                )
                cooldown = (
                    len(self.remote_urls) > 1
                    and output.extra_fields["sandbox_error"] is not None
                )
                return output
            finally:
                if cooldown:
                    # Avoid a fast-failing port consuming every queued sample
                    # while the other leases are still executing their first turn.
                    asyncio.get_running_loop().call_later(10.0, pool.put_nowait, url)
                else:
                    pool.put_nowait(url)
        if self._serialize_worlds:
            lock = _WORLD_LOCKS.setdefault(asyncio.get_running_loop(), asyncio.Lock())
            async with lock:
                return await self._run_task(
                    task_id, scenario_id, raw_prompt, sampling_params
                )
        return await self._run_task(task_id, scenario_id, raw_prompt, sampling_params)

    async def _run_task(
        self,
        task_id: str,
        scenario_id: str | None,
        raw_prompt: Any,
        sampling_params: dict[str, Any],
        url: str | None = None,
    ) -> AgentLoopOutput:
        experiment_name = f"{self.experiment_prefix}_{task_id}_{uuid4().hex[:8]}"
        stack = ExitStack()

        def open_world() -> BaseAppWorldEnv:
            options = {"remote_environment_url": url} if url else {}
            world = self.env_factory(
                task_id=task_id, experiment_name=experiment_name, **options
            )
            stack.callback(world.close)
            return world

        env = None
        error = None
        messages = list(raw_prompt) if raw_prompt is not None else None
        try:
            try:
                for attempt in range(3):
                    try:
                        env = await _world_call(bool(url), open_world)
                        break
                    except (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError):
                        if not url or attempt == 2:
                            raise
                        # Only retry initialization, never replay a model action.
                        await asyncio.sleep(0.25 * (2**attempt))
                if messages is None:
                    metadata = getattr(env, "task_metadata", None) or {}
                    messages = build_initial_messages(
                        env.task_instruction,
                        self.include_fewshot,
                        supervisor=metadata.get("supervisor"),
                        date=metadata.get("date"),
                        app_descriptions=metadata.get("app_descriptions"),
                    )
            except Exception as exc:
                error = exc
            return await self._rollout(
                env,
                task_id,
                experiment_name,
                scenario_id,
                messages,
                sampling_params,
                error,
            )
        finally:
            try:
                await _world_call(bool(url), stack.close)
            except Exception:
                # An already-scored rollout stays valid even if teardown fails.
                logger.warning(
                    "AppWorld teardown failed for %s", task_id, exc_info=True
                )

    def _record_rollout(self, record: dict[str, Any]) -> None:
        if self.on_rollout is not None:
            self.on_rollout(record)
        if (
            self.rollout_log_path is not None
            and self.rollout_log_mode != "off"
            and (self.rollout_log_mode == "all" or record["tgc"] < 1.0)
        ):
            try:
                with _log_lock_for(self.rollout_log_path):
                    append_jsonl(self.rollout_log_path, record)
            except OSError as exc:
                logger.warning("Could not append AppWorld rollout: %s", exc)

    async def _rollout(
        self,
        env: BaseAppWorldEnv | None,
        task_id: str,
        experiment_name: str,
        scenario_id: str | None,
        messages: list[dict[str, str]] | None,
        sampling_params: dict[str, Any],
        error: Exception | None,
    ) -> AgentLoopOutput:
        dummy = getattr(self.tokenizer, "eos_token_id", None)
        if dummy is None:
            dummy = getattr(self.tokenizer, "pad_token_id", None) or 0
        prompt_ids, think_prefill = (
            self._initial_prompt(messages) if messages is not None else ([dummy], "")
        )
        opens_thinking = bool(think_prefill and _THINK_END not in think_prefill)
        prompt_limit = getattr(self.rollout_config, "prompt_length", None)
        context_limit = getattr(self.rollout_config, "max_model_len", None)
        total_tokens = min(
            self.max_total_tokens, context_limit or self.max_total_tokens
        )
        response_limit = getattr(self.rollout_config, "response_length", total_tokens)
        if (
            total_tokens < 2
            or response_limit < 1
            or (prompt_limit is not None and prompt_limit < 1)
        ):
            raise ValueError("AppWorld requires room for a prompt and a response token")
        prompt_cap = min(prompt_limit or total_tokens, total_tokens - 1)
        overlong = len(prompt_ids) > prompt_cap
        if overlong:
            # Keep the diagnostic row pad-safe. Never train on a truncated task.
            prompt_ids = prompt_ids[-prompt_cap:]
        budget = 0 if overlong else min(total_tokens - len(prompt_ids), response_limit)
        start_ids, end_ids = self._encode(_THINK_START), self._encode(_THINK_END)
        response_ids: list[int] = []
        response_mask: list[int] = []
        # veRL v0.7.0 passes this bool for the entire batch and checks row 0
        # before torch.cat. Standalone generators may omit the flag.
        want_probs = sampling_params.get(
            "logprobs", getattr(self.rollout_config, "calculate_log_probs", None)
        )
        response_logprobs: list[float] | None = [] if want_probs is not False else None
        missing_probs = False
        num_turns = 0
        think_chars = think_tokens = num_think_blocks = 0
        leaked = False
        generate_time = action_time = 0.0
        remote = bool(self.remote_urls)
        completed = False
        if error is None and not overlong:
            try:
                completed = await _world_call(remote, env.task_completed)
            except Exception as exc:
                error = exc
        rollout_start = perf_counter()
        observation_truncated_turns = unclosed_think_turns = format_error_turns = 0
        traceback_turns = 0
        hit_context_limit = budget <= 0
        hit_transcript_budget = (
            self.transcript_budget is not None
            and len(prompt_ids) >= self.transcript_budget
        )
        hit_wall_clock_limit = False
        empty_generation = False
        last_observation_tokens = 0
        collect_trace = self.on_rollout is not None or (
            self.rollout_log_path is not None and self.rollout_log_mode != "off"
        )
        trace_turns: list[dict[str, Any]] = []
        turn_params = dict(sampling_params)
        requested_cap = turn_params.pop("max_tokens", None)
        max_new_tokens = turn_params.pop("max_new_tokens", None)
        rollout_top_k = getattr(self.rollout_config, "top_k", None)
        if (
            "top_k" not in turn_params
            and rollout_top_k is not None
            and int(rollout_top_k) > 0
            and turn_params.get("temperature", 1.0) != 0
        ):
            turn_params["top_k"] = int(rollout_top_k)
        turn_cap = min(
            cap
            for cap in (
                self.max_response_tokens_per_turn,
                requested_cap,
                max_new_tokens,
            )
            if cap is not None
        )
        if turn_cap < 1:
            raise ValueError(
                "AppWorld generation requires at least one new token per turn"
            )

        while (
            error is None
            and not completed
            and num_turns < self.max_turns
            and len(response_ids) < budget
            and not hit_transcript_budget
            and not hit_wall_clock_limit
        ):
            if (
                self.wall_clock_limit_seconds is not None
                and perf_counter() - rollout_start >= self.wall_clock_limit_seconds
            ):
                hit_wall_clock_limit = True
                break
            max_tokens = min(turn_cap, budget - len(response_ids))
            start_time = perf_counter()
            generation = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=prompt_ids + response_ids,
                sampling_params={**turn_params, "max_tokens": max_tokens},
            )
            generate_time += perf_counter() - start_time
            generated_ids = list(generation.token_ids)
            if len(generated_ids) > max_tokens:
                raise ValueError("Generation returned more tokens than requested")
            if not generated_ids:
                # Keep the terminal reward on the last model-generated token.
                empty_generation = True
                if last_observation_tokens:
                    del response_ids[-last_observation_tokens:]
                    del response_mask[-last_observation_tokens:]
                    if response_logprobs is not None:
                        del response_logprobs[-last_observation_tokens:]
                break
            response_ids.extend(generated_ids)
            response_mask.extend([1] * len(generated_ids))
            logprobs = getattr(generation, "log_probs", None)
            if response_logprobs is not None:
                if logprobs is None and want_probs is None:
                    response_logprobs = None
                elif logprobs is None or len(logprobs) != len(generated_ids):
                    # Never supply invented probabilities for trainable tokens.
                    missing_probs = True
                    response_logprobs.extend([0.0] * len(generated_ids))
                    break
                else:
                    response_logprobs.extend(logprobs)

            generated_text = self.tokenizer.decode(
                generated_ids, skip_special_tokens=False
            )
            action_text = generated_text.rstrip().removesuffix(_TURN_END).rstrip()
            prefilled = opens_thinking and not action_text.lstrip().startswith(
                _THINK_START
            )
            if prefilled:
                action_text = _THINK_START + action_text
            else:
                action_text = action_text.lstrip()
            think_stats = self._think_stats(
                action_text, generated_ids, start_ids, end_ids, prefilled
            )
            if think_stats is not None:
                chars, tokens = think_stats
                think_chars += chars
                think_tokens += tokens
                num_think_blocks += 1
            leaked |= detect_summary_leakage(action_text)
            num_turns += 1
            code = ""
            unclosed_think = False
            format_error = False
            had_traceback = False
            if action_text.startswith(_THINK_START) and _THINK_END not in action_text:
                unclosed_think = True
                unclosed_think_turns += 1
            else:
                code = extract_python_action(action_text).code
            if code:
                start_time = perf_counter()
                try:
                    observation, completed = await _world_call(remote, env.step, code)
                    # SDK execution timeouts can also arrive in an HTTP 200 body.
                    if _EXECUTION_TIMEOUT.fullmatch(observation.strip()):
                        raise TimeoutError(observation)
                except Exception as exc:
                    error = exc
                    observation = str(exc)
                action_time += perf_counter() - start_time
                had_traceback = any(
                    marker in observation for marker in _TRACEBACK_MARKERS
                )
                traceback_turns += int(had_traceback)
            else:
                format_error = True
                format_error_turns += 1
                observation = (
                    "No Python action was executed. Return one fenced Python block."
                )

            hit_context_limit = not completed and len(response_ids) >= budget
            hit_transcript_budget = (
                not completed
                and self.transcript_budget is not None
                and len(prompt_ids) + len(response_ids) >= self.transcript_budget
            )
            hit_wall_clock_limit = (
                not completed
                and self.wall_clock_limit_seconds is not None
                and perf_counter() - rollout_start >= self.wall_clock_limit_seconds
            )
            clipped = False
            observation_ids: list[int] = []
            if not (
                error is not None
                or completed
                or num_turns == self.max_turns
                or hit_context_limit
                or hit_transcript_budget
                or hit_wall_clock_limit
            ):
                observation_ids, clipped = self._observation_ids(
                    observation, generated_text, think_prefill
                )
                if len(response_ids) + len(observation_ids) >= budget:
                    hit_context_limit = True
                    observation_ids = []
                elif (
                    self.transcript_budget is not None
                    and len(prompt_ids) + len(response_ids) + len(observation_ids)
                    >= self.transcript_budget
                ):
                    hit_transcript_budget = True
                    observation_ids = []
            if collect_trace:
                trace_turns.append(
                    {
                        "turn_idx": num_turns - 1,
                        "think": _extract_think_text(action_text),
                        "code": code,
                        "observation": observation,
                        "had_traceback": had_traceback,
                        "observation_truncated": clipped,
                        "unclosed_think": unclosed_think,
                        "format_error": format_error,
                    }
                )
            if (
                error is not None
                or completed
                or num_turns == self.max_turns
                or hit_context_limit
                or hit_transcript_budget
                or hit_wall_clock_limit
            ):
                break
            observation_truncated_turns += int(clipped)
            last_observation_tokens = len(observation_ids)
            response_ids.extend(observation_ids)
            response_mask.extend([0] * len(observation_ids))
            if response_logprobs is not None:
                response_logprobs.extend([0.0] * len(observation_ids))

        start_time = perf_counter()
        result = AppWorldEvalResult(0.0, 0.0, False)
        if error is None and response_ids and not missing_probs:
            try:
                result = await _world_call(remote, env.evaluate)
            except Exception as exc:
                error = exc
        if error is not None or missing_probs:
            # Infrastructure failures must not penalize the sampled prefix.
            response_mask = [0] * len(response_ids)
            completed = False
        if not response_ids:
            # _postprocess indexes the final *attended* response token for rm_scores.
            response_ids = [dummy]
            response_mask = [0]
            if response_logprobs is not None:
                response_logprobs = [0.0]
        metrics = AgentLoopMetrics(
            generate_sequences=generate_time,
            tool_calls=action_time,
            compute_score=perf_counter() - start_time,
        )
        tgc = compute_score("appworld", "", extra_info={"tgc": result.tgc})
        reward_score = compute_score(
            "appworld",
            "",
            extra_info={
                "tgc": result.tgc,
                "unclosed_think_turns": unclosed_think_turns,
            },
            unclosed_think_step_penalty=self.unclosed_think_step_penalty,
            unclosed_think_max_penalty=self.unclosed_think_max_penalty,
        )
        wall_clock_seconds = perf_counter() - rollout_start
        if error is not None:
            stop_reason = (
                "sandbox_timeout"
                if isinstance(error, (httpx.TimeoutException, TimeoutError))
                else "sandbox_error"
            )
            logger.warning("AppWorld %s for %s: %s", stop_reason, task_id, error)
        elif missing_probs:
            stop_reason = "missing_logprobs"
            logger.warning("Missing or misaligned rollout logprobs for %s", task_id)
        elif completed:
            stop_reason = "completed"
        elif empty_generation:
            stop_reason = "empty_generation"
        elif hit_wall_clock_limit:
            stop_reason = "wall_clock_limit"
        elif hit_transcript_budget:
            stop_reason = "transcript_budget"
        elif hit_context_limit:
            stop_reason = "context_limit"
        elif num_turns == self.max_turns:
            stop_reason = "max_turns"
        else:
            stop_reason = "stopped"
        in_budget = not (
            hit_transcript_budget
            or hit_context_limit
            or hit_wall_clock_limit
            or error is not None
            or missing_probs
        )
        extra_fields = {
            "tgc": tgc,
            "sgc": result.sgc,
            "num_turns": num_turns,
            "completed": result.completed,
            "stop_reason": stop_reason,
            # DataProto.concat requires identical keys across generation batches.
            "sandbox_error": str(error) if error is not None else None,
            "error": str(error) if error is not None else None,
            "truncated": not completed
            and (
                hit_context_limit
                or hit_transcript_budget
                or hit_wall_clock_limit
                or num_turns == self.max_turns
            ),
            "hit_max_turns": not completed and num_turns == self.max_turns,
            "hit_context_limit": not completed and hit_context_limit,
            "hit_transcript_budget": not completed and hit_transcript_budget,
            "hit_wall_clock_limit": not completed and hit_wall_clock_limit,
            "in_budget": in_budget,
            "wall_clock_seconds": wall_clock_seconds,
            "observation_truncated_turns": observation_truncated_turns,
            "action_tokens": sum(response_mask),
            "total_response_tokens": len(response_ids),
            "unclosed_think_turns": unclosed_think_turns,
            "format_error_turns": format_error_turns,
            "traceback_turns": traceback_turns,
            "summary_tag_leaked": leaked,
            "task_id": task_id,
            "scenario_id": result.details.get("scenario_id") or scenario_id or task_id,
            "avg_think_chars": think_chars / num_think_blocks
            if num_think_blocks
            else 0.0,
            "avg_think_tokens": think_tokens / num_think_blocks
            if num_think_blocks
            else 0.0,
            "num_think_blocks": num_think_blocks,
        }
        if collect_trace or error is not None:
            trace_record = {
                **extra_fields,
                "experiment_name": getattr(env, "experiment_name", experiment_name),
                "eval_failures": _extract_eval_failures(result.details),
                "turns": trace_turns,
            }
            self._record_rollout(trace_record)
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            reward_score=reward_score,
            metrics=metrics,
            num_turns=num_turns,
            extra_fields=extra_fields,
        )

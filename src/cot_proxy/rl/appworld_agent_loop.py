"""Token-in-token-out rollouts for the Qwen ChatML AppWorld policy."""

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from ..env.action_parser import detect_summary_leakage, extract_python_action
from ..env.appworld_env import BaseAppWorldEnv, create_appworld_env
from ..env.prompts import build_initial_messages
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
        experiment_prefix: str = "rl_rollout",
        experiment_root: str | Path = "outputs/appworld/rl",
        enable_thinking: bool = True,
        prefill_think_start: bool = True,
        include_fewshot: bool = True,
        use_mock: bool = False,
        env_factory: EnvFactory | None = None,
        **verl_kwargs: Any,
    ) -> None:
        if min(max_turns, max_response_tokens_per_turn, max_total_tokens) < 1:
            raise ValueError("AppWorld rollout budgets must be positive")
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
        self.experiment_prefix = experiment_prefix
        self.enable_thinking = enable_thinking
        self.think_prefill = (
            _THINK_PREFILL if enable_thinking and prefill_think_start else ""
        )
        self.include_fewshot = include_fewshot
        self._serialize_worlds = env_factory is None and not use_mock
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
    ) -> list[int]:
        # EOS can be included in the returned model tokens or omitted by the backend.
        if generated_text.endswith(f"{_TURN_END}\n"):
            separator = ""
        elif generated_text.endswith(_TURN_END):
            separator = "\n"
        else:
            separator = f"{_TURN_END}\n"
        return self._encode(
            f"{separator}<|im_start|>user\n{observation}{_TURN_END}\n"
            f"{_ASSISTANT_HEADER}{think_prefill}"
        )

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
    ) -> AgentLoopOutput:
        experiment_name = f"{self.experiment_prefix}_{task_id}_{uuid4().hex[:8]}"
        env = self.env_factory(task_id=task_id, experiment_name=experiment_name)
        try:
            messages = (
                list(raw_prompt)
                if raw_prompt is not None
                else build_initial_messages(env.task_instruction, self.include_fewshot)
            )
            return await self._rollout(env, scenario_id, messages, sampling_params)
        finally:
            env.close()

    async def _rollout(
        self,
        env: BaseAppWorldEnv,
        scenario_id: str | None,
        messages: list[dict[str, str]],
        sampling_params: dict[str, Any],
    ) -> AgentLoopOutput:
        prompt_ids, think_prefill = self._initial_prompt(messages)
        opens_thinking = bool(think_prefill and _THINK_END not in think_prefill)
        prompt_limit = getattr(self.rollout_config, "prompt_length", None)
        if prompt_limit is not None and len(prompt_ids) > prompt_limit:
            raise ValueError(
                f"AppWorld prompt exceeds verl prompt_length={prompt_limit}"
            )
        context_limit = getattr(self.rollout_config, "max_model_len", None)
        total_tokens = min(
            self.max_total_tokens, context_limit or self.max_total_tokens
        )
        response_limit = getattr(self.rollout_config, "response_length", total_tokens)
        budget = min(total_tokens - len(prompt_ids), response_limit)
        start_ids, end_ids = self._encode(_THINK_START), self._encode(_THINK_END)
        response_ids: list[int] = []
        response_mask: list[int] = []
        response_logprobs: list[float] | None = []
        num_turns = 0
        think_chars = think_tokens = num_think_blocks = 0
        leaked = False
        generate_time = action_time = 0.0
        completed = env.task_completed()
        last_observation_tokens = 0
        turn_params = dict(sampling_params)
        requested_cap = turn_params.pop("max_tokens", None)
        max_new_tokens = turn_params.pop("max_new_tokens", None)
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
            not completed and num_turns < self.max_turns and len(response_ids) < budget
        ):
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
                if last_observation_tokens:
                    del response_ids[-last_observation_tokens:]
                    del response_mask[-last_observation_tokens:]
                    if response_logprobs is not None:
                        del response_logprobs[-last_observation_tokens:]
                break
            response_ids.extend(generated_ids)
            response_mask.extend([1] * len(generated_ids))
            logprobs = getattr(generation, "log_probs", None)
            if logprobs is None:
                response_logprobs = None
            elif response_logprobs is not None:
                if len(logprobs) != len(generated_ids):
                    raise ValueError(
                        "Generation log probabilities do not align with token IDs"
                    )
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
            if not action_text.startswith(_THINK_START) or _THINK_END in action_text:
                code = extract_python_action(action_text).code
            if code:
                start_time = perf_counter()
                observation, _ = env.step(code)
                action_time += perf_counter() - start_time
                completed = env.task_completed()
            else:
                observation = (
                    "No Python action was executed. Return one fenced Python block."
                )

            if completed or num_turns == self.max_turns or len(response_ids) >= budget:
                break
            observation_ids = self._observation_ids(
                observation, generated_text, think_prefill
            )
            if len(response_ids) + len(observation_ids) >= budget:
                break
            last_observation_tokens = len(observation_ids)
            response_ids.extend(observation_ids)
            response_mask.extend([0] * len(observation_ids))
            if response_logprobs is not None:
                response_logprobs.extend([0.0] * len(observation_ids))

        start_time = perf_counter()
        result = env.evaluate()
        metrics = AgentLoopMetrics(
            generate_sequences=generate_time,
            tool_calls=action_time,
            compute_score=perf_counter() - start_time,
        )
        tgc = compute_score("appworld", "", extra_info={"tgc": result.tgc})
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs if response_ids else None,
            reward_score=tgc,
            metrics=metrics,
            num_turns=num_turns,
            extra_fields={
                "tgc": tgc,
                "sgc": result.sgc,
                "num_turns": num_turns,
                "completed": result.completed,
                "summary_tag_leaked": leaked,
                "task_id": env.task_id,
                "scenario_id": result.details.get("scenario_id")
                or scenario_id
                or env.task_id,
                "avg_think_chars": think_chars / num_think_blocks
                if num_think_blocks
                else 0.0,
                "avg_think_tokens": think_tokens / num_think_blocks
                if num_think_blocks
                else 0.0,
                "num_think_blocks": num_think_blocks,
            },
        )

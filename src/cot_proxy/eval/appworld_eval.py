"""Run AppWorld evaluation with the same token history as training rollouts."""

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Generic, Protocol, TypeVar
from urllib.parse import urlsplit

import httpx

from ..env.appworld_env import load_task_ids
from ..env.prompts import PromptStyle, TruncationFeedback
from ..rl.appworld_agent_loop import AppWorldAgentLoop, EnvFactory, TokenGeneration
from ..schemas import EvalSummary, EvalTaskResult, write_jsonl


class Generator(Protocol):
    async def generate(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
    ) -> TokenGeneration: ...


class OpenAICompletionGenerator:
    """Use a token-prompt /completions endpoint with the served model's tokenizer.

    Set return_token_ids for vLLM to keep the exact sampled continuation. For
    text-only endpoints, the client encodes the returned continuation once.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        tokenizer: Any,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        return_token_ids: bool = False,
    ) -> None:
        self.client = client
        self.tokenizer = tokenizer
        self.model = model
        self.url = base_url.rstrip("/")
        if not self.url.endswith("/completions"):
            self.url += (
                "/completions" if self.url.endswith("/v1") else "/v1/completions"
            )
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.return_token_ids = return_token_ids

    async def generate(
        self,
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
    ) -> TokenGeneration:
        payload = {
            **sampling_params,
            "model": self.model,
            "prompt": prompt_ids,
            "n": 1,
            "stream": False,
        }
        if self.return_token_ids:
            payload["return_token_ids"] = True
        else:
            payload.setdefault("skip_special_tokens", False)
        response = await self.client.post(self.url, json=payload, headers=self.headers)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        token_ids = choice.get("token_ids")
        if token_ids is None:
            if self.return_token_ids:
                raise ValueError("The completion endpoint did not return token IDs")
            token_ids = self.tokenizer.encode(choice["text"], add_special_tokens=False)
        return TokenGeneration(list(token_ids))


class _CallableGenerator:
    def __init__(self, generate: Callable[..., Awaitable[TokenGeneration]]) -> None:
        self.generate = generate


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_T = TypeVar("_T")


def should_trust_env(urls: Sequence[str]) -> bool:
    """Return False when every target URL points to a loopback interface."""
    cleaned = [url.strip() for url in urls if url and url.strip()]
    if not cleaned:
        return True
    return not all(urlsplit(url).hostname in _LOOPBACK_HOSTS for url in cleaned)


def build_completion_generators(
    client: httpx.AsyncClient,
    tokenizer: Any,
    *,
    model: str,
    base_urls: Sequence[str],
    api_key: str | None = None,
    return_token_ids: bool = False,
) -> list[OpenAICompletionGenerator]:
    """Create one OpenAICompletionGenerator per vLLM completion endpoint."""
    cleaned = [url.strip() for url in base_urls if url and url.strip()]
    if not cleaned:
        raise ValueError("At least one completion base_url is required")
    return [
        OpenAICompletionGenerator(
            client,
            tokenizer,
            model=model,
            base_url=url,
            api_key=api_key,
            return_token_ids=return_token_ids,
        )
        for url in cleaned
    ]


class StickyEndpointPool(Generic[_T]):
    """Assign each rollout to the least-loaded endpoint for all of its turns.

    Bounding total concurrency via an ``asyncio.Semaphore`` while selecting the
    endpoint with the fewest in-flight rollouts (breaking ties by total
    assignments for balanced round-robin) ensures:
    - every turn of a trajectory stays pinned to the same GPU / vLLM KV cache;
    - fast-finishing trajectories immediately free capacity for the next task.
    """

    def __init__(self, items: Sequence[_T], *, concurrency: int) -> None:
        if not items:
            raise ValueError("StickyEndpointPool requires at least one item")
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        self._items = list(items)
        self._semaphore = asyncio.Semaphore(concurrency)
        self._in_flight = [0] * len(self._items)
        self._assigned = [0] * len(self._items)

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_T]:
        async with self._semaphore:
            idx = min(
                range(len(self._items)),
                key=lambda i: (self._in_flight[i], self._assigned[i], i),
            )
            self._in_flight[idx] += 1
            self._assigned[idx] += 1
            try:
                yield self._items[idx]
            finally:
                self._in_flight[idx] -= 1


def _normalize_generator(
    gen: Generator | Callable[..., Awaitable[TokenGeneration]],
) -> Generator:
    return gen if hasattr(gen, "generate") else _CallableGenerator(gen)


def summarize_appworld_results(
    results: Sequence[EvalTaskResult],
    *,
    checkpoint: str,
    split: str,
    think_block_counts: Mapping[str, int] | None = None,
    in_budget_flags: Mapping[str, bool] | None = None,
) -> EvalSummary:
    """Aggregate task success, scenario success, and closed think-block lengths."""
    scenarios: dict[str, list[bool]] = defaultdict(list)
    weights = []
    for result in results:
        scenarios[result.scenario_id or result.task_id].append(result.tgc == 1.0)
        count = (
            think_block_counts.get(result.task_id, 0)
            if think_block_counts is not None
            else result.num_turns
        )
        weights.append(count)
    num_tasks = len(results)
    num_turns = sum(result.num_turns for result in results)
    num_think_blocks = sum(weights)
    in_budget_count = (
        sum(bool(in_budget_flags.get(result.task_id, True)) for result in results)
        if in_budget_flags is not None
        else num_tasks
    )
    think_chars = sum(
        result.avg_think_chars * count for result, count in zip(results, weights)
    )
    think_tokens = sum(
        result.avg_think_tokens * count for result, count in zip(results, weights)
    )
    return EvalSummary(
        checkpoint=checkpoint,
        split=split,
        num_tasks=num_tasks,
        tgc=sum(result.tgc == 1.0 for result in results) / num_tasks
        if num_tasks
        else 0.0,
        sgc=sum(all(successes) for successes in scenarios.values()) / len(scenarios)
        if scenarios
        else 0.0,
        avg_turns=num_turns / num_tasks if num_tasks else 0.0,
        avg_think_tokens=think_tokens / num_think_blocks if num_think_blocks else 0.0,
        summary_leakage_rate=sum(result.summary_tag_leaked for result in results)
        / num_tasks
        if num_tasks
        else 0.0,
        per_task=list(results),
        metadata={
            "avg_think_chars": think_chars / num_think_blocks
            if num_think_blocks
            else 0.0,
            "num_think_blocks": num_think_blocks,
            "num_scenarios": len(scenarios),
            "num_errors": sum(result.error is not None for result in results),
            "in_budget_rate": in_budget_count / num_tasks if num_tasks else 0.0,
        },
    )


def write_appworld_report(summary: EvalSummary, output_dir: str | Path) -> None:
    """Write summary.json and per_task.jsonl under the output directory."""
    output_dir = Path(output_dir)
    write_jsonl(output_dir / "per_task.jsonl", summary.per_task)
    destination = NamedTemporaryFile(
        mode="w", dir=output_dir, encoding="utf-8", newline="\n", delete=False
    )
    temp_path = Path(destination.name)
    try:
        with destination:
            destination.write(
                summary.model_dump_json(indent=2, exclude={"per_task"}) + "\n"
            )
        temp_path.replace(output_dir / "summary.json")
    finally:
        temp_path.unlink(missing_ok=True)


async def evaluate_appworld(
    tokenizer: Any,
    generator: Generator | Callable[..., Awaitable[TokenGeneration]] | None = None,
    *,
    generators: Sequence[Generator | Callable[..., Awaitable[TokenGeneration]]]
    | None = None,
    concurrency: int = 1,
    checkpoint: str,
    split: str = "test_normal",
    task_ids: Sequence[str] | None = None,
    scenario_ids: Mapping[str, str] | None = None,
    sampling_params: Mapping[str, Any] | None = None,
    max_turns: int = 50,
    max_response_tokens_per_turn: int = 8192,
    max_total_tokens: int = 65536,
    transcript_budget: int | None = 40960,
    wall_clock_limit_seconds: float | None = 2400.0,
    enable_thinking: bool = True,
    prefill_think_start: bool = True,
    include_fewshot: bool = True,
    prompt_style: PromptStyle = "default",
    truncation_feedback: TruncationFeedback = "default",
    experiment_root: str | Path = "outputs/appworld/eval",
    use_mock: bool = False,
    env_factory: EnvFactory | None = None,
    limit: int | None = None,
    output_dir: str | Path | None = None,
    remote_environment_urls: Sequence[str] | None = None,
    save_rollouts: bool = True,
) -> EvalSummary:
    """Evaluate one rollout per task on an SDK split or an explicit task list."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if generator is not None and generators is not None:
        raise ValueError("Pass either generator or generators, not both")
    if generators is not None:
        normalized_generators = [_normalize_generator(g) for g in generators]
    elif generator is not None:
        normalized_generators = [_normalize_generator(generator)]
    else:
        raise ValueError("At least one generator must be provided")
    if not normalized_generators:
        raise ValueError("At least one generator must be provided")
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    selected = (
        load_task_ids(split, use_mock=use_mock, limit=limit)
        if task_ids is None
        else list(task_ids[:limit])
    )
    if len(set(selected)) != len(selected):
        raise ValueError("AppWorld evaluation task IDs must be unique")
    capture_traces = output_dir is not None and save_rollouts
    selected_set = set(selected)
    trace_by_task: dict[str, dict[str, Any]] = {}
    extra_traces: list[dict[str, Any]] = []

    def _record_trace(trace: dict[str, Any]) -> None:
        tid = str(trace.get("task_id", ""))
        if tid in selected_set and tid not in trace_by_task:
            trace_by_task[tid] = trace
        else:
            extra_traces.append(trace)

    loops = [
        AppWorldAgentLoop(
            tokenizer=tokenizer,
            server_manager=server,
            max_turns=max_turns,
            max_response_tokens_per_turn=max_response_tokens_per_turn,
            max_total_tokens=max_total_tokens,
            transcript_budget=transcript_budget,
            wall_clock_limit_seconds=wall_clock_limit_seconds,
            enable_thinking=enable_thinking,
            prefill_think_start=prefill_think_start,
            include_fewshot=include_fewshot,
            prompt_style=prompt_style,
            truncation_feedback=truncation_feedback,
            experiment_prefix="eval_rollout",
            experiment_root=experiment_root,
            use_mock=use_mock,
            env_factory=env_factory,
            remote_environment_urls=remote_environment_urls,
            on_rollout=_record_trace if capture_traces else None,
        )
        for server in normalized_generators
    ]
    params = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    if sampling_params is not None:
        params.update(sampling_params)
    results: list[EvalTaskResult] = []
    think_block_counts: dict[str, int] = {}
    in_budget_flags: dict[str, bool] = {}
    if concurrency == 1 and len(loops) == 1:
        loop = loops[0]
        for task_id in selected:
            scenario_id = (scenario_ids or {}).get(task_id)
            output = await loop.run(params, task_id=task_id, scenario_id=scenario_id)
            results.append(EvalTaskResult.model_validate(output.extra_fields))
            think_block_counts[task_id] = output.extra_fields["num_think_blocks"]
            in_budget_flags[task_id] = bool(output.extra_fields.get("in_budget", True))
    else:
        pool = StickyEndpointPool(loops, concurrency=concurrency)

        async def _eval_one(task_id: str) -> tuple[EvalTaskResult, int, bool]:
            scenario_id = (scenario_ids or {}).get(task_id)
            async with pool.acquire() as loop:
                output = await loop.run(
                    params, task_id=task_id, scenario_id=scenario_id
                )
            return (
                EvalTaskResult.model_validate(output.extra_fields),
                int(output.extra_fields["num_think_blocks"]),
                bool(output.extra_fields.get("in_budget", True)),
            )

        triples = await asyncio.gather(*(_eval_one(task_id) for task_id in selected))
        for task_id, (task_result, block_count, in_budget) in zip(selected, triples):
            results.append(task_result)
            think_block_counts[task_id] = block_count
            in_budget_flags[task_id] = in_budget

    summary = summarize_appworld_results(
        results,
        checkpoint=checkpoint,
        split=split,
        think_block_counts=think_block_counts,
        in_budget_flags=in_budget_flags,
    )
    if output_dir is not None:
        write_appworld_report(summary, output_dir)
        if capture_traces:
            ordered_traces = [
                trace_by_task[task_id]
                for task_id in selected
                if task_id in trace_by_task
            ] + extra_traces
            out = Path(output_dir)
            write_jsonl(out / "rollouts.jsonl.gz", ordered_traces)
            bad_cases = [t for t in ordered_traces if float(t.get("tgc", 0.0)) < 1.0]
            write_jsonl(out / "bad_cases.jsonl", bad_cases)
    return summary

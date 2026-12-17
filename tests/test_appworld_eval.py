"""Tests for concurrent AppWorld evaluation, sticky multi-GPU affinity, and CLI flags."""

import asyncio
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cot_proxy.env.appworld_env import MockAppWorldEnv, RemoteAppWorldEnv
from cot_proxy.eval.appworld_eval import (
    StickyEndpointPool,
    build_completion_generators,
    evaluate_appworld,
    should_trust_env,
)
from cot_proxy.rl.appworld_agent_loop import TokenGeneration
from cot_proxy.schemas import read_jsonl

_END = "<|im_end|>"
_ASSISTANT = "<|im_start|>assistant\n"
_COMPLETE = "apis.supervisor.complete_task()"
_TASK_RE = re.compile(r"TASK_TAG=([A-Za-z0-9_-]+)")


def _load_script_module(script_name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _CharTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return list(map(ord, text))

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return "".join(chr(token) for token in ids)

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        return (
            "".join(
                f"<|im_start|>{m['role']}\n{m['content']}{_END}\n" for m in messages
            )
            + _ASSISTANT
            + "<think>\n"
        )


def _turn_tokens(thought: str, code: str) -> TokenGeneration:
    text = f"{thought}</think>\n```python\n{code}\n```{_END}"
    return TokenGeneration(list(map(ord, text)))


class _TaggedMockEnv(MockAppWorldEnv):
    def __init__(self, *, task_id: str, experiment_name: str, **kwargs):
        super().__init__(
            task_id=task_id,
            experiment_name=experiment_name,
            task_instruction=f"Solve TASK_TAG={task_id}",
            **kwargs,
        )


def _extract_task_tag(prompt_ids: list[int]) -> str:
    text = "".join(chr(c) for c in prompt_ids)
    match = _TASK_RE.search(text)
    assert match is not None, f"Missing TASK_TAG in prompt: {text!r}"
    return match.group(1)


@pytest.mark.asyncio
async def test_evaluate_appworld_concurrent_overlaps_and_preserves_order(
    tmp_path: Path,
) -> None:
    task_ids = ["t_slow_fail", "t_med_ok", "t_fast_fail", "t_instant_ok"]
    delays = {
        "t_slow_fail": 0.12,
        "t_med_ok": 0.08,
        "t_fast_fail": 0.04,
        "t_instant_ok": 0.01,
    }
    succeeds = {"t_med_ok", "t_instant_ok"}
    active = 0
    peak_active = 0
    completion_order: list[str] = []
    all_started = asyncio.Event()
    started_count = 0

    async def generate(*, request_id, prompt_ids, sampling_params):
        nonlocal active, peak_active, started_count
        tid = _extract_task_tag(prompt_ids)
        active += 1
        peak_active = max(peak_active, active)
        started_count += 1
        if started_count == len(task_ids):
            all_started.set()
        try:
            await asyncio.wait_for(all_started.wait(), timeout=2.0)
            await asyncio.sleep(delays[tid])
        finally:
            active -= 1
        completion_order.append(tid)
        if tid in succeeds:
            return _turn_tokens(f"solve {tid}", _COMPLETE)
        return _turn_tokens(f"stuck {tid}", "print('noop')")

    summary = await evaluate_appworld(
        _CharTokenizer(),
        generate,
        concurrency=4,
        checkpoint="ckpt-concurrent",
        split="val",
        task_ids=task_ids,
        scenario_ids={tid: f"sc_{tid}" for tid in task_ids},
        env_factory=lambda **kw: _TaggedMockEnv(**kw),
        max_turns=1,
        output_dir=tmp_path,
    )

    assert peak_active == 4
    # Tasks intentionally finished in reverse order, but outputs must match input order.
    assert completion_order != task_ids
    assert [r.task_id for r in summary.per_task] == task_ids
    assert summary.tgc == pytest.approx(0.5)

    per_task_rows = list(read_jsonl(tmp_path / "per_task.jsonl"))
    rollout_rows = list(read_jsonl(tmp_path / "rollouts.jsonl.gz"))
    bad_case_rows = list(read_jsonl(tmp_path / "bad_cases.jsonl"))
    assert [r["task_id"] for r in per_task_rows] == task_ids
    assert [r["task_id"] for r in rollout_rows] == task_ids
    assert [r["task_id"] for r in bad_case_rows] == ["t_slow_fail", "t_fast_fail"]


@pytest.mark.asyncio
async def test_evaluate_appworld_multi_generator_sticky_affinity_and_load_balance() -> (
    None
):
    task_ids = [f"task_{i}" for i in range(6)]
    per_task_generators: dict[str, list[str]] = {tid: [] for tid in task_ids}
    turn_counts: dict[str, int] = {tid: 0 for tid in task_ids}

    class _NamedGenerator:
        def __init__(self, name: str, slow_task: str | None = None) -> None:
            self.name = name
            self.slow_task = slow_task

        async def generate(self, *, request_id, prompt_ids, sampling_params):
            tid = _extract_task_tag(prompt_ids)
            per_task_generators[tid].append(self.name)
            turn_counts[tid] += 1
            await asyncio.sleep(0.08 if tid == self.slow_task else 0.01)
            if turn_counts[tid] < 3:
                return _turn_tokens(f"step {turn_counts[tid]}", f"print({turn_counts[tid]})")
            return _turn_tokens("final", _COMPLETE)

    gen0 = _NamedGenerator("gpu0", slow_task="task_0")
    gen1 = _NamedGenerator("gpu1")

    summary = await evaluate_appworld(
        _CharTokenizer(),
        generators=[gen0, gen1],
        concurrency=2,
        checkpoint="ckpt-multi-gpu",
        split="val",
        task_ids=task_ids,
        env_factory=lambda **kw: _TaggedMockEnv(**kw),
        max_turns=5,
    )

    assert [r.task_id for r in summary.per_task] == task_ids
    assert summary.tgc == pytest.approx(1.0)
    # Every single 3-turn trajectory must stay pinned to ONE generator across all turns.
    for tid in task_ids:
        assert len(per_task_generators[tid]) == 3
        assert len(set(per_task_generators[tid])) == 1
    # Both GPUs were utilized, and the fast GPU took more tasks while gpu0 ran slow task_0.
    assigned_gpu = {tid: per_task_generators[tid][0] for tid in task_ids}
    assert set(assigned_gpu.values()) == {"gpu0", "gpu1"}
    assert sum(g == "gpu1" for g in assigned_gpu.values()) > sum(
        g == "gpu0" for g in assigned_gpu.values()
    )


@pytest.mark.asyncio
async def test_multi_generator_loops_share_remote_env_pool_without_double_lease(
    monkeypatch,
) -> None:
    remote_urls = ["http://127.0.0.1:9101", "http://127.0.0.1:9102"]
    active_by_port: dict[int, str] = {}
    ports_used: set[int] = set()
    peak_active_ports = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal peak_active_ports
        port = request.url.port
        assert port is not None
        data = json.loads(request.content)
        tid = data["task_id"]
        path = request.url.path
        value = None
        if path == "/initialize":
            assert port not in active_by_port, f"Port {port} double-leased!"
            active_by_port[port] = tid
            ports_used.add(port)
            peak_active_ports = max(peak_active_ports, len(active_by_port))
            value = {"instruction": f"Solve TASK_TAG={tid}"}
        else:
            assert active_by_port[port] == tid
            if path == "/task_completed":
                value = False
            elif path == "/execute":
                value = "ok"
            elif path == "/evaluate":
                value = {"success": True}
            elif path == "/close":
                del active_by_port[port]
        return httpx.Response(200, json={"output": value})

    def factory(**kwargs):
        kwargs.pop("experiment_root", None)
        kwargs.pop("max_interactions", None)
        return RemoteAppWorldEnv(**kwargs, transport=httpx.MockTransport(handle))

    monkeypatch.setattr("cot_proxy.rl.appworld_agent_loop.create_appworld_env", factory)

    async def make_gen():
        await asyncio.sleep(0.02)
        return _turn_tokens("done", _COMPLETE)

    summary = await evaluate_appworld(
        _CharTokenizer(),
        generators=[lambda **kw: make_gen(), lambda **kw: make_gen()],
        concurrency=4,
        checkpoint="ckpt-remote",
        split="val",
        task_ids=["r1", "r2", "r3", "r4"],
        remote_environment_urls=remote_urls,
        max_turns=1,
    )
    assert [r.task_id for r in summary.per_task] == ["r1", "r2", "r3", "r4"]
    assert summary.tgc == pytest.approx(1.0)
    assert ports_used == {9101, 9102}
    assert peak_active_ports == 2
    assert not active_by_port


@pytest.mark.asyncio
async def test_evaluate_appworld_input_validation() -> None:
    async def dummy(**kwargs):
        return _turn_tokens("ok", _COMPLETE)

    with pytest.raises(ValueError, match="concurrency"):
        await evaluate_appworld(
            _CharTokenizer(), dummy, concurrency=0, checkpoint="c", task_ids=[]
        )
    with pytest.raises(ValueError, match="not both"):
        await evaluate_appworld(
            _CharTokenizer(), dummy, generators=[dummy], checkpoint="c", task_ids=[]
        )
    with pytest.raises(ValueError, match="At least one generator"):
        await evaluate_appworld(
            _CharTokenizer(), generators=[], checkpoint="c", task_ids=[]
        )
    with pytest.raises(ValueError, match="At least one generator"):
        await evaluate_appworld(_CharTokenizer(), checkpoint="c", task_ids=[])


def test_should_trust_env_and_build_completion_generators() -> None:
    assert should_trust_env(["http://127.0.0.1:8000/v1", "http://localhost:8001/v1"]) is False
    assert should_trust_env(["http://[::1]:8000/v1"]) is False
    assert (
        should_trust_env(["http://127.0.0.1:8000/v1", "https://api.example.com/v1"])
        is True
    )
    assert should_trust_env([]) is True

    client = httpx.AsyncClient()
    gens = build_completion_generators(
        client,
        _CharTokenizer(),
        model="qwen",
        base_urls=[" http://127.0.0.1:8000/v1 ", "http://127.0.0.1:8001"],
        api_key="secret",
        return_token_ids=True,
    )
    assert [g.url for g in gens] == [
        "http://127.0.0.1:8000/v1/completions",
        "http://127.0.0.1:8001/v1/completions",
    ]
    assert all(g.return_token_ids for g in gens)
    assert all(g.headers == {"Authorization": "Bearer secret"} for g in gens)

    with pytest.raises(ValueError, match="At least one"):
        build_completion_generators(
            client, _CharTokenizer(), model="qwen", base_urls=[" ", ""]
        )


def test_sticky_endpoint_pool_validation() -> None:
    with pytest.raises(ValueError, match="at least one item"):
        StickyEndpointPool([], concurrency=1)
    with pytest.raises(ValueError, match="concurrency"):
        StickyEndpointPool(["a"], concurrency=0)


def test_eval_checkpoint_cli_base_urls_and_concurrency_parsing(monkeypatch) -> None:
    mod = _load_script_module("07_eval_checkpoint.py")
    monkeypatch.delenv("VLLM_BASE_URLS", raising=False)
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)

    parser = mod.build_parser()

    # Default single base URL and auto concurrency from remote URLs
    args = parser.parse_args(["--checkpoint", "ckpt"])
    assert mod.resolve_base_urls(args) == ["http://localhost:8000/v1"]
    assert mod.resolve_concurrency(args, []) == 1
    assert mod.resolve_concurrency(args, ["http://127.0.0.1:9000"]) == 1
    assert (
        mod.resolve_concurrency(
            args,
            ["http://127.0.0.1:9000", "http://127.0.0.1:9001", "http://127.0.0.1:9002"],
        )
        == 3
    )

    # Env fallback for VLLM_BASE_URLS
    monkeypatch.setenv(
        "VLLM_BASE_URLS", "http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1"
    )
    assert mod.resolve_base_urls(args) == [
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8001/v1",
    ]

    # Explicit --base-url overrides env var
    args_single = parser.parse_args(
        ["--checkpoint", "ckpt", "--base-url", "http://127.0.0.1:8100/v1"]
    )
    assert mod.resolve_base_urls(args_single) == ["http://127.0.0.1:8100/v1"]

    # Explicit --base-urls and --concurrency override everything
    args_multi = parser.parse_args(
        [
            "--checkpoint",
            "ckpt",
            "--base-urls",
            "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1",
            "--concurrency",
            "12",
        ]
    )
    assert mod.resolve_base_urls(args_multi) == [
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8001/v1",
        "http://127.0.0.1:8002/v1",
    ]
    assert mod.resolve_concurrency(args_multi, ["http://127.0.0.1:9000"]) == 12

    # Invalid concurrency rejected
    with pytest.raises(SystemExit):
        mod.main(["--checkpoint", "ckpt", "--concurrency", "0"])


def test_mine_rl_hard_tasks_cli_base_urls_parsing(monkeypatch) -> None:
    mod = _load_script_module("05b_mine_rl_hard_tasks.py")
    monkeypatch.delenv("VLLM_BASE_URLS", raising=False)
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)

    parser = mod.build_parser()
    args_default = parser.parse_args(["--checkpoint", "ckpt"])
    assert mod.resolve_base_urls(args_default) == ["http://localhost:8000/v1"]

    monkeypatch.setenv(
        "VLLM_BASE_URLS", "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1"
    )
    assert mod.resolve_base_urls(args_default) == [
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8001/v1",
    ]

    args_single = parser.parse_args(
        ["--checkpoint", "ckpt", "--base-url", "http://127.0.0.1:8200/v1"]
    )
    assert mod.resolve_base_urls(args_single) == ["http://127.0.0.1:8200/v1"]

    args_multi = parser.parse_args(
        [
            "--checkpoint",
            "ckpt",
            "--base-urls",
            "http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1",
            "--max-concurrency",
            "16",
        ]
    )
    assert mod.resolve_base_urls(args_multi) == [
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8001/v1",
    ]
    assert args_multi.max_concurrency == 16


@pytest.mark.asyncio
async def test_eval_checkpoint_httpx_client_config_and_multi_gpu_dispatch(
    tmp_path: Path, monkeypatch
) -> None:
    mod = _load_script_module("07_eval_checkpoint.py")
    captured_client_kwargs: dict = {}
    captured_eval_kwargs: dict = {}

    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            captured_client_kwargs.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    async def fake_eval(tokenizer, generator=None, *, generators=None, **kwargs):
        captured_eval_kwargs["generators"] = list(generators or [])
        captured_eval_kwargs.update(kwargs)
        return SimpleNamespace(ok=True)

    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda ckpt: _CharTokenizer())
    )
    monkeypatch.setitem(__import__("sys").modules, "transformers", fake_transformers)
    monkeypatch.setattr(mod.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(mod, "evaluate_appworld", fake_eval)

    parser = mod.build_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "Qwen/Qwen3-8B",
            "--base-urls",
            "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1",
            "--remote-env-urls",
            "http://127.0.0.1:9000,http://127.0.0.1:9001,http://127.0.0.1:9002,http://127.0.0.1:9003",
            "--output-dir",
            str(tmp_path),
            "--return-token-ids",
        ]
    )
    await mod._evaluate(args)

    assert captured_client_kwargs["timeout"] == 300.0
    assert captured_client_kwargs["trust_env"] is False
    limits = captured_client_kwargs["limits"]
    assert limits.max_connections == 64
    assert limits.max_keepalive_connections == 32
    assert captured_eval_kwargs["concurrency"] == 4
    assert len(captured_eval_kwargs["generators"]) == 2
    assert [g.url for g in captured_eval_kwargs["generators"]] == [
        "http://127.0.0.1:8000/v1/completions",
        "http://127.0.0.1:8001/v1/completions",
    ]
    assert captured_eval_kwargs["remote_environment_urls"] == [
        "http://127.0.0.1:9000",
        "http://127.0.0.1:9001",
        "http://127.0.0.1:9002",
        "http://127.0.0.1:9003",
    ]


@pytest.mark.asyncio
async def test_mine_rl_hard_tasks_multi_gpu_sticky_rollouts(
    tmp_path: Path, monkeypatch
) -> None:
    mod = _load_script_module("05b_mine_rl_hard_tasks.py")
    captured_client_kwargs: dict = {}
    ports_by_rollout: dict[str, list[int]] = {}
    turns_by_rollout: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        assert port is not None
        payload = json.loads(request.content)
        prompt_text = "".join(chr(c) for c in payload["prompt"])
        match = re.search(r"ROLLOUT_ID=([A-Za-z0-9_:-]+)", prompt_text)
        assert match is not None
        rid = match.group(1)
        ports_by_rollout.setdefault(rid, []).append(port)
        turns_by_rollout[rid] = turns_by_rollout.get(rid, 0) + 1
        if turns_by_rollout[rid] < 2:
            text = f"step 1</think>\n```python\nprint(1)\n```{_END}"
        else:
            text = f"done</think>\n```python\n{_COMPLETE}\n```{_END}"
        return httpx.Response(200, json={"choices": [{"text": text}]})

    real_async_client = httpx.AsyncClient

    def fake_async_client(**kwargs):
        captured_client_kwargs.update(kwargs)
        return real_async_client(transport=httpx.MockTransport(handler), **kwargs)

    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda ckpt: _CharTokenizer())
    )
    monkeypatch.setitem(__import__("sys").modules, "transformers", fake_transformers)
    monkeypatch.setattr(mod.httpx, "AsyncClient", fake_async_client)

    def env_factory(task_id: str, experiment_name: str, **kwargs):
        return MockAppWorldEnv(
            task_id=task_id,
            experiment_name=experiment_name,
            task_instruction=f"Solve ROLLOUT_ID={experiment_name}",
        )

    monkeypatch.setattr(
        "cot_proxy.rl.appworld_agent_loop.create_appworld_env", env_factory
    )

    parser = mod.build_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "Qwen/Qwen3-8B",
            "--base-urls",
            "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1",
            "--rollouts-per-task",
            "2",
            "--max-concurrency",
            "4",
            "--output-dir",
            str(tmp_path),
        ]
    )
    rows = await mod._run_multi_rollout_probe(args, ["task_a", "task_b"])
    assert len(rows) == 4
    assert [(r["task_id"], r["rollout_idx"]) for r in rows] == [
        ("task_a", 0),
        ("task_a", 1),
        ("task_b", 0),
        ("task_b", 1),
    ]
    assert all(r["tgc"] == 1.0 and r["num_turns"] == 2 for r in rows)
    assert captured_client_kwargs["timeout"] == 300.0
    assert captured_client_kwargs["trust_env"] is False
    assert captured_client_kwargs["limits"].max_connections == 64
    assert captured_client_kwargs["limits"].max_keepalive_connections == 32
    # All 4 rollouts ran 2 turns each, pinned to 1 GPU endpoint across turns, distributed across both ports.
    assert len(ports_by_rollout) == 4
    used_ports = set()
    for ports in ports_by_rollout.values():
        assert len(ports) == 2
        assert len(set(ports)) == 1
        used_ports.add(ports[0])
    assert used_ports == {8000, 8001}


@pytest.mark.asyncio
async def test_evaluate_appworld_defaults_top_k_20_fewshot_and_in_budget_rate() -> None:
    seen_sampling: list[dict] = []
    seen_prompts: list[str] = []

    async def generate(*, request_id, prompt_ids, sampling_params):
        seen_sampling.append(dict(sampling_params))
        prompt_text = "".join(chr(c) for c in prompt_ids)
        seen_prompts.append(prompt_text)
        tid = _extract_task_tag(prompt_ids)
        if tid == "t_ok":
            return _turn_tokens("done", _COMPLETE)
        return _turn_tokens("long reasoning " * 10, "print('loop')")

    summary = await evaluate_appworld(
        _CharTokenizer(),
        generate,
        checkpoint="ckpt-table9",
        split="test_normal",
        task_ids=["t_ok", "t_over"],
        env_factory=lambda **kw: _TaggedMockEnv(**kw),
        max_turns=3,
        transcript_budget=10600,
    )
    assert seen_sampling[0]["temperature"] == 0.6
    assert seen_sampling[0]["top_p"] == 0.95
    assert seen_sampling[0]["top_k"] == 20
    # Default include_fewshot=True includes the LOOP 1-shot Spotify demo.
    assert "How many playlists do I have in Spotify?" in seen_prompts[0]
    assert summary.metadata["in_budget_rate"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_eval_checkpoint_cli_table9_overrides_forwarded(
    tmp_path: Path, monkeypatch
) -> None:
    mod = _load_script_module("07_eval_checkpoint.py")
    captured: dict = {}

    async def fake_eval(tokenizer, generator=None, *, generators=None, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(ok=True)

    monkeypatch.setattr(mod, "evaluate_appworld", fake_eval)
    parser = mod.build_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            "Qwen/Qwen3-4B-Thinking-2507",
            "--use-mock",
            "--output-dir",
            str(tmp_path),
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--top-k",
            "40",
            "--max-turns",
            "25",
            "--max-response-tokens-per-turn",
            "4096",
            "--max-total-tokens",
            "40960",
            "--transcript-budget",
            "32768",
            "--no-fewshot",
        ]
    )
    await mod._evaluate(args)
    assert captured["sampling_params"] == {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
    }
    assert captured["max_turns"] == 25
    assert captured["max_response_tokens_per_turn"] == 4096
    assert captured["max_total_tokens"] == 40960
    assert captured["transcript_budget"] == 32768
    assert captured["include_fewshot"] is False

    # Passing --transcript-budget 0 disables the budget (None).
    captured.clear()
    args_disabled = parser.parse_args(
        [
            "--checkpoint",
            "Qwen/Qwen3-4B-Thinking-2507",
            "--use-mock",
            "--output-dir",
            str(tmp_path),
            "--transcript-budget",
            "0",
        ]
    )
    await mod._evaluate(args_disabled)
    assert captured["transcript_budget"] is None
    assert captured["include_fewshot"] is True
    assert captured["prompt_style"] == "default"
    assert captured["truncation_feedback"] == "default"


def test_overflow_guard_prompt_and_actionable_truncation() -> None:
    from cot_proxy.env.prompts import (
        OBSERVATION_TRUNCATION_ACTIONABLE_MESSAGE,
        build_initial_messages,
        resolve_truncation_marker,
        truncate_observation_by_tokens,
    )

    default_msgs = build_initial_messages("Find top song.", include_fewshot=True)
    guarded_msgs = build_initial_messages(
        "Find top song.", include_fewshot=True, prompt_style="overflow_guard"
    )
    assert [m["role"] for m in guarded_msgs] == [m["role"] for m in default_msgs]
    assert guarded_msgs[-1] == default_msgs[-1]
    key_idx = next(
        i
        for i, m in enumerate(default_msgs)
        if m["content"].startswith("**Key instructions**:")
    )
    assert "(9) Execution output is limited to 3,000 tokens" not in default_msgs[key_idx]["content"]
    assert "(9) Execution output is limited to 3,000 tokens" in guarded_msgs[key_idx]["content"]

    marker = resolve_truncation_marker("actionable")
    assert marker == OBSERVATION_TRUNCATION_ACTIONABLE_MESSAGE
    tok = _CharTokenizer()
    clipped, was_clipped = truncate_observation_by_tokens(
        "x" * 1000, tok, 350, use_loop_format=True, marker=marker
    )
    assert was_clipped is True
    assert "[OUTPUT TRUNCATED at 3000 tokens]" in clipped
    assert len(tok.encode(f"Output:\n```\n{clipped}\n```")) <= 350



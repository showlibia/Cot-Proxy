import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest
import torch

from cot_proxy.env.appworld_env import MockAppWorldEnv, RemoteAppWorldEnv
from cot_proxy.env.prompts import (
    OBSERVATION_TRUNCATION_MESSAGE,
    format_appworld_observation,
)
from cot_proxy.eval.appworld_eval import OpenAICompletionGenerator, evaluate_appworld
from cot_proxy.eval.kl_drift import compute_holdout_kl_drift
from cot_proxy.eval.single_turn_hooks import (
    SingleTurnConfig,
    build_evalscope_command,
    build_lm_eval_command,
    parse_single_turn_results,
)
from cot_proxy.rl.appworld_agent_loop import AppWorldAgentLoop, TokenGeneration
from cot_proxy.rl.reward import (
    compute_batch_rewards,
    compute_score,
    filter_all_same_groups,
)
from cot_proxy.schemas import ReplayRecord, read_jsonl

_END = "<|im_end|>"
_ASSISTANT = "<|im_start|>assistant\n"
_COMPLETE = "apis.supervisor.complete_task()"


class RecordingTokenizer:
    """Character tokenizer with alternate IDs that decode to the same text."""

    def __init__(self, think_suffix="<think>\n"):
        self.think_suffix = think_suffix
        self.encoded = []
        self.decoded = []
        self.templates = []

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        self.encoded.append(text)
        return list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        self.decoded.append(list(ids))
        return "".join(chr(token % 0x110000) for token in ids)

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        assert not tokenize and add_generation_prompt
        self.templates.append((messages, enable_thinking))
        return (
            "".join(
                f"<|im_start|>{msg['role']}\n{msg['content']}{_END}\n"
                for msg in messages
            )
            + _ASSISTANT
            + self.think_suffix
        )


def generated(text):
    # Model history must retain this original ID if text is decoded for parsing.
    ids = list(map(ord, text))
    ids[0] += 0x110000
    return TokenGeneration(ids, log_probs=[-0.5] * len(ids))


def turn(thought, code):
    return f"{thought}</think>\n```python\n{code}\n```{_END}"


class RecordingServer:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.requests = []

    async def generate(self, *, request_id, prompt_ids, sampling_params):
        self.requests.append((request_id, prompt_ids, sampling_params.copy()))
        result = next(self.turns)
        if isinstance(result, Exception):
            raise result
        return result


class ObservedEnv(MockAppWorldEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs, script=["first observation"])
        self.evaluated = False

    def evaluate(self):
        self.evaluated = True
        return super().evaluate()


@pytest.mark.asyncio
async def test_rollout_preserves_token_history_and_mask():
    tokenizer = RecordingTokenizer(think_suffix="<think>\n\n</think>\n")
    first_text = turn("\n```python\ncomplete_task()\n```\n", "print('query')")
    first, second = generated(first_text), generated(turn("finish", _COMPLETE))
    server = RecordingServer(first, second)
    environments = []

    def factory(**kwargs):
        env = ObservedEnv(**kwargs)
        environments.append(env)
        return env

    loop = AppWorldAgentLoop(
        tokenizer=tokenizer, server_manager=server, env_factory=factory
    )
    messages = [{"role": "user", "content": "Use the supplied task prompt."}]
    sampling = {"temperature": 0.6, "max_tokens": 256}
    output = await loop.run(
        sampling,
        raw_prompt=messages,
        extra_info={"task_id": "id", "scenario_id": "group"},
    )
    initial_prompt = (
        f"<|im_start|>user\nUse the supplied task prompt.{_END}\n{_ASSISTANT}<think>\n"
    )
    formatted_obs = format_appworld_observation("first observation")
    observation = f"\n<|im_start|>user\n{formatted_obs}{_END}\n{_ASSISTANT}<think>\n"
    observation_ids = list(map(ord, observation))
    first_request, second_request = server.requests
    assert first_request[0] != second_request[0]
    assert first_request[1] == output.prompt_ids == list(map(ord, initial_prompt))
    assert second_request[1] == output.prompt_ids + first.token_ids + observation_ids
    assert first_request[2] == second_request[2] == sampling
    assert tokenizer.templates == [(messages, True)]
    assert tokenizer.decoded == [first.token_ids, second.token_ids]
    assert tokenizer.encoded == [
        initial_prompt,
        "<think>",
        "</think>",
        formatted_obs,
        observation,
    ]
    assert output.response_ids == first.token_ids + observation_ids + second.token_ids
    assert output.response_mask == (
        [1] * len(first.token_ids)
        + [0] * len(observation_ids)
        + [1] * len(second.token_ids)
    )
    assert len(output.response_ids) == len(output.response_mask)
    assert output.response_logprobs == (
        first.log_probs + [0.0] * len(observation_ids) + second.log_probs
    )
    assert (
        output.reward_score
        == compute_score("appworld", "", extra_info=output.extra_fields)
        == 1.0
    )
    assert output.num_turns == 2
    assert output.extra_fields["scenario_id"] == "group"
    assert output.extra_fields["completed"] is True
    assert output.extra_fields["action_tokens"] == len(first.token_ids) + len(
        second.token_ids
    )
    assert output.extra_fields["total_response_tokens"] == len(output.response_ids)
    assert not output.extra_fields["truncated"]
    assert output.extra_fields["summary_tag_leaked"] is False
    env = environments[0]
    assert env.call_history == ["print('query')", _COMPLETE]
    assert env.evaluated and env.closed
    assert env.experiment_name.startswith("rl_rollout_id_")


@pytest.mark.asyncio
async def test_rollout_closes_environment_on_generation_error():
    env = ObservedEnv(task_id="bad", experiment_name="bad")
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(RuntimeError("generator broke")),
        env_factory=lambda **_: env,
    )
    with pytest.raises(RuntimeError, match="generator broke"):
        await loop.run({}, task_id="bad")
    assert env.closed
    assert not env.evaluated


@pytest.mark.asyncio
async def test_max_turn_failure_is_binary_and_rollouts_are_isolated():
    environments = []

    def factory(**kwargs):
        env = ObservedEnv(**kwargs)
        environments.append(env)
        return env

    failed_turn = generated(turn("try", "print('noop')"))
    server = RecordingServer(failed_turn, failed_turn)
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=server,
        env_factory=factory,
        max_turns=1,
    )
    for _ in range(2):
        output = await loop.run({}, task_id="id")
        assert (
            output.reward_score
            == compute_score("appworld", "", extra_info=output.extra_fields)
            == 0.0
        )
        assert output.num_turns == 1
        assert output.extra_fields["completed"] is False
        assert output.extra_fields["truncated"] and output.extra_fields["hit_max_turns"]
        assert not output.extra_fields["hit_context_limit"]
        assert output.response_mask == [1] * len(failed_turn.token_ids)
    assert environments[0].experiment_name != environments[1].experiment_name
    assert all(env.evaluated and env.closed for env in environments)


@pytest.mark.asyncio
async def test_context_limit_and_unclosed_thinking():
    messages = [{"role": "user", "content": "one"}]
    tokenizer = RecordingTokenizer()
    prompt = f"<|im_start|>user\none{_END}\n{_ASSISTANT}<think>\n"
    truncated = generated("\n```python\ncomplete_task()\n```\n")
    env = ObservedEnv(task_id="id", experiment_name="id")
    server = RecordingServer(truncated)
    loop = AppWorldAgentLoop(
        tokenizer=tokenizer,
        server_manager=server,
        env_factory=lambda **_: env,
        max_total_tokens=len(prompt) + len(truncated.token_ids),
    )
    output = await loop.run({}, task_id="id", raw_prompt=messages)
    assert server.requests[0][2]["max_tokens"] == len(truncated.token_ids)
    assert output.response_ids == truncated.token_ids
    assert output.reward_score == 0.0
    assert output.extra_fields["num_think_blocks"] == 0
    assert output.extra_fields["truncated"] and output.extra_fields["hit_context_limit"]
    assert (
        output.extra_fields["unclosed_think_turns"]
        == output.extra_fields["format_error_turns"]
        == 1
    )
    assert output.response_mask == [1] * len(truncated.token_ids)
    assert not env.call_history
    assert env.evaluated and env.closed


@pytest.mark.asyncio
async def test_truncated_observation_and_injected_delimiters_fit_budget():
    first = generated(turn("inspect", "print(1)").removesuffix(_END))
    last = generated(turn("done", _COMPLETE))
    lines = "\n".join(f"line {i:03d}: payload value" for i in range(40))
    env = MockAppWorldEnv("task", "exp", script=[lines])
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(first, last),
        env_factory=lambda **_: env,
        max_observation_tokens=120,
    )
    output = await loop.run({}, task_id="task")
    injected_slice = output.response_ids[len(first.token_ids) : -len(last.token_ids)]
    injected_text = "".join(chr(t) for t in injected_slice)
    assert injected_text.startswith(f"{_END}\n<|im_start|>user\nOutput:\n```\n")
    assert injected_text.endswith(
        f"{OBSERVATION_TRUNCATION_MESSAGE}\n```{_END}\n{_ASSISTANT}<think>\n"
    )
    # Must cut cleanly at a line boundary rather than mid-line.
    body = injected_text.split("Output:\n```\n", 1)[1].split(
        OBSERVATION_TRUNCATION_MESSAGE, 1
    )[0]
    assert body == "line 000: payload value"
    wrapped = format_appworld_observation(body + OBSERVATION_TRUNCATION_MESSAGE)
    assert len(wrapped) <= 120
    assert output.response_mask == [1] * len(first.token_ids) + [0] * len(
        injected_slice
    ) + [1] * len(last.token_ids)
    assert output.extra_fields["observation_truncated_turns"] == 1
    assert not output.extra_fields["truncated"]
    assert output.reward_score == 1

    # Tiny-budget fallback (0-shot) still fits and uses shorter marker.
    env_tiny = MockAppWorldEnv("task", "exp", script=["x" * 5000])
    loop_tiny = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(first, last),
        env_factory=lambda **_: env_tiny,
        max_observation_tokens=32,
        include_fewshot=False,
    )
    output_tiny = await loop_tiny.run({}, task_id="task")
    marker = "\n[output truncated]"
    observation = "x" * (32 - len(marker)) + marker
    injected = f"{_END}\n<|im_start|>user\n{observation}{_END}\n{_ASSISTANT}<think>\n"
    assert (
        output_tiny.response_ids
        == first.token_ids + list(map(ord, injected)) + last.token_ids
    )
    assert output_tiny.extra_fields["observation_truncated_turns"] == 1


@pytest.mark.asyncio
async def test_observation_would_exhaust_context():
    first = generated(turn("inspect", "print(1)"))
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(first),
        use_mock=True,
        max_total_tokens=200,
    )
    out = await loop.run(
        {}, task_id="id", raw_prompt=[{"role": "user", "content": "x" * 70}]
    )
    assert out.extra_fields["hit_context_limit"] and out.extra_fields["truncated"]
    assert out.response_ids == first.token_ids
    assert out.response_mask == [1] * len(first.token_ids)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad,unclosed",
    [
        ("reason</think>\nI don't have an action.", 0),
        ("\n```python\ncomplete_task()\n```", 1),
    ],
)
async def test_malformed_turn_receives_masked_feedback_and_can_recover(bad, unclosed):
    first, final = generated(bad), generated(turn("done", _COMPLETE))
    env = ObservedEnv(task_id="task", experiment_name="exp")
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(first, final),
        env_factory=lambda **_: env,
    )
    out = await loop.run({}, task_id="task")
    feedback = slice(len(first.token_ids), -len(final.token_ids))
    assert "No Python action was executed" in "".join(
        map(chr, out.response_ids[feedback])
    )
    assert out.response_mask[: len(first.token_ids)] == [1] * len(first.token_ids)
    assert set(out.response_mask[feedback]) == {0}
    assert out.extra_fields["unclosed_think_turns"] == unclosed
    assert out.extra_fields["format_error_turns"] == 1
    assert env.call_history == [_COMPLETE] and out.reward_score == 1


@pytest.mark.asyncio
async def test_pool_shares_leases_across_sample_instances_and_recovers(monkeypatch):
    urls = ["http://127.0.0.1:9010", "http://127.0.0.1:9011"]
    monkeypatch.setenv("APPWORLD_ENV_URLS", ", ".join(urls + urls[:1]))
    monkeypatch.setenv("APPWORLD_ENV_URL", "http://unused")
    owner_thread = threading.get_ident()
    active = {}
    visited = set()
    # Concurrent initialize calls require both non-blocking I/O and two leases.
    started = threading.Barrier(2, timeout=5)

    def handle(request):
        assert threading.get_ident() != owner_thread
        port = request.url.port
        data = json.loads(request.content)
        task = data["task_id"]
        path = request.url.path
        value = None
        if path == "/initialize":
            assert port not in active
            active[port] = task
            visited.add(port)
            if task != "retry":
                started.wait()
            value = {"instruction": task}
        else:
            assert active[port] == task
            if path == "/task_completed":
                value = False
            elif path == "/execute":
                value = "ok"
            elif path == "/evaluate":
                value = {"success": True}
            elif path == "/close":
                del active[port]
        return httpx.Response(200, json={"output": value})

    def factory(**kwargs):
        kwargs.pop("experiment_root")
        return RemoteAppWorldEnv(**kwargs, transport=httpx.MockTransport(handle))

    monkeypatch.setattr("cot_proxy.rl.appworld_agent_loop.create_appworld_env", factory)

    async def run(task, answer):
        agent = AppWorldAgentLoop(
            tokenizer=RecordingTokenizer(),
            server_manager=RecordingServer(answer),
            max_turns=1,
        )
        return await agent.run({}, task_id=task)

    ok = generated(turn("ok", "print(1)"))
    results = await asyncio.gather(
        run("fail", RuntimeError("model failed")),
        run("ok", ok),
        run("retry", ok),
        return_exceptions=True,
    )
    assert str(results[0]) == "model failed"
    assert results[1].reward_score == results[2].reward_score == 1
    assert visited == {9010, 9011} and not active


@pytest.mark.asyncio
async def test_cancelled_remote_initialize_closes_before_reuse(monkeypatch):
    event_loop = asyncio.get_running_loop()
    initializing = asyncio.Event()
    finish_init = threading.Event()
    events = []

    class Env(MockAppWorldEnv):
        def close(self):
            events.append(("close", self.task_id))
            super().close()

    def factory(task_id, experiment_name, remote_environment_url, **kwargs):
        assert remote_environment_url == "http://localhost:9000"
        events.append(("init", task_id))
        if task_id == "first":
            event_loop.call_soon_threadsafe(initializing.set)
            assert finish_init.wait(5)
        return Env(task_id, experiment_name)

    monkeypatch.setattr("cot_proxy.rl.appworld_agent_loop.create_appworld_env", factory)
    monkeypatch.setenv("APPWORLD_ENV_URLS", "http://unused")
    agent = AppWorldAgentLoop(
        remote_environment_urls=["http://localhost:9000"],
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(generated(turn("done", _COMPLETE))),
    )
    first = asyncio.create_task(agent.run({}, task_id="first"))
    await asyncio.wait_for(initializing.wait(), 5)
    first.cancel()
    second = asyncio.create_task(agent.run({}, task_id="second"))
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.sleep(0)
    finish_init.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert (await asyncio.wait_for(second, 5)).reward_score == 1
    assert events == [
        ("init", "first"),
        ("close", "first"),
        ("init", "second"),
        ("close", "second"),
    ]


def _bash():
    if os.name == "nt":
        git_exec = subprocess.check_output(["git", "--exec-path"], text=True).strip()
        return str(Path(git_exec).parents[2] / "bin/bash.exe")
    return "bash"


def _clean_stage2_env(**overrides):
    env = dict(os.environ)
    for key in (
        "MAX_PROMPT_LENGTH",
        "CHECKPOINT_ROOT",
        "TRAIN_BATCH_SIZE",
        "GEN_BATCH_SIZE",
        "N_ROLLOUTS",
        "FILTER_GROUPS",
        "ROLLOUT_GPU_MEM_UTIL",
        "RL_LOGGER",
        "PROJECT_NAME",
        "EXPERIMENT_NAME",
        "SWANLAB_API_KEY",
        "SWANLAB_MODE",
        "SWANLAB_LOG_DIR",
        "SWANLAB_PROJ_NAME",
        "WANDB_API_KEY",
        "WANDB_MODE",
    ):
        env.pop(key, None)
    env["PYTHON_BIN"] = Path(sys.executable).as_posix()
    env.update(overrides)
    return env


@pytest.mark.parametrize(
    "algorithm,n,low,high,kl,agg,filter_groups",
    [
        ("dapo", 8, 0.2, 0.28, 0.001, "token-mean", True),
        ("canopy", 32, 0.2, 0.2, 0.0001, "token-mean", False),
        ("grpo", 16, 0.2, 0.2, 0.001, "token-mean", True),
        ("rloo", 6, 1 - 1 / 1.1, 0.1, 0.0, "seq-mean-token-mean", False),
    ],
)
def test_stage2_launcher_overrides(algorithm, n, low, high, kl, agg, filter_groups):
    env = _clean_stage2_env(
        ALGORITHM=algorithm,
        CONFIG_PATH="configs/rl_appworld_dapo.yaml",
        TRAIN_BATCH_SIZE="12",
        MAX_PROMPT_LENGTH="1500",
        APPWORLD_ENV_URLS="http://localhost:9000,http://localhost:9001",
    )
    output = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=env,
        text=True,
    )
    cfg = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.splitlines())
    }
    actor = "actor_rollout_ref.actor."
    rollout = "actor_rollout_ref.rollout."
    assert (
        cfg[rollout + "max_model_len"]
        == cfg["data.max_prompt_length"] + cfg["data.max_response_length"]
    )
    assert cfg[rollout + "n"] == n and cfg[rollout + "agent.num_workers"] == 1
    assert cfg["algorithm.adv_estimator"] == ("rloo" if algorithm == "rloo" else "grpo")
    assert cfg[actor + "ppo_epochs"] == 1 and cfg[actor + "ppo_mini_batch_size"] == 12
    assert cfg[actor + "clip_ratio_low"] == pytest.approx(low)
    assert cfg[actor + "clip_ratio_high"] == high
    assert cfg[actor + "kl_loss_coef"] == kl and cfg[actor + "use_kl_loss"] == bool(kl)
    assert (
        cfg[actor + "kl_loss_type"] == "low_var_kl"
        and cfg[actor + "entropy_coeff"] == 0
    )
    assert cfg[actor + "loss_agg_mode"] == agg
    assert cfg["algorithm.norm_adv_by_std_in_grpo"] == (
        algorithm not in ("rloo", "grpo")
    )
    assert cfg.get("algorithm.filter_groups.enable", False) is filter_groups
    assert cfg["trainer.logger"] == ["console", "swanlab"]
    assert cfg["trainer.project_name"] == "cot-proxy-appworld"
    assert cfg["trainer.experiment_name"] == algorithm
    assert cfg[rollout + "gpu_memory_utilization"] == pytest.approx(0.6)
    assert cfg[rollout + "top_k"] == 20
    assert cfg[rollout + "val_kwargs.do_sample"] is True
    assert cfg[rollout + "val_kwargs.temperature"] == pytest.approx(
        0.9 if algorithm == "canopy" else 0.8
    )
    assert cfg[rollout + "val_kwargs.top_p"] == pytest.approx(0.95)
    assert cfg[rollout + "val_kwargs.top_k"] == 20
    assert cfg[actor + "entropy_from_logits_with_chunking"] is True
    assert cfg[rollout + "enable_chunked_prefill"] is True
    assert cfg["++" + rollout + "engine_kwargs.vllm.enable_prefix_caching"] is True
    assert cfg["++" + rollout + "engine_kwargs.vllm.enable_chunked_prefill"] is True
    assert "++ray_kwargs.ray_init.runtime_env.env_vars.SWANLAB_API_KEY" not in cfg


def test_stage2_launcher_env_overrides_n_rollouts_and_filter_groups():
    env = _clean_stage2_env(
        ALGORITHM="grpo",
        N_ROLLOUTS="24",
        FILTER_GROUPS="false",
        ROLLOUT_GPU_MEM_UTIL="0.55",
    )
    output = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=env,
        text=True,
    )
    cfg = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.splitlines())
    }
    assert cfg["actor_rollout_ref.rollout.n"] == 24
    assert cfg["actor_rollout_ref.rollout.gpu_memory_utilization"] == pytest.approx(
        0.55
    )
    assert "algorithm.filter_groups.enable" not in cfg

    bad_env = _clean_stage2_env(ALGORITHM="grpo", ROLLOUT_GPU_MEM_UTIL="1.5")
    bad_result = subprocess.run(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_result.returncode != 0
    assert "ROLLOUT_GPU_MEM_UTIL" in bad_result.stderr


def test_stage2_launcher_logger_and_tracking_env_overrides():
    env = _clean_stage2_env(
        ALGORITHM="grpo",
        RL_LOGGER="console,tensorboard",
        PROJECT_NAME="custom-proj",
        EXPERIMENT_NAME="grpo-exp-1",
        SWANLAB_MODE="local",
        SWANLAB_API_KEY="test-swanlab-key",
        SWANLAB_LOG_DIR="outputs/swanlog",
        SWANLAB_PROJ_NAME="fallback-proj",
        WANDB_MODE="offline",
        WANDB_API_KEY="test-wandb-key",
    )
    output = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=env,
        text=True,
    )
    cfg = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.splitlines())
    }
    ray_env = "++ray_kwargs.ray_init.runtime_env.env_vars."
    assert cfg["trainer.logger"] == ["console", "tensorboard"]
    assert cfg["trainer.project_name"] == "custom-proj"
    assert cfg["trainer.experiment_name"] == "grpo-exp-1"
    assert cfg[ray_env + "SWANLAB_MODE"] == "local"
    assert cfg[ray_env + "SWANLAB_API_KEY"] == "test-swanlab-key"
    assert cfg[ray_env + "SWANLAB_LOG_DIR"] == "outputs/swanlog"
    assert cfg[ray_env + "SWANLAB_PROJ_NAME"] == "fallback-proj"
    assert cfg[ray_env + "WANDB_MODE"] == "offline"
    assert cfg[ray_env + "WANDB_API_KEY"] == "test-wandb-key"

    fallback_env = _clean_stage2_env(
        ALGORITHM="dapo",
        SWANLAB_PROJ_NAME="swanlab-only-proj",
    )
    fallback_out = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=fallback_env,
        text=True,
    )
    fallback_cfg = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in fallback_out.splitlines())
    }
    assert fallback_cfg["trainer.project_name"] == "swanlab-only-proj"
    assert fallback_cfg[ray_env + "SWANLAB_PROJ_NAME"] == "swanlab-only-proj"
    assert ray_env + "SWANLAB_API_KEY" not in fallback_cfg


@pytest.mark.parametrize("bad_logger", ["console,unknown", "bogus", ""])
def test_stage2_launcher_rejects_invalid_rl_logger(bad_logger):
    env = _clean_stage2_env(ALGORITHM="dapo", RL_LOGGER=bad_logger)
    result = subprocess.run(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "RL_LOGGER" in result.stderr


@pytest.mark.parametrize(
    "script",
    [
        "06_train_rl_verl_dapo.sh",
        "06a_start_appworld_pool.sh",
        "07a_start_vllm_pool.sh",
    ],
)
def test_stage2_bash_syntax_and_lf(script):
    path = Path("scripts", script)
    assert b"\r" not in path.read_bytes()
    subprocess.run([_bash(), "-n", path.as_posix()], check=True)


def test_vllm_pool_launcher_flags_and_validation():
    script_text = Path("scripts/07a_start_vllm_pool.sh").read_text(encoding="utf-8")
    assert "--enable-prefix-caching" in script_text
    assert "--enable-chunked-prefill" in script_text
    assert "--enforce-eager" not in script_text
    assert "export VLLM_BASE_URLS=" in script_text

    env = dict(os.environ)
    env.pop("GPUS", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["MODEL_PATH"] = "Qwen/Qwen3-8B"
    missing = subprocess.run(
        [_bash(), "scripts/07a_start_vllm_pool.sh"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing.returncode == 2
    assert "GPUS" in missing.stderr

    bad_gpu = subprocess.run(
        [_bash(), "scripts/07a_start_vllm_pool.sh"],
        env={**env, "GPUS": "0,bad"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_gpu.returncode == 2
    assert "Invalid GPU index" in bad_gpu.stderr


@pytest.mark.asyncio
async def test_empty_next_generation_leaves_reward_on_last_generated_token():
    first = generated(turn("try", "print(1)"))
    server = RecordingServer(first, TokenGeneration([]))
    env = MockAppWorldEnv(
        task_id="id", experiment_name="id", outcomes={"id": (1.0, 1.0)}
    )
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=server,
        env_factory=lambda **_: env,
    )
    output = await loop.run({}, task_id="id")
    assert len(server.requests[1][1]) > len(output.prompt_ids) + len(first.token_ids)
    assert output.response_ids == first.token_ids
    assert output.response_mask == [1] * len(first.token_ids)
    assert output.response_logprobs == first.log_probs
    assert output.reward_score == 1.0
    assert output.extra_fields["completed"] is False
    assert env.closed


@pytest.mark.asyncio
async def test_optional_thinking_prefill_and_missing_assistant_eos():
    first = TokenGeneration(list(map(ord, turn("x", "print(1)").removesuffix(_END))))
    second = TokenGeneration(list(map(ord, f"<think>{turn('y', _COMPLETE)}")))
    server = RecordingServer(first, second)
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=server,
        prefill_think_start=False,
        use_mock=True,
    )
    output = await loop.run({}, task_id="id")
    prompt = "".join(map(chr, output.prompt_ids))
    assert prompt.endswith(_ASSISTANT)
    formatted_obs = format_appworld_observation("Execution successful.")
    turn_boundary = (
        f"{_END}\n<|im_start|>user\n{formatted_obs}{_END}\n{_ASSISTANT}"
    )
    assert server.requests[1][1] == output.prompt_ids + first.token_ids + list(
        map(ord, turn_boundary)
    )
    assert output.reward_score == 1.0


def test_reward_validation_and_dapo_filter():
    values = [1, 0.0, 0.5, 2, "1", float("nan"), None]
    records = [
        {
            "data_source": "appworld",
            "solution_str": "<summary>",
            "extra_info": {"tgc": value},
        }
        for value in values
    ]
    assert compute_batch_rewards(records) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert compute_score("appworld", _COMPLETE, ground_truth=1.0) == 0.0
    assert filter_all_same_groups(
        {"easy": [1.0] * 8, "hard": [0.0] * 8, "mixed": [1.0, 0.0], "empty": []}
    ) == {"mixed": [1.0, 0.0]}


@pytest.mark.asyncio
async def test_appworld_eval_scenario_groups_leakage_lengths_and_reports(tmp_path):
    emits_summary = turn("ab", _COMPLETE).replace(
        "</think>\n", "</think>\n<summary>proxy</summary>\n"
    )
    server = RecordingServer(
        generated(emits_summary),
        generated(turn("cd", "print('<summary>')")),
        generated(turn("efgh", "print(2)")),
        generated(turn("i", _COMPLETE)),
    )
    summary = await evaluate_appworld(
        RecordingTokenizer(),
        server.generate,
        checkpoint="test-checkpoint",
        split="dev",
        task_ids=["a-1", "a-2", "b-1"],
        scenario_ids={"a-1": "a", "a-2": "a", "b-1": "b"},
        use_mock=True,
        max_turns=2,
        output_dir=tmp_path,
    )
    assert summary.tgc == pytest.approx(2 / 3)
    assert summary.sgc == 0.5
    assert summary.avg_turns == pytest.approx(4 / 3)
    assert summary.avg_think_tokens == pytest.approx(9 / 4)
    assert summary.metadata["avg_think_chars"] == pytest.approx(9 / 4)
    assert summary.summary_leakage_rate == pytest.approx(1 / 3)
    per_task = list(read_jsonl(tmp_path / "per_task.jsonl"))
    assert [task["scenario_id"] for task in per_task] == ["a", "a", "b"]
    assert [task["summary_tag_leaked"] for task in per_task] == [True, False, False]
    assert [task["avg_think_tokens"] for task in per_task] == [2.0, 3.0, 1.0]
    report = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert report["sgc"] == summary.sgc
    assert report["split"] == "dev"


@pytest.mark.parametrize("return_token_ids", [True, False])
@pytest.mark.asyncio
async def test_openai_generator_reuses_vllm_tokens_or_encodes_returned_text(
    return_token_ids,
):
    tokenizer = RecordingTokenizer()

    def handler(request):
        assert request.url.path == "/v1/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        assert payload["prompt"] == [1, 2, 3]
        assert payload["max_tokens"] == 8
        if return_token_ids:
            assert payload["return_token_ids"] is True
            assert "skip_special_tokens" not in payload
            return httpx.Response(
                200, json={"choices": [{"token_ids": [99], "text": "unused"}]}
            )
        assert payload["skip_special_tokens"] is False
        return httpx.Response(200, json={"choices": [{"text": "ok"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        generator = OpenAICompletionGenerator(
            client,
            tokenizer,
            model="student",
            base_url="https://example.test/v1",
            api_key="test-key",
            return_token_ids=return_token_ids,
        )
        output = await generator.generate(
            request_id="id", prompt_ids=[1, 2, 3], sampling_params={"max_tokens": 8}
        )
    assert output.token_ids == ([99] if return_token_ids else list(map(ord, "ok")))


class TinyModel(torch.nn.Module):
    def __init__(self, changed_position, changed_logits):
        super().__init__()
        self.changed_position = changed_position
        self.register_buffer("changed_logits", torch.tensor(changed_logits))

    def forward(self, input_ids):
        logits = torch.zeros((*input_ids.shape, len(self.changed_logits)))
        logits[:, self.changed_position] = self.changed_logits
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("chunk_size", [1, 2, 512])
def test_holdout_kl_is_causal_and_in_millinats(chunk_size):
    tokenizer = RecordingTokenizer()
    record = ReplayRecord(
        sample_id="sample",
        source="local",
        prompt="Question",
        response="ABC",
        split="holdout",
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Question"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    prefill = "<think>\n"
    init = TinyModel(len(prompt.removesuffix(prefill)) - 1, [0.0, 0.0])
    tuned = TinyModel(len(prompt.removesuffix(prefill)) - 1, [1.75, -0.25]).eval()
    assert (
        compute_holdout_kl_drift(init, init, tokenizer, [record], chunk_size=chunk_size)
        == 0.0
    )
    drift = compute_holdout_kl_drift(
        init, tuned, tokenizer, [record], chunk_size=chunk_size
    )
    log_initial = init.changed_logits.log_softmax(dim=-1)
    log_tuned = tuned.changed_logits.log_softmax(dim=-1)
    reference = (log_initial.exp() * (log_initial - log_tuned)).sum().item()
    assert drift > 0
    assert drift == pytest.approx(reference * 1000 / len(prefill + record.response))
    prefixed = record.model_copy(update={"response": prefill + record.response})
    assert (
        compute_holdout_kl_drift(
            init, tuned, tokenizer, [prefixed], chunk_size=chunk_size
        )
        == drift
    )
    assert init.training and not tuned.training


def test_single_turn_command_builders_and_result_parsers(tmp_path):
    config = SingleTurnConfig(
        model="experiment checkpoint",
        output_path=tmp_path,
        benchmarks=("AIME25", "IFEval", "MMLU-Pro"),
        generation_config={"max_tokens": 32768, "temperature": 0.6, "do_sample": True},
    )
    evalscope = build_evalscope_command(config)
    scope_names = evalscope[
        evalscope.index("--datasets") + 1 : evalscope.index("--work-dir")
    ]
    assert scope_names == ["aime25", "ifeval", "mmlu_pro"]
    assert (
        json.loads(evalscope[evalscope.index("--generation-config") + 1])["max_tokens"]
        == 32768
    )
    lm_eval = build_lm_eval_command(config)
    assert lm_eval[:2] == ["lm-eval", "run"]
    assert lm_eval[lm_eval.index("--tasks") + 1] == "aime25,ifeval,mmlu_pro"
    assert "max_gen_toks=32768" in lm_eval
    assert "pretrained=experiment checkpoint" in lm_eval
    result_file = tmp_path / "result.json"
    result_file.write_text(
        json.dumps(
            {
                "results": {
                    "leaderboard_mmlu_pro": {"acc,none": 0.6, "acc_stderr,none": 0.02}
                }
            }
        )
    )
    assert parse_single_turn_results(result_file) == {"mmlu_pro": {"acc,none": 0.6}}
    assert parse_single_turn_results(
        {
            "dataset_name": "aime25",
            "score": 0.5,
            "metrics": [
                {"name": "acc", "score": 0.5},
                {
                    "identity": {
                        "name": "exact_match",
                        "aggregation": "pass_at_k",
                        "dimensions": {"k": 4},
                    },
                    "score": 0.75,
                },
            ],
        }
    ) == {"aime25": {"score": 0.5, "acc": 0.5, "exact_match:pass_at_k[k=4]": 0.75}}


@pytest.mark.asyncio
async def test_transcript_budget_and_wall_clock_limits_and_in_budget_flag(monkeypatch):
    first = generated(turn("step 1", "print(1)"))
    second = generated(turn("step 2", _COMPLETE))
    messages = [{"role": "user", "content": "Short prompt."}]
    prompt_len = len(f"<|im_start|>user\nShort prompt.{_END}\n{_ASSISTANT}<think>\n")

    # 1) Exhaust transcript_budget after turn 1 while still below max_total_tokens.
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(first, second),
        use_mock=True,
        max_total_tokens=2000,
        transcript_budget=prompt_len + len(first.token_ids),
    )
    out = await loop.run({}, task_id="tb_1", raw_prompt=messages)
    assert out.num_turns == 1
    assert out.extra_fields["stop_reason"] == "transcript_budget"
    assert out.extra_fields["hit_transcript_budget"] is True
    assert out.extra_fields["hit_context_limit"] is False
    assert out.extra_fields["in_budget"] is False
    assert out.extra_fields["truncated"] is True

    # 2) max_turns without exhausting transcript/context/wall-clock stays in_budget=True.
    loop_turns = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(first),
        use_mock=True,
        max_turns=1,
        max_total_tokens=2000,
        transcript_budget=1500,
    )
    out_turns = await loop_turns.run({}, task_id="mt_1", raw_prompt=messages)
    assert out_turns.extra_fields["stop_reason"] == "max_turns"
    assert out_turns.extra_fields["in_budget"] is True

    # 3) Wall-clock limit stops rollout cleanly with stop_reason='wall_clock_limit'.
    clock = iter([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 12.0])
    monkeypatch.setattr(
        "cot_proxy.rl.appworld_agent_loop.perf_counter", lambda: next(clock, 12.5)
    )
    loop_wc = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(first, second),
        use_mock=True,
        max_total_tokens=2000,
        wall_clock_limit_seconds=5.0,
    )
    out_wc = await loop_wc.run({}, task_id="wc_1", raw_prompt=messages)
    assert out_wc.num_turns == 1
    assert out_wc.extra_fields["stop_reason"] == "wall_clock_limit"
    assert out_wc.extra_fields["hit_wall_clock_limit"] is True
    assert out_wc.extra_fields["in_budget"] is False


@pytest.mark.asyncio
async def test_loop_passes_env_task_metadata_and_qwen3_template_preserves_demo_and_think():
    # Mirrors Qwen/Qwen3-4B-Thinking-2507 chat_template logic: demo assistant turns
    # before the final user message never get <think> injected, while the generation
    # prompt appends <|im_start|>assistant\n<think>\n and append-only rollout history
    # preserves all student <think>...</think> blocks across turns.
    class Qwen3ThinkingTemplateTokenizer(RecordingTokenizer):
        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking
        ):
            assert not tokenize and add_generation_prompt
            last_query_idx = max(
                i for i, m in enumerate(messages) if m["role"] == "user"
            )
            parts = []
            for idx, msg in enumerate(messages):
                if msg["role"] == "assistant" and idx > last_query_idx:
                    parts.append(
                        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{msg['content']}{_END}\n"
                    )
                else:
                    parts.append(
                        f"<|im_start|>{msg['role']}\n{msg['content']}{_END}\n"
                    )
            return "".join(parts) + "<|im_start|>assistant\n<think>\n"

    env = MockAppWorldEnv(
        "t_meta",
        "exp",
        task_instruction="Count my Venmo transactions.",
        task_metadata={
            "supervisor": {
                "first_name": "Joyce",
                "last_name": "Weaver",
                "email": "joyce-weav@gmail.com",
                "phone_number": "3155673041",
            },
            "date": "2023-05-18T12:00:00",
        },
        script=["3 transactions"],
    )
    t1 = generated(turn("step one thought", "print('check')"))
    t2 = generated(turn("step two thought", _COMPLETE))
    server = RecordingServer(t1, t2)
    tokenizer = Qwen3ThinkingTemplateTokenizer()
    loop = AppWorldAgentLoop(
        tokenizer=tokenizer,
        server_manager=server,
        env_factory=lambda **_: env,
    )
    out = await loop.run({}, task_id="t_meta")
    prompt_text = "".join(chr(c) for c in out.prompt_ids)
    # Exact 1 <think> opener at the end of the prompt; 0 injected into the 10 demo turns.
    assert prompt_text.count("<think>") == 1
    assert prompt_text.endswith("<|im_start|>assistant\n<think>\n")
    assert "Today's date is: 2023-05-18T12:00:00" in prompt_text
    assert "Joyce Weaver" in prompt_text
    assert "Task: Count my Venmo transactions." in prompt_text

    # Turn 2 request retains turn 1's full <think>...</think> block intact.
    turn2_prompt = "".join(chr(c % 0x110000) for c in server.requests[1][1])
    assert "step one thought</think>" in turn2_prompt
    assert "Output:\n```\n3 transactions\n```" in turn2_prompt
    assert out.reward_score == 1.0


def test_compute_score_capped_unclosed_think_discount():
    # Pure binary default (step_penalty=0) stays unchanged.
    assert (
        compute_score(
            "appworld", "", extra_info={"tgc": 1.0, "unclosed_think_turns": 3}
        )
        == 1.0
    )
    # Passing rollout discounted by 0.05 per unclosed turn, capped at 0.20.
    for unclosed, expected in [(0, 1.0), (1, 0.95), (2, 0.90), (4, 0.80), (9, 0.80)]:
        score = compute_score(
            "appworld",
            "",
            extra_info={"tgc": 1.0, "unclosed_think_turns": unclosed},
            unclosed_think_step_penalty=0.05,
            unclosed_think_max_penalty=0.20,
        )
        assert score == pytest.approx(expected)
    # Failing rollout ALWAYS gets 0.0 regardless of unclosed turns.
    for unclosed in (0, 1, 5):
        score = compute_score(
            "appworld",
            "",
            extra_info={"tgc": 0.0, "unclosed_think_turns": unclosed},
            unclosed_think_step_penalty=0.05,
            unclosed_think_max_penalty=0.20,
        )
        assert score == 0.0


@pytest.mark.asyncio
async def test_agent_loop_applies_unclosed_think_discount_only_to_reward_score():
    import yaml

    env = MockAppWorldEnv("t_disc", "exp", script=[])
    # Turn 1 omits </think>; Turn 2 closes </think> and completes task cleanly.
    t1 = generated(f"drafting code\n```python\nprint(1)\n```{_END}")
    t2 = generated(turn("finish", _COMPLETE))
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(t1, t2),
        env_factory=lambda **_: env,
        include_fewshot=False,
        unclosed_think_step_penalty=0.05,
        unclosed_think_max_penalty=0.20,
    )
    out = await loop.run({}, task_id="t_disc")
    assert out.extra_fields["tgc"] == 1.0
    assert out.extra_fields["unclosed_think_turns"] == 1
    assert out.reward_score == pytest.approx(0.95)

    # Agent loop YAML ships with the Dr.GRPO capped discount enabled for RL.
    yaml_agents = yaml.safe_load(
        Path("configs/agent_loop_appworld.yaml").read_text(encoding="utf-8")
    )
    assert yaml_agents[0]["unclosed_think_step_penalty"] == pytest.approx(0.05)
    assert yaml_agents[0]["unclosed_think_max_penalty"] == pytest.approx(0.20)


def test_stage2_launcher_defaults_max_prompt_length_and_checkpoint_root():
    env = _clean_stage2_env(ALGORITHM="grpo")
    output = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=env,
        text=True,
    )
    cfg = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.splitlines())
    }
    assert cfg["data.max_prompt_length"] == 6144
    assert cfg["data.max_response_length"] == 32768
    assert cfg["actor_rollout_ref.rollout.max_model_len"] == 38912
    assert cfg["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] == 38912
    assert Path(cfg["trainer.default_local_dir"]).as_posix() == "checkpoints/rl/grpo"

    override_env = _clean_stage2_env(
        ALGORITHM="grpo",
        MAX_PROMPT_LENGTH="4096",
        CHECKPOINT_ROOT="custom_ckpts/rl_v2",
    )
    override_out = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=override_env,
        text=True,
    )
    override_cfg = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in override_out.splitlines())
    }
    assert override_cfg["data.max_prompt_length"] == 4096
    assert override_cfg["actor_rollout_ref.rollout.max_model_len"] == 36864
    assert override_cfg["actor_rollout_ref.actor.ppo_max_token_len_per_gpu"] == 36864
    assert (
        Path(override_cfg["trainer.default_local_dir"]).as_posix()
        == "custom_ckpts/rl_v2/grpo"
    )

    bad_env = _clean_stage2_env(ALGORITHM="grpo", MAX_PROMPT_LENGTH="0")
    bad_result = subprocess.run(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_result.returncode != 0
    assert "MAX_PROMPT_LENGTH" in bad_result.stderr


@pytest.mark.asyncio
async def test_agent_loop_forwards_rollout_top_k_for_sampling_but_not_greedy():
    server = RecordingServer(generated(turn("ok", _COMPLETE)))
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=server,
        env_factory=lambda **_: MockAppWorldEnv("t_topk", "exp", script=[]),
        include_fewshot=False,
    )
    loop.rollout_config = SimpleNamespace(top_k=20)
    await loop.run({"temperature": 0.8, "top_p": 0.95}, task_id="t_topk")
    assert server.requests[0][2]["top_k"] == 20

    # Greedy (temperature=0) leaves top_k unset; explicit top_k is preserved.
    greedy_server = RecordingServer(generated(turn("ok", _COMPLETE)))
    loop.server_manager = greedy_server
    await loop.run({"temperature": 0, "top_p": 1.0}, task_id="t_topk")
    assert "top_k" not in greedy_server.requests[0][2]

    explicit_server = RecordingServer(generated(turn("ok", _COMPLETE)))
    loop.server_manager = explicit_server
    await loop.run({"temperature": 0.8, "top_k": 50}, task_id="t_topk")
    assert explicit_server.requests[0][2]["top_k"] == 50


@pytest.mark.parametrize("logprobs", [False, True])
@pytest.mark.parametrize(
    "stage,exception,reason",
    [
        ("open", httpx.ReadTimeout("init"), "sandbox_timeout"),
        ("task_completed", OSError("status"), "sandbox_error"),
        ("step", httpx.RemoteProtocolError("reset"), "sandbox_error"),
        ("step", TimeoutError("execute"), "sandbox_timeout"),
        ("evaluate", ValueError("invalid JSON"), "sandbox_error"),
        ("evaluate", httpx.ReadTimeout("eval"), "sandbox_timeout"),
    ],
)
async def test_sandbox_faults_keep_verl_batch_contract(
    stage, exception, reason, logprobs, tmp_path, caplog
):
    records = []
    tokenizer = RecordingTokenizer()
    tokenizer.eos_token_id = 42
    path = tmp_path / "trace.jsonl"
    answer = generated(turn("done", _COMPLETE))
    server = RecordingServer(answer, answer)
    closed = []

    def fail(*args):
        raise exception

    class World(ObservedEnv):
        def close(self):
            closed.append(self.task_id)
            super().close()
            if self.task_id == "bad":
                raise RuntimeError("teardown also broke")

    def factory(**kwargs):
        if kwargs["task_id"] == "bad" and stage == "open":
            fail()
        env = World(**kwargs)
        if env.task_id == "bad":
            setattr(env, stage, fail)
        return env

    loop = AppWorldAgentLoop(
        tokenizer=tokenizer,
        server_manager=server,
        env_factory=factory,
        rollout_log_path=path,
        on_rollout=records.append,
    )
    params = {"logprobs": logprobs}
    prompt = [{"role": "user", "content": "hello"}]
    failed = await loop.run(params, task_id="bad", scenario_id="g", raw_prompt=prompt)
    ok = await loop.run(params, task_id="good", raw_prompt=prompt)
    assert failed.prompt_ids == ok.prompt_ids
    assert failed.extra_fields.keys() == ok.extra_fields.keys()
    assert failed.reward_score == failed.extra_fields["tgc"] == 0.0
    assert failed.extra_fields["sandbox_error"] == str(exception)
    assert failed.extra_fields["stop_reason"] == reason
    assert failed.extra_fields["scenario_id"] == "g"
    assert failed.extra_fields["action_tokens"] == 0
    assert ok.reward_score == 1 and ok.extra_fields["sandbox_error"] is None
    assert failed.response_mask == [0] * len(failed.response_ids)
    if stage in ("open", "task_completed"):
        assert failed.response_ids == [42] and failed.num_turns == 0
        assert failed.response_logprobs == ([0.0] if logprobs else None)
    else:
        assert failed.response_ids == answer.token_ids and failed.num_turns == 1
        assert records[0]["turns"][0]["code"] == _COMPLETE
    assert closed == (["good"] if stage == "open" else ["bad", "good"])
    assert reason in caplog.text
    assert len(records) == 2 and list(read_jsonl(path)) == [records[0]]
    # Exercise both possible first rows of v0.7.0 _postprocess.
    for rows in ([failed, ok], [ok, failed]):
        width = max(len(row.response_ids) for row in rows)
        indices = torch.tensor([len(row.response_ids) - 1 for row in rows])
        assert indices.min() >= 0
        scores = torch.zeros(2, width)
        scores[torch.arange(2), indices] = torch.tensor(
            [row.reward_score for row in rows]
        )
        assert scores.sum() == 1
        if rows[0].response_logprobs is not None:
            padded = []
            for row in rows:
                assert len(row.response_logprobs) == len(row.response_ids)
                padded.append(
                    torch.tensor(
                        row.response_logprobs + [0.0] * (width - len(row.response_ids))
                    )
                )
            assert logprobs and torch.stack(padded).shape == (2, width)
        else:
            assert not logprobs and rows[1].response_logprobs is None


@pytest.mark.parametrize("failures", [1, 3])
async def test_remote_init_retry_bounded_and_lease_released(monkeypatch, failures):
    attempts = []
    backoffs = []
    url = "http://localhost:9000"

    async def sleep(delay):
        backoffs.append(delay)

    def factory(task_id, experiment_name, remote_environment_url, **kwargs):
        attempts.append(remote_environment_url)
        if len(attempts) <= failures:
            raise httpx.ConnectError("restarting")
        return ObservedEnv(task_id=task_id, experiment_name=experiment_name)

    monkeypatch.setattr("cot_proxy.rl.appworld_agent_loop.create_appworld_env", factory)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    answer = generated(turn("done", _COMPLETE))
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(answer, answer),
        remote_environment_urls=[url],
    )
    output = await loop.run({"logprobs": False}, task_id="task")
    assert backoffs == [0.25, 0.5][:failures]
    assert attempts == [url] * min(failures + 1, 3)
    if failures == 3:
        assert output.prompt_ids and output.response_mask == [0]
        assert output.extra_fields["sandbox_error"] == "restarting"
    else:
        assert output.reward_score == 1.0
    assert (await asyncio.wait_for(loop.run({}, task_id="next"), 3)).reward_score == 1.0


async def test_failed_port_does_not_drain_waiting_samples(monkeypatch):
    seen = []

    def factory(task_id, experiment_name, remote_environment_url, **kwargs):
        seen.append(remote_environment_url)
        if remote_environment_url.endswith("9000"):
            raise httpx.ReadTimeout("stalled")
        return ObservedEnv(task_id=task_id, experiment_name=experiment_name)

    monkeypatch.setattr("cot_proxy.rl.appworld_agent_loop.create_appworld_env", factory)
    answer = generated(turn("done", _COMPLETE))
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(answer, answer),
        remote_environment_urls=["http://localhost:9000", "http://localhost:9001"],
    )
    for expected in [0, 1, 1]:
        output = await loop.run({}, task_id="id")
        assert output.reward_score == expected
    assert [url[-1] for url in seen] == ["0", "1", "1"]


async def test_teardown_only_failure_keeps_score_and_log_io_is_best_effort(
    tmp_path, caplog
):
    class World(ObservedEnv):
        def close(self):
            raise httpx.ReadTimeout("wedged")

    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(generated(turn("done", _COMPLETE))),
        env_factory=World,
        rollout_log_path=tmp_path,
        rollout_log_mode="all",
    )
    output = await loop.run({}, task_id="ok")
    assert (
        output.reward_score == 1 and output.extra_fields["stop_reason"] == "completed"
    )
    assert "teardown failed" in caplog.text and "Could not append" in caplog.text


@pytest.mark.parametrize("mode", ["overlong", "empty", "missing", "short", "bounded"])
async def test_pad_safe_lengths_and_unusable_generation(mode):
    answer = generated(turn("ok", _COMPLETE))
    if mode == "empty":
        answer = TokenGeneration([])
    elif mode == "missing":
        answer.log_probs = None
    elif mode == "short":
        answer.log_probs = [-0.5]
    server = RecordingServer(answer)
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(), server_manager=server, use_mock=True
    )
    limit = 8 if mode == "overlong" else 128
    width = max(len(answer.token_ids), 1)
    loop.rollout_config = SimpleNamespace(
        prompt_length=limit,
        response_length=width,
        max_model_len=256,
        calculate_log_probs=True,
    )
    out = await loop.run(
        {}, task_id="id", raw_prompt=[{"role": "user", "content": "hi"}]
    )
    assert 0 < len(out.prompt_ids) <= limit
    assert (
        0
        < len(out.response_ids)
        == len(out.response_mask)
        == len(out.response_logprobs)
        <= width
    )
    if mode == "bounded":
        assert server.requests[0][2]["max_tokens"] == width
        assert out.reward_score == 1.0
    else:
        assert not any(out.response_mask) and out.reward_score == 0.0
        if mode == "overlong":
            assert not server.requests and out.extra_fields["hit_context_limit"]
        elif mode == "empty":
            assert out.extra_fields["stop_reason"] == "empty_generation"
        else:
            assert out.extra_fields["stop_reason"] == "missing_logprobs"


@pytest.mark.parametrize("count", [float("nan"), float("inf"), 1.5, True, -1])
def test_bad_unclosed_counts_never_raise_or_discount(count):
    assert (
        compute_score(
            "appworld",
            "",
            extra_info={"tgc": 1, "unclosed_think_turns": count},
            unclosed_think_step_penalty=0.05,
        )
        == 1
    )


def test_stage2_frequency_overrides():
    env = _clean_stage2_env(ALGORITHM="grpo", SAVE_FREQ="3", TEST_FREQ="-1")
    output = subprocess.check_output(
        [_bash(), "scripts/06_train_rl_verl_dapo.sh", "--print-overrides"],
        env=env,
        text=True,
    )
    assert "trainer.save_freq=3\n" in output and "trainer.test_freq=-1\n" in output


async def test_native_appworld_timeout_stops_without_replaying_or_scoring():
    message = "Execution failed. Traceback:\nExecution timed out after 60 seconds."
    world = MockAppWorldEnv("id", "exp", script=[message], outcomes={"id": (1, 1)})
    server = RecordingServer(generated(turn("try", "print(1)")))
    loop = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=server,
        env_factory=lambda **_: world,
    )
    output = await loop.run({"logprobs": True}, task_id="id")
    assert output.extra_fields["stop_reason"] == "sandbox_timeout"
    assert output.extra_fields["sandbox_error"] == message
    assert not any(output.response_mask) and output.reward_score == 0
    assert world.call_history == ["print(1)"] and world.closed


async def test_cancelled_call_with_late_http_failure_remains_cancelled(monkeypatch):
    started = asyncio.Event()
    finish = threading.Event()
    loop = asyncio.get_running_loop()

    def factory(**kwargs):
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(5)
        raise httpx.ReadTimeout("late")

    monkeypatch.setattr("cot_proxy.rl.appworld_agent_loop.create_appworld_env", factory)
    agent = AppWorldAgentLoop(
        tokenizer=RecordingTokenizer(),
        server_manager=RecordingServer(),
        remote_environment_urls=["http://localhost:9000"],
    )
    pending = asyncio.create_task(agent.run({}, task_id="first"))
    await asyncio.wait_for(started.wait(), 5)
    pending.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, 5)


def test_dapo_overlay_preserves_mask_and_drops_entire_invalid_groups(
    tmp_path, monkeypatch
):
    # Exercise the launcher's actual source patch against a tiny v0.7.0 recipe.
    import importlib.util

    recipe = tmp_path / "dapo"
    recipe.mkdir()
    source = (
        "class Trainer:\n"
        "    def filter_batch(batch, new_batch, kept_prompt_uids):\n"
        '        batch.batch["response_mask"] = compute_response_mask(batch)\n'
        "        num_prompt_in_batch = 0\n"
        "        for epoch in range(1):\n"
        "            for step in range(1):\n"
        "                if new_batch:\n"
        "                    if kept_prompt_uids:\n"
        "                        num_prompt_in_batch += len(kept_prompt_uids)\n"
        "        return kept_prompt_uids, num_prompt_in_batch\n"
    )
    trainer = recipe / "dapo_ray_trainer.py"
    trainer.write_text(source, encoding="utf-8")
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda _: SimpleNamespace(origin=str(recipe / "main_dapo.py")),
    )
    monkeypatch.setenv("PYTHONPATH", "src")
    checked = []

    def run(command, env):
        overlay = Path(env["PYTHONPATH"].split(os.pathsep)[0])
        namespace = {}
        exec(
            (overlay / "recipe/dapo/dapo_ray_trainer.py").read_text(encoding="utf-8"),
            namespace,
        )
        batch = SimpleNamespace(batch={"response_mask": [1, 0]})
        new = SimpleNamespace(
            non_tensor_batch={
                "uid": ["broken", "broken", "ok", "ok", "flat", "flat"],
                "action_tokens": [8, 0, 1, 2, 1, 1],
            }
        )
        assert namespace["Trainer"].filter_batch(batch, new, ["broken", "ok"]) == (
            ["ok"],
            1,
        )
        assert namespace["Trainer"].filter_batch(batch, new, ["broken"]) == ([], 0)
        assert batch.batch["response_mask"] == [1, 0]
        checked.append(True)
        return 0

    monkeypatch.setattr(subprocess, "call", run)
    launcher = Path("scripts/06_train_rl_verl_dapo.sh").read_text(encoding="utf-8")
    overlay = launcher.rsplit("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    with pytest.raises(SystemExit) as exit_info:
        exec(overlay, {})
    assert exit_info.value.code == 0 and checked
    assert trainer.read_text(encoding="utf-8") == source


@pytest.mark.parametrize(
    "key,value",
    [
        ("APPWORLD_MAX_RSS_MB", "0"),
        ("WATCHDOG_INTERVAL", "0.0"),
        ("CLEANUP_GRACE_SECONDS", "-1"),
    ],
)
def test_invalid_pool_config_fails_before_launch(key, value):
    result = subprocess.run(
        [_bash(), "scripts/06a_start_appworld_pool.sh", "1"],
        env=dict(os.environ, APPWORLD_BIN="unused", **{key: value}),
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 2 and not result.stdout and key in result.stderr

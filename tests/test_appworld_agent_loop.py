import json
from types import SimpleNamespace

import httpx
import pytest
import torch

from cot_proxy.env.appworld_env import MockAppWorldEnv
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
    observation = f"\n<|im_start|>user\nfirst observation{_END}\n{_ASSISTANT}<think>\n"
    observation_ids = list(map(ord, observation))
    first_request, second_request = server.requests
    assert first_request[0] != second_request[0]
    assert first_request[1] == output.prompt_ids == list(map(ord, initial_prompt))
    assert second_request[1] == output.prompt_ids + first.token_ids + observation_ids
    assert first_request[2] == second_request[2] == sampling
    assert tokenizer.templates == [(messages, True)]
    assert tokenizer.decoded == [first.token_ids, second.token_ids]
    assert tokenizer.encoded == [initial_prompt, "<think>", "</think>", observation]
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
    assert not env.call_history
    assert env.evaluated and env.closed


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
    turn_boundary = (
        f"{_END}\n<|im_start|>user\nExecution successful.{_END}\n{_ASSISTANT}"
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
            return httpx.Response(
                200, json={"choices": [{"token_ids": [99], "text": "unused"}]}
            )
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

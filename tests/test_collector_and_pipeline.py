import json
from dataclasses import replace
from threading import Barrier

import httpx
import pyarrow.parquet as pq
import pytest

from cot_proxy.data import (
    AppWorldTaskPrompt,
    OODReplayConfig,
    SimpleWhitespaceTokenizer,
    build_ood_replay,
    build_rl_dataset,
    format_replay_sample,
    format_trajectory,
)
from cot_proxy.env.appworld_env import MockAppWorldEnv
from cot_proxy.schemas import ReplayRecord, TrajectoryRecord, read_jsonl
from cot_proxy.teacher import (
    AppWorldTeacherCollector,
    CollectorConfig,
    ResponsesAPIClient,
    ResponsesClientConfig,
)
from cot_proxy.teacher import collector as collector_module


def _client(respond):
    config = ResponsesClientConfig(
        "https://relay.example/v1", "", "teacher", max_retries=0
    )
    return ResponsesAPIClient(config, transport=httpx.MockTransport(respond))


def test_parallel_collection_resumes_and_can_export_filtered_attempts(tmp_path):
    config = CollectorConfig(
        rollouts_per_task=1,
        max_turns=2,
        concurrency=2,
        output_jsonl_path=tmp_path / "teacher.jsonl",
        resume_jsonl_path=tmp_path / "attempts.jsonl",
    )
    envs = {}
    concurrent_requests = Barrier(2, timeout=5)
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"text": "Inspect."}],
        "encrypted_content": "encrypted",
    }
    original_message = {
        "type": "message",
        "role": "assistant",
        "id": "message_1",
        "content": [
            {"type": "output_text", "text": "First.\n```python\nprint(1)\n```\nDone."}
        ],
    }

    def create_env(task_id, experiment_name):
        env = MockAppWorldEnv(
            task_id,
            experiment_name,
            script=[f"Observation for {task_id}"],
            task_instruction=f"Start {task_id}",
            outcomes={"fail": (0.0, 0.0)},
        )
        envs[task_id] = env
        return env

    def respond(request):
        payload = json.loads(request.content)
        messages = payload["input"]
        if messages[-1]["content"].startswith("Start "):
            concurrent_requests.wait()
            return httpx.Response(200, json={"output": [reasoning, original_message]})
        assert messages[-3:-1] == [reasoning, original_message]
        assert messages[-1]["content"].startswith("Observation for ")
        return httpx.Response(
            200, json={"output_text": "```python\ncomplete_task()\n```"}
        )

    with _client(respond) as client:
        collector = AppWorldTeacherCollector(config, client, env_factory=create_env)
        stats = collector.collect(["pass", "fail", "fail"])
        assert stats == {
            "total_attempted": 2,
            "skipped_resumed": 0,
            "kept": 1,
            "filtered_out": 1,
            "failed": 0,
            "missing_summary_turns": 2,
            "chatter_stripped_turns": 2,
        }
        assert collector.collect(["pass", "fail"])["skipped_resumed"] == 2
        keep_all = AppWorldTeacherCollector(
            replace(config, filter_tgc_only=False), client, env_factory=create_env
        )
        assert keep_all.collect(["pass", "fail"])["total_attempted"] == 0

    assert all(
        env.closed and env.call_history == ["print(1)", "complete_task()"]
        for env in envs.values()
    )
    exported = [
        TrajectoryRecord.model_validate(row)
        for row in read_jsonl(config.output_jsonl_path)
    ]
    assert {record.task_id: record.tgc for record in exported} == {
        "pass": 1.0,
        "fail": 0.0,
    }
    record = exported[0]
    assert record.turns[0].code == "print(1)"
    assert record.turns[0].had_chatter_stripped
    assert record.turns[0].chatter_chars_stripped == len("First.") + len("Done.")
    assert record.turns[0].encrypted_reasoning == "encrypted"
    assert record.turns[1].summary_missing
    tokenizer = SimpleWhitespaceTokenizer()
    formatted = format_trajectory(record, tokenizer, 500)
    decoded = tokenizer.decode(formatted.input_ids)
    assert decoded.count("<|im_start|>assistant\n<think>\n\n</think>\n") == 2
    assert "First." not in decoded
    assert formatted.num_turns_kept == 2
    with _client(respond) as client:
        assert (
            AppWorldTeacherCollector(config, client).collect(["pass", "fail"])[
                "skipped_resumed"
            ]
            == 2
        )
    assert [row["task_id"] for row in read_jsonl(config.output_jsonl_path)] == ["pass"]


def test_journal_recovers_output_after_interrupted_export(tmp_path, monkeypatch):
    config = CollectorConfig(
        rollouts_per_task=1, output_jsonl_path=tmp_path / "export.jsonl", use_mock=True
    )
    write = collector_module.write_jsonl
    output_writes = []
    requests = []

    def interrupt_second_export(path, records):
        if path == config.output_jsonl_path:
            output_writes.append(path)
            if len(output_writes) == 2:
                raise OSError("export interrupted")
        write(path, records)

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200, json={"output_text": "```python\ncomplete_task()\n```"}
        )

    monkeypatch.setattr(collector_module, "write_jsonl", interrupt_second_export)
    with _client(respond) as client:
        collector = AppWorldTeacherCollector(config, client)
        with pytest.raises(OSError, match="interrupted"):
            collector.collect(["task"])
        assert list(read_jsonl(config.output_jsonl_path)) == []
        assert collector.collect(["task"])["skipped_resumed"] == 1
    assert len(requests) == 1
    assert [row["trajectory_id"] for row in read_jsonl(config.output_jsonl_path)] == [
        "task:0"
    ]


def test_failed_attempt_closes_world_and_can_retry(tmp_path):
    config = CollectorConfig(
        rollouts_per_task=1, output_jsonl_path=tmp_path / "teacher.jsonl"
    )
    envs = []

    def create_env(task_id, experiment_name):
        env = MockAppWorldEnv(task_id, experiment_name)
        envs.append(env)
        return env

    def respond(request):
        if len(envs) == 1:
            return httpx.Response(500)
        return httpx.Response(
            200, json={"output_text": "```python\ncomplete_task()\n```"}
        )

    with _client(respond) as client:
        collector = AppWorldTeacherCollector(config, client, env_factory=create_env)
        assert collector.collect(["task"])["failed"] == 1
        assert collector.collect(["task"])["kept"] == 1
    assert all(env.closed for env in envs)


def test_local_sdk_collection_is_sequential_with_parallel_config(tmp_path, monkeypatch):
    config = CollectorConfig(
        concurrency=4, rollouts_per_task=2, output_jsonl_path=tmp_path / "teacher.jsonl"
    )
    worlds = []

    def create_env(task_id, experiment_name, *, use_mock, **kwargs):
        assert not use_mock
        assert all(world.closed for world in worlds)
        env = MockAppWorldEnv(task_id, experiment_name)
        worlds.append(env)
        return env

    def respond(request):
        return httpx.Response(
            200, json={"output_text": "```python\ncomplete_task()\n```"}
        )

    monkeypatch.setattr(collector_module, "create_appworld_env", create_env)
    with _client(respond) as client:
        stats = AppWorldTeacherCollector(config, client).collect(["task"])
    assert stats["kept"] == 2
    assert len({world.experiment_name for world in worlds}) == 2
    assert all(world.closed for world in worlds)


def test_replay_generation_is_balanced_disjoint_and_reproducible(tmp_path):
    config = OODReplayConfig(
        train_jsonl_path=tmp_path / "train.jsonl",
        holdout_jsonl_path=tmp_path / "holdout.jsonl",
    )

    def load(source):
        if source.name == "OpenR1-Math":
            return ({"problem": f"Calculate {idx}."} for idx in range(600))
        return (
            {
                "text": f"Tell me about {idx}.",
                "role": "prompter",
                "lang": "en",
                "parent_id": None,
            }
            for idx in range(600)
        )

    def generate(prompts):
        return [
            f"<think>\nReasoning.\n</think>\n\nAnswer to {prompt}" for prompt in prompts
        ]

    stats = build_ood_replay(config, generator=generate, source_loader=load)
    assert stats["source_counts"] == {
        "train": {"OpenR1-Math": 500, "OpenAssistant": 500},
        "holdout": {"OpenR1-Math": 50, "OpenAssistant": 50},
    }
    train = list(read_jsonl(config.train_jsonl_path))
    holdout = list(read_jsonl(config.holdout_jsonl_path))
    assert len({row["sample_id"] for row in [*train, *holdout]}) == 1100
    assert len({row["prompt"] for row in [*train, *holdout]}) == 1100
    assert {row["split"] for row in train} == {"train"}
    assert {row["split"] for row in holdout} == {"holdout"}
    first_run = (
        config.train_jsonl_path.read_bytes(),
        config.holdout_jsonl_path.read_bytes(),
    )
    build_ood_replay(config, generator=generate, source_loader=load)
    assert first_run == (
        config.train_jsonl_path.read_bytes(),
        config.holdout_jsonl_path.read_bytes(),
    )
    record = ReplayRecord.model_validate(holdout[0])
    tokenizer = SimpleWhitespaceTokenizer()
    sample = format_replay_sample(record, tokenizer, 500)
    assert (
        tokenizer.decode([label for label in sample.labels if label != -100])
        == record.response.removeprefix("<think>\n")
    )


def test_rl_dataset_writes_verl_messages_and_typed_metadata(tmp_path):
    path = tmp_path / "appworld.parquet"
    count = build_rl_dataset(
        ["task-1", "task-1", "task-2"],
        path,
        split="test_normal",
        include_fewshot=False,
        task_loader=lambda task_id: AppWorldTaskPrompt(
            f"Solve {task_id}.", "scenario-1"
        ),
    )
    table = pq.read_table(path)
    assert count == table.num_rows == 2
    row = table.to_pylist()[0]
    assert row["data_source"] == row["ability"] == row["agent_name"] == "appworld"
    assert [message["role"] for message in row["prompt"]] == ["system", "user"]
    assert 'status="fail"' not in row["prompt"][0]["content"]
    assert "impossible" not in row["prompt"][0]["content"].lower()
    assert row["prompt"][-1]["content"] == "Solve task-1."
    assert row["reward_model"] == {"style": "rule", "ground_truth": "task-1"}
    assert row["extra_info"] == {
        "task_id": "task-1",
        "scenario_id": "scenario-1",
        "split": "test_normal",
        "agent_name": "appworld",
        "index": 0,
    }
    assert table.to_pylist()[1]["extra_info"]["index"] == 1
    assert build_rl_dataset([], path, use_mock=True) == 0
    assert pq.read_table(path).schema == table.schema

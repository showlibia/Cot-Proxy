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
from cot_proxy.env.prompts import (
    APPWORLD_SYSTEM_PROMPT,
    LOOP_PROMPT_TEMPLATE,
    OBSERVATION_TRUNCATION_MESSAGE,
    format_appworld_observation,
    truncate_observation_by_tokens,
    truncate_observation_text,
)
from cot_proxy.eval.bad_case_analysis import (
    classify_bad_case,
    compute_metric_dashboard,
    get_observation_truncated_turns,
)
from cot_proxy.eval.harbor_export import _trajectory as harbor_trajectory
from cot_proxy.rl.appworld_agent_loop import AppWorldAgentLoop
from cot_proxy.schemas import (
    ReplayRecord,
    TrajectoryRecord,
    TurnRecord,
    read_jsonl,
    write_jsonl,
)
from cot_proxy.teacher import (
    AppWorldTeacherCollector,
    CollectorConfig,
    ResponsesAPIClient,
    ResponsesClientConfig,
    count_truncated_turns,
)
from cot_proxy.teacher import collector as collector_module
from cot_proxy.teacher.topup import TopUpConfig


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
            "observation_truncated_turns": 0,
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


def test_truncate_observation_text_and_prompt_guidance():
    assert truncate_observation_text("short output", 50) == ("short output", False)

    long_obs = "\n".join(f"item {idx}: value" for idx in range(40))
    truncated, was_truncated = truncate_observation_text(long_obs, 180)
    assert was_truncated is True
    assert len(truncated) <= 180
    assert OBSERVATION_TRUNCATION_MESSAGE in truncated
    assert truncated.startswith("item 0: value\n")

    # Early newline must not discard almost the entire observation (P3.1).
    early_nl, early_flag = truncate_observation_text("a\n" + "z" * 15000, 10000)
    assert early_flag is True
    assert len(early_nl) > 9000
    assert len(early_nl) <= 10000

    for limit in (1, 10, 25):
        tiny, flag = truncate_observation_text("a" * 200, limit)
        assert flag is True
        assert len(tiny) <= limit

    for bad in (0, -5, True, 100.5):
        with pytest.raises(ValueError, match="max_chars"):
            truncate_observation_text("abc", bad)  # type: ignore[arg-type]

    # Token-aware truncation accounts for LOOP wrapper overhead (P1.1).
    tok = SimpleWhitespaceTokenizer()
    obs_3000 = "x " * 1500  # 3000 raw tokens, 3005 wrapped tokens
    raw_ok, raw_clipped = truncate_observation_by_tokens(
        obs_3000, tok, 3000, use_loop_format=False
    )
    assert raw_clipped is False and raw_ok == obs_3000
    loop_out, loop_clipped = truncate_observation_by_tokens(
        obs_3000, tok, 3000, use_loop_format=True
    )
    assert loop_clipped is True
    assert OBSERVATION_TRUNCATION_MESSAGE in loop_out
    assert (
        len(
            tok.encode(
                format_appworld_observation(loop_out, use_loop_format=True),
                add_special_tokens=False,
            )
        )
        <= 3000
    )
    # Tiny token budgets fall back to shorter markers or raise ValueError if impossible.
    tiny_tok, tiny_tok_flag = truncate_observation_by_tokens(
        "x " * 100, tok, 8, use_loop_format=True
    )
    assert tiny_tok_flag is True
    assert (
        len(
            tok.encode(
                format_appworld_observation(tiny_tok, use_loop_format=True),
                add_special_tokens=False,
            )
        )
        <= 8
    )
    with pytest.raises(ValueError, match="must fit a truncation marker"):
        truncate_observation_by_tokens("x " * 100, tok, 1, use_loop_format=True)

    # RL and SFT retain identical prefixes (including early-newline guard).
    from types import SimpleNamespace

    class _CharTok:
        def encode(self, text, **kw):
            return list(map(ord, text))

        def decode(self, ids, **kw):
            return "".join(map(chr, ids))

    char_tok = _CharTok()
    early_obs = "a\n" + "z" * 15000
    fake_loop = SimpleNamespace(
        _encode=char_tok.encode,
        include_fewshot=True,
        max_observation_tokens=3000,
        tokenizer=char_tok,
    )
    rl_ids, rl_flag = AppWorldAgentLoop._observation_ids(fake_loop, early_obs, "", "")
    sft_raw, sft_flag = truncate_observation_by_tokens(
        early_obs, char_tok, 3000, use_loop_format=True
    )
    assert rl_flag is True and sft_flag is True
    assert char_tok.decode(rl_ids).count("z") == sft_raw.count("z") > 2900

    assert "AppWorld" in APPWORLD_SYSTEM_PROMPT
    assert "3,000 tokens" in APPWORLD_SYSTEM_PROMPT
    assert "page_index" in APPWORLD_SYSTEM_PROMPT
    assert "3,000 tokens" not in LOOP_PROMPT_TEMPLATE
    assert "Task:" in LOOP_PROMPT_TEMPLATE


def test_collector_truncates_observations_and_filters_truncated_trajectories(tmp_path):
    journal_path = tmp_path / "attempts.jsonl"
    output_path = tmp_path / "teacher.jsonl"
    config = CollectorConfig(
        rollouts_per_task=1,
        max_turns=2,
        concurrency=1,
        max_observation_chars=180,
        max_truncated_turns=0,
        output_jsonl_path=output_path,
        resume_jsonl_path=journal_path,
    )
    seen_observations: dict[str, str] = {}

    def create_env(task_id, experiment_name):
        obs = (
            "count=2"
            if task_id == "clean"
            else "\n".join(f"row_{i}" for i in range(80))
        )
        return MockAppWorldEnv(
            task_id,
            experiment_name,
            script=[obs],
            task_instruction=f"Task {task_id}",
            outcomes={"clean": (1.0, 1.0), "noisy": (1.0, 1.0)},
        )

    def respond(request):
        messages = json.loads(request.content)["input"]
        if messages[-1]["content"].startswith("Task "):
            return httpx.Response(200, json={"output_text": "```python\nprint(1)\n```"})
        task_id = messages[1]["content"].removeprefix("Task ")
        seen_observations[task_id] = messages[-1]["content"]
        return httpx.Response(
            200, json={"output_text": "```python\ncomplete_task()\n```"}
        )

    with _client(respond) as client:
        collector = AppWorldTeacherCollector(config, client, env_factory=create_env)
        stats = collector.collect(["clean", "noisy"])
        assert stats["total_attempted"] == 2
        assert stats["kept"] == 1
        assert stats["filtered_out"] == 1
        assert stats["observation_truncated_turns"] == 1

    assert seen_observations["clean"] == "count=2"
    assert len(seen_observations["noisy"]) <= 180
    assert OBSERVATION_TRUNCATION_MESSAGE in seen_observations["noisy"]

    journal_records = {
        row["task_id"]: TrajectoryRecord.model_validate(row)
        for row in read_jsonl(journal_path)
    }
    assert journal_records["clean"].turns[0].observation_truncated is False
    assert journal_records["clean"].metadata["observation_truncated_turns"] == 0
    assert journal_records["noisy"].turns[0].observation_truncated is True
    assert len(journal_records["noisy"].turns[0].env_output) <= 180
    assert journal_records["noisy"].metadata["observation_truncated_turns"] == 1
    assert [row["task_id"] for row in read_jsonl(output_path)] == ["clean"]

    # Legacy untagged 2-turn attempt (observation-only AND marker-only) caught on resume (P2.2).
    legacy_obs_only = TrajectoryRecord(
        trajectory_id="legacy_obs:0",
        task_id="legacy_obs",
        rollout_idx=0,
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="x" * 300,  # Turn-0 task instruction must NOT be miscounted.
                raw_response="```python\nprint(all_items)\n```",
                code="print(all_items)",
                env_output="",
                observation_truncated=False,
            ),
            TurnRecord(
                turn_idx=1,
                observation="z" * 250,
                raw_response="```python\ncomplete_task()\n```",
                code="complete_task()",
                env_output="",
                observation_truncated=False,
            ),
        ],
        tgc=1.0,
        sgc=1.0,
        completed=True,
        num_turns=2,
    )
    legacy_marker_only = TrajectoryRecord(
        trajectory_id="legacy_marker:0",
        task_id="legacy_marker",
        rollout_idx=0,
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Task marker",
                raw_response="```python\nprint(1)\n```",
                code="print(1)",
                env_output="",
                observation_truncated=False,
            ),
            TurnRecord(
                turn_idx=1,
                observation="short" + OBSERVATION_TRUNCATION_MESSAGE,
                raw_response="```python\ncomplete_task()\n```",
                code="complete_task()",
                env_output="",
                observation_truncated=False,
            ),
        ],
        tgc=1.0,
        sgc=1.0,
        completed=True,
        num_turns=2,
    )
    assert count_truncated_turns(legacy_obs_only, max_observation_chars=180) == 1
    assert count_truncated_turns(legacy_marker_only, max_observation_chars=10000) == 1
    write_jsonl(
        journal_path,
        [*journal_records.values(), legacy_obs_only, legacy_marker_only],
    )

    with _client(respond) as client:
        strict = AppWorldTeacherCollector(config, client, env_factory=create_env)
        resumed = strict.collect(["clean", "noisy", "legacy_obs", "legacy_marker"])
        assert resumed["skipped_resumed"] == 4
        assert resumed["total_attempted"] == 0
        assert [row["task_id"] for row in read_jsonl(output_path)] == ["clean"]

        relaxed = AppWorldTeacherCollector(
            replace(config, max_truncated_turns=None), client, env_factory=create_env
        )
        relaxed_stats = relaxed.collect(
            ["clean", "noisy", "legacy_obs", "legacy_marker"]
        )
        assert relaxed_stats["skipped_resumed"] == 4
        assert [row["task_id"] for row in read_jsonl(output_path)] == [
            "clean",
            "noisy",
            "legacy_obs",
            "legacy_marker",
        ]


def test_collector_terminal_output_not_counted_and_token_cap_enforced(tmp_path):
    # P2.1: oversized terminal output on 1-turn completion or max_turns=1 is never fed to model.
    def create_env(task_id, experiment_name):
        return MockAppWorldEnv(
            task_id,
            experiment_name,
            script=["y" * 500],
            task_instruction=f"Task {task_id}",
            outcomes={task_id: (1.0, 1.0)},
        )

    def respond_once(request):
        return httpx.Response(
            200, json={"output_text": "```python\ncomplete_task()\n```"}
        )

    cfg_done = CollectorConfig(
        rollouts_per_task=1,
        max_turns=2,
        max_observation_chars=100,
        max_truncated_turns=0,
        output_jsonl_path=tmp_path / "done.jsonl",
    )
    with _client(respond_once) as client:
        stats = AppWorldTeacherCollector(
            cfg_done, client, env_factory=create_env
        ).collect(["one_turn"])
    assert stats["kept"] == 1
    assert stats["observation_truncated_turns"] == 0
    # Previously flagged terminal-only turn also returns 0 (no subsequent turn consumed it).
    terminal_flagged = TrajectoryRecord(
        trajectory_id="term:0",
        task_id="term",
        rollout_idx=0,
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Task term",
                raw_response="```python\ncomplete_task()\n```",
                code="complete_task()",
                env_output="y" * 500,
                done=True,
                observation_truncated=True,
            )
        ],
        tgc=1.0,
        sgc=1.0,
        completed=True,
        num_turns=1,
    )
    assert count_truncated_turns(terminal_flagged, max_observation_chars=100) == 0
    # Default sibling journal uses <stem>_attempts.jsonl (P1.2 standardization).
    assert (tmp_path / "done_attempts.jsonl").exists()

    # P1.1: under char cap (10000) but over token cap (40) rejected when tokenizer passed.
    tok = SimpleWhitespaceTokenizer()
    cfg_tok = CollectorConfig(
        rollouts_per_task=1,
        max_turns=2,
        max_observation_chars=10000,
        max_observation_tokens=40,
        max_truncated_turns=0,
        include_fewshot=True,
        output_jsonl_path=tmp_path / "tok.jsonl",
    )

    def create_tok_env(task_id, experiment_name):
        return MockAppWorldEnv(
            task_id,
            experiment_name,
            script=["w " * 30],  # 60 chars (< 10000), 60 tokens (> 40)
            task_instruction="Solve",
            task_metadata={"supervisor": {"first_name": "Alice"}},
            outcomes={task_id: (1.0, 1.0)},
        )

    def respond_two(request):
        messages = json.loads(request.content)["input"]
        if "Task: Solve" in messages[-1]["content"]:
            assert "Alice" in messages[-1]["content"]
            return httpx.Response(200, json={"output_text": "```python\nprint(1)\n```"})
        assert messages[-1]["content"].startswith("Output:\n```\n")
        assert (
            len(tok.encode(messages[-1]["content"], add_special_tokens=False)) <= 40
        )
        return httpx.Response(
            200, json={"output_text": "```python\ncomplete_task()\n```"}
        )

    with _client(respond_two) as client:
        tok_stats = AppWorldTeacherCollector(
            cfg_tok, client, env_factory=create_tok_env, observation_tokenizer=tok
        ).collect(["dense"])
    assert tok_stats["observation_truncated_turns"] == 1
    assert tok_stats["filtered_out"] == 1
    assert list(read_jsonl(tmp_path / "tok.jsonl")) == []


def test_resume_reconciliation_replaces_stale_record_with_same_key_and_telemetry(
    tmp_path,
):
    # P1.2: identical (task_id, rollout_idx) keys with divergent contents must rewrite export.
    journal = tmp_path / "journal.jsonl"
    export = tmp_path / "export.jsonl"
    clean = TrajectoryRecord(
        trajectory_id="a:0",
        task_id="a",
        rollout_idx=0,
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Task a",
                raw_response="```python\nprint(1)\n```",
                code="print(1)",
                env_output="ok",
                observation_truncated=False,
            ),
            TurnRecord(
                turn_idx=1,
                observation="ok",
                raw_response="```python\ncomplete_task()\n```",
                code="complete_task()",
                env_output="",
                done=True,
                observation_truncated=False,
            ),
        ],
        tgc=1.0,
        sgc=1.0,
        completed=True,
        num_turns=2,
    )
    stale = clean.model_copy(
        update={
            "turns": [
                clean.turns[0].model_copy(update={"observation_truncated": True}),
                clean.turns[1],
            ]
        }
    )
    write_jsonl(journal, [clean])
    write_jsonl(export, [stale])

    cfg = CollectorConfig(
        rollouts_per_task=1,
        max_truncated_turns=0,
        output_jsonl_path=export,
        resume_jsonl_path=journal,
    )
    with _client(lambda req: httpx.Response(500)) as client:
        AppWorldTeacherCollector(cfg, client).collect(["a"])
    rows = list(read_jsonl(export))
    assert len(rows) == 1
    assert rows[0]["turns"][0]["observation_truncated"] is False

    # P2.3: teacher metadata["observation_truncated_turns"] flows into bad-case & Harbor.
    failed_teacher = stale.model_copy(
        update={
            "tgc": 0.0,
            "sgc": 0.0,
            "completed": False,
            "metadata": {"observation_truncated_turns": 1},
        }
    ).model_dump()
    assert get_observation_truncated_turns(failed_teacher) == 1
    assert "observation_overflow" in classify_bad_case(failed_teacher)
    dashboard = compute_metric_dashboard([failed_teacher])
    assert dashboard["error"]["observation_overflow_rate"] == 1.0
    exported_atif = harbor_trajectory(failed_teacher, True, {}, "t1")
    assert "observation_overflow" in exported_atif["extra"]["failure_tags"]
    assert exported_atif["extra"]["observation_truncated_turns"] == 1


def test_truncation_config_validation(tmp_path):
    for bad in (0, -1, True, 100.5):
        with pytest.raises(ValueError, match="max_observation_chars"):
            CollectorConfig(max_observation_chars=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_observation_tokens"):
            CollectorConfig(max_observation_tokens=bad)  # type: ignore[arg-type]
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_truncated_turns"):
            CollectorConfig(max_truncated_turns=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_turns"):
        TopUpConfig(
            split="train",
            output_jsonl_path=tmp_path / "out.jsonl",
            journal_jsonl_path=tmp_path / "journal.jsonl",
            max_turns=0,
        )
    with pytest.raises(ValueError, match="max_observation_chars"):
        TopUpConfig(
            split="train",
            output_jsonl_path=tmp_path / "out.jsonl",
            journal_jsonl_path=tmp_path / "journal.jsonl",
            max_observation_chars=0,
        )
    with pytest.raises(ValueError, match="max_truncated_turns"):
        TopUpConfig(
            split="train",
            output_jsonl_path=tmp_path / "out.jsonl",
            journal_jsonl_path=tmp_path / "journal.jsonl",
            max_truncated_turns=-1,
        )

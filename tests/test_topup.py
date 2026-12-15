"""Tests for targeted hard-task top-up resampling."""

import json
from pathlib import Path

import httpx

from cot_proxy.env.appworld_env import MockAppWorldEnv
from cot_proxy.env.prompts import OBSERVATION_TRUNCATION_MESSAGE
from cot_proxy.schemas import TrajectoryRecord, TurnRecord, read_jsonl, write_jsonl
from cot_proxy.teacher.responses_client import ResponsesAPIClient, ResponsesClientConfig
from cot_proxy.teacher.topup import TopUpConfig, plan_topup_tasks, run_hard_task_topup


def _make_record(
    task_id: str,
    rollout_idx: int,
    tgc: float,
    *,
    env_output: str = "ok",
    observation_truncated: bool = False,
) -> TrajectoryRecord:
    turns = [
        TurnRecord(
            turn_idx=0,
            observation="obs",
            raw_response="ok",
            code="print(1)",
            env_output=env_output,
            observation_truncated=observation_truncated,
        )
    ]
    if observation_truncated:
        turns.append(
            TurnRecord(
                turn_idx=1,
                observation=env_output,
                raw_response="ok",
                code="complete_task()",
                env_output="",
                done=True,
                observation_truncated=False,
            )
        )
    return TrajectoryRecord(
        trajectory_id=f"{task_id}:{rollout_idx}",
        task_id=task_id,
        rollout_idx=rollout_idx,
        turns=turns,
        tgc=tgc,
        sgc=tgc,
        completed=tgc == 1.0,
        num_turns=len(turns),
    )


def test_plan_topup_prioritizes_hard_and_respects_d3_target() -> None:
    attempts = {
        ("easy_1", 0): _make_record("easy_1", 0, 1.0),
        ("easy_1", 1): _make_record("easy_1", 1, 1.0),
        ("easy_1", 2): _make_record("easy_1", 2, 1.0),
        ("med_1", 0): _make_record("med_1", 0, 1.0),
        ("med_1", 1): _make_record("med_1", 1, 0.0),
        ("med_1", 2): _make_record("med_1", 2, 0.0),
        ("hard_1", 0): _make_record("hard_1", 0, 0.0),
        ("hard_1", 1): _make_record("hard_1", 1, 0.0),
        ("hard_1", 2): _make_record("hard_1", 2, 0.0),
    }
    plans = plan_topup_tasks(
        attempts,
        ["easy_1", "med_1", "hard_1"],
        {"easy_1": 1, "med_1": 2, "hard_1": 3},
        target_successes=3,
        d3_target_successes=4,
        max_extra_attempts=5,
    )
    assert [p.task_id for p in plans] == ["hard_1", "med_1"]
    assert plans[0].target_successes == 4 and plans[0].next_rollout_idx == 3
    assert plans[1].target_successes == 3 and plans[1].next_rollout_idx == 3


def test_run_hard_task_topup_merges_and_respects_circuit_breaker(
    tmp_path: Path,
) -> None:
    journal = tmp_path / "appworld_train_attempts.jsonl"
    output = tmp_path / "appworld_train.jsonl"
    # med_1 starts with 1/3 success; unsolvable_1 starts with 0/3.
    initial = [
        _make_record("med_1", 0, 1.0),
        _make_record("med_1", 1, 0.0),
        _make_record("med_1", 2, 0.0),
        _make_record("unsolvable_1", 0, 0.0),
        _make_record("unsolvable_1", 1, 0.0),
        _make_record("unsolvable_1", 2, 0.0),
    ]
    write_jsonl(journal, initial)
    write_jsonl(output, [initial[0]])

    def relay(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "Try hard."}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "```python\napis.supervisor.complete_task()\n```",
                            }
                        ],
                    },
                ]
            },
        )

    def env_factory(task_id: str, exp: str) -> MockAppWorldEnv:
        score = (1.0, 1.0) if task_id == "med_1" else (0.0, 0.0)
        return MockAppWorldEnv(task_id, exp, outcomes={task_id: score})

    cfg = TopUpConfig(
        split="train",
        output_jsonl_path=output,
        journal_jsonl_path=journal,
        target_successes=3,
        d3_target_successes=4,
        max_extra_attempts=2,
        concurrency=1,
        use_mock=True,
    )
    client_cfg = ResponsesClientConfig(
        base_url="https://mock.invalid/v1",
        api_key="",
        model="mock",
        reasoning_effort="high",
    )
    with ResponsesAPIClient(client_cfg, transport=httpx.MockTransport(relay)) as client:
        stats = run_hard_task_topup(
            cfg,
            client,
            task_ids=["med_1", "unsolvable_1"],
            difficulties={"med_1": 2, "unsolvable_1": 3},
            env_factory=env_factory,
        )

    # med_1 needed 2 more successes -> got 2 in 2 attempts; unsolvable_1 hit max_extra_attempts=2.
    assert stats["new_successes"] == 2
    assert stats["extra_attempts"] == 4
    assert stats["tasks_reached_target"] == 1
    assert stats["tasks_exhausted_budget"] == 1
    assert stats["still_zero_success_tasks"] == ["unsolvable_1"]
    assert stats["total_kept_on_disk"] == 3

    kept_rows = list(read_jsonl(output))
    assert len(kept_rows) == 3
    assert sorted(r["rollout_idx"] for r in kept_rows) == [0, 3, 4]
    assert all(r["tgc"] == 1.0 for r in kept_rows)


def test_topup_excludes_truncated_and_legacy_oversized_successes(
    tmp_path: Path,
) -> None:
    journal = tmp_path / "appworld_train_attempts.jsonl"
    output = tmp_path / "appworld_train.jsonl"
    legacy_oversized = TrajectoryRecord(
        trajectory_id="task_1:1",
        task_id="task_1",
        rollout_idx=1,
        turns=[
            TurnRecord(
                turn_idx=0,
                observation="Task task_1",
                raw_response="```python\nprint(1)\n```",
                code="print(1)",
                env_output="x" * 500,
                observation_truncated=False,
            ),
            TurnRecord(
                turn_idx=1,
                observation="x" * 500,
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
    initial = [
        _make_record("task_1", 0, 1.0, observation_truncated=True),
        legacy_oversized,
        _make_record("task_1", 2, 1.0, env_output="count=1"),
    ]
    write_jsonl(journal, initial)
    # Also verify P1.2: stale truncated copy of rollout 2 in export gets replaced by clean journal record.
    write_jsonl(
        output,
        [initial[0], initial[1], _make_record("task_1", 2, 1.0, observation_truncated=True)],
    )

    attempts = {(r.task_id, r.rollout_idx): r for r in initial}
    plans = plan_topup_tasks(
        attempts,
        ["task_1"],
        {"task_1": 2},
        target_successes=2,
        d3_target_successes=3,
        max_extra_attempts=3,
        max_truncated_turns=0,
        max_observation_chars=120,
    )
    assert len(plans) == 1
    assert plans[0].existing_successes == 1
    assert plans[0].next_rollout_idx == 3

    call_count = 0

    def relay(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["input"]
        last = messages[-1]["content"]
        if "count=" in last or OBSERVATION_TRUNCATION_MESSAGE in last:
            code = "apis.supervisor.complete_task()"
        else:
            code = "print(1)"
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "Step."}],
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": f"```python\n{code}\n```"}
                        ],
                    },
                ]
            },
        )

    def env_factory(task_id: str, exp: str) -> MockAppWorldEnv:
        nonlocal call_count
        call_count += 1
        # Rollout 3 produces an oversized observation (rejected); rollout 4 is clean (accepted).
        script = ["z" * 300] if call_count == 1 else ["count=2"]
        return MockAppWorldEnv(
            task_id, exp, script=script, outcomes={task_id: (1.0, 1.0)}
        )

    cfg = TopUpConfig(
        split="train",
        output_jsonl_path=output,
        journal_jsonl_path=journal,
        target_successes=2,
        d3_target_successes=3,
        max_extra_attempts=3,
        max_turns=2,
        max_observation_chars=120,
        max_truncated_turns=0,
        concurrency=1,
        use_mock=True,
    )
    client_cfg = ResponsesClientConfig(
        base_url="https://mock.invalid/v1",
        api_key="",
        model="mock",
        reasoning_effort="high",
    )
    with ResponsesAPIClient(client_cfg, transport=httpx.MockTransport(relay)) as client:
        stats = run_hard_task_topup(
            cfg,
            client,
            task_ids=["task_1"],
            difficulties={"task_1": 2},
            env_factory=env_factory,
        )

    assert stats["extra_attempts"] == 2
    assert stats["new_successes"] == 1
    assert stats["observation_truncated_turns"] == 1
    assert stats["tasks_reached_target"] == 1
    assert stats["total_kept_on_disk"] == 2

    # P3.4: verify both new rollouts executed 2 turns (not accidental 1-turn completions).
    journal_by_idx = {r["rollout_idx"]: r for r in read_jsonl(journal)}
    assert len(journal_by_idx[3]["turns"]) == 2
    assert journal_by_idx[3]["turns"][0]["observation_truncated"] is True
    assert OBSERVATION_TRUNCATION_MESSAGE in journal_by_idx[3]["turns"][1]["observation"]
    assert len(journal_by_idx[4]["turns"]) == 2
    assert journal_by_idx[4]["turns"][0]["observation_truncated"] is False
    assert journal_by_idx[4]["turns"][1]["observation"] == "count=2"

    kept_rows = list(read_jsonl(output))
    assert [r["rollout_idx"] for r in kept_rows] == [2, 4]
    assert all(
        not t["observation_truncated"] for r in kept_rows for t in r["turns"]
    )

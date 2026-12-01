"""Tests for RemoteAppWorldEnv HTTP adapter and APPWORLD_ROOT dataset loading."""

from pathlib import Path
from threading import Event

import httpx
import pytest

from cot_proxy.env.appworld_env import (
    RemoteAppWorldEnv,
    create_appworld_env,
    load_task_ids,
)
from cot_proxy.teacher.collector import AppWorldTeacherCollector, CollectorConfig
from cot_proxy.teacher.responses_client import ResponsesAPIClient, ResponsesClientConfig


@pytest.mark.parametrize(
    "host,trust",
    [
        ("127.0.0.1", False),
        ("localhost", False),
        ("[::1]", False),
        ("remote.example", True),
    ],
)
def test_proxy_policy_and_client_cleanup_on_initialize_failure(
    monkeypatch, host, trust
):
    client_type = httpx.Client
    clients = []

    def client(**kwargs):
        assert kwargs["trust_env"] is trust
        clients.append(client_type(**kwargs))
        return clients[-1]

    monkeypatch.setattr(httpx, "Client", client)
    with pytest.raises(httpx.HTTPStatusError):
        RemoteAppWorldEnv(
            "task",
            "exp",
            remote_environment_url=f"http://{host}:9000",
            transport=httpx.MockTransport(lambda req: httpx.Response(500)),
        )
    assert clients[0].is_closed


def test_remote_appworld_adapter_and_dataset_file_loader(
    tmp_path: Path, monkeypatch
) -> None:
    datasets_dir = tmp_path / "data" / "datasets"
    datasets_dir.mkdir(parents=True)
    (datasets_dir / "train.txt").write_text("abc_1\nabc_2\ndef_1\n", encoding="utf-8")
    monkeypatch.setenv("APPWORLD_ROOT", str(tmp_path))
    assert load_task_ids("train") == ["abc_1", "abc_2", "def_1"]
    assert load_task_ids("train", limit=2) == ["abc_1", "abc_2"]

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/initialize":
            return httpx.Response(
                200,
                json={"output": {"task_id": "abc_1", "instruction": "Solve abc_1"}},
            )
        if request.url.path == "/execute":
            return httpx.Response(200, json={"output": "42\n"})
        if request.url.path == "/task_completed":
            return httpx.Response(200, json={"output": True})
        if request.url.path == "/evaluate":
            return httpx.Response(200, json={"output": {"success": True, "passes": []}})
        if request.url.path == "/close":
            return httpx.Response(200, json={"output": None})
        raise AssertionError(f"Unexpected path {request.url.path}")

    env = create_appworld_env(
        "abc_1",
        "exp_remote",
        remote_environment_url="http://127.0.0.1:9000",
        transport=httpx.MockTransport(handler),
    )
    assert isinstance(env, RemoteAppWorldEnv)
    with env:
        assert env.task_instruction == "Solve abc_1"
        obs, done = env.step("print(42)")
        assert obs == "42\n" and done is True
        score = env.evaluate()
        assert score.tgc == 1.0
        assert score.sgc == 1.0
        assert score.details["scenario_id"] == "abc"
    assert env.closed is True
    assert calls == [
        "/initialize",
        "/execute",
        "/task_completed",
        "/task_completed",
        "/evaluate",
        "/close",
    ]


def test_collector_honors_stop_event(tmp_path: Path) -> None:
    def relay(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "Done."}],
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

    stop = Event()
    stop.set()
    cfg = CollectorConfig(
        split="dev",
        rollouts_per_task=1,
        use_mock=True,
        concurrency=1,
        output_jsonl_path=tmp_path / "out.jsonl",
        resume_jsonl_path=tmp_path / "attempts.jsonl",
    )
    client_cfg = ResponsesClientConfig(
        base_url="https://mock.invalid/v1", api_key="", model="mock"
    )
    with ResponsesAPIClient(client_cfg, transport=httpx.MockTransport(relay)) as client:
        stats = AppWorldTeacherCollector(cfg, client).collect(
            task_ids=["t1", "t2"], stop_event=stop
        )
    assert stats["total_attempted"] == 0

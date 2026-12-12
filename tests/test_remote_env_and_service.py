"""Tests for RemoteAppWorldEnv HTTP adapter and APPWORLD_ROOT dataset loading."""

from pathlib import Path
from threading import Event

import httpx
import pytest

from cot_proxy.env.appworld_env import (
    MockAppWorldEnv,
    RemoteAppWorldEnv,
    create_appworld_env,
    load_task_ids,
    load_task_prompt_context,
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


def test_load_task_prompt_context_and_remote_env_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    specs_dir = tmp_path / "data" / "tasks" / "abc_1"
    specs_dir.mkdir(parents=True)
    (specs_dir / "specs.json").write_text(
        '{"instruction": "Check playlists.", "datetime": "2023-05-18T12:00:00", '
        '"supervisor": {"first_name": "Joyce", "last_name": "Weaver", '
        '"email": "joyce-weav@gmail.com", "phone_number": "3155673041"}, '
        '"app_descriptions": {"spotify": "Music streaming"}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("APPWORLD_ROOT", str(tmp_path))

    ctx = load_task_prompt_context("abc_1")
    assert ctx["date"] == "2023-05-18T12:00:00"
    assert ctx["supervisor"] == {
        "first_name": "Joyce",
        "last_name": "Weaver",
        "email": "joyce-weav@gmail.com",
        "phone_number": "3155673041",
    }
    assert '"name": "spotify"' in ctx["app_descriptions"]
    assert load_task_prompt_context("missing_task") == {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/initialize":
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_id": "abc_1",
                        "instruction": "Check playlists.",
                        "datetime": "2023-05-19T08:30:00",
                        "supervisor": {
                            "first_name": "Live",
                            "last_name": "User",
                            "email": "live@example.com",
                            "phone_number": "1112223333",
                        },
                    }
                },
            )
        if request.url.path == "/close":
            return httpx.Response(200, json={"output": None})
        raise AssertionError(f"Unexpected path {request.url.path}")

    with RemoteAppWorldEnv(
        "abc_1",
        "exp_meta",
        remote_environment_url="http://127.0.0.1:9000",
        transport=httpx.MockTransport(handler),
    ) as env:
        # /initialize overrides date/supervisor while local specs.json supplies app_descriptions.
        assert env.task_metadata["date"] == "2023-05-19T08:30:00"
        assert env.task_metadata["supervisor"]["first_name"] == "Live"
        assert '"name": "spotify"' in env.task_metadata["app_descriptions"]

    mock_default = MockAppWorldEnv("m1", "exp")
    assert mock_default.task_metadata == {}
    mock_custom = MockAppWorldEnv(
        "m2", "exp", task_metadata={"date": "2023-01-01T00:00:00"}
    )
    assert mock_custom.task_metadata == {"date": "2023-01-01T00:00:00"}


@pytest.mark.parametrize(
    "options,execution,read",
    [
        ({}, 60, 90),
        ({"timeout_seconds": 120}, 120, 150),
        ({"timeout_seconds": None}, None, 90),
        ({"request_timeout": 12.5}, 60, 12.5),
    ],
)
@pytest.mark.parametrize("failure", ["status", "timeout", "builtin"])
def test_sandbox_execution_read_and_teardown_timeouts(
    options, execution, read, failure, caplog
):
    import json

    calls = []

    def handle(request):
        calls.append(request.url.path)
        timeout = request.extensions["timeout"]
        if request.url.path == "/initialize":
            payload = json.loads(request.content)
            assert payload["timeout_seconds"] == execution
            assert "request_timeout" not in payload
            assert timeout["read"] == read and timeout["connect"] <= 5
            return httpx.Response(200, json={"output": {"instruction": "task"}})
        assert request.url.path == "/close" and timeout["read"] == 15
        if failure == "timeout":
            raise httpx.ReadTimeout("stuck")
        if failure == "builtin":
            raise TimeoutError("stuck")
        return httpx.Response(503)

    env = RemoteAppWorldEnv(
        "id",
        "exp",
        remote_environment_url="http://localhost:9000",
        transport=httpx.MockTransport(handle),
        **options,
    )
    env.close()
    env.close()
    assert calls == ["/initialize", "/close"]
    assert env.closed and env._client.is_closed and "/close failed" in caplog.text


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_request_timeout_must_be_finite_positive(timeout):
    with pytest.raises(ValueError, match="request_timeout"):
        RemoteAppWorldEnv(
            "id",
            "exp",
            remote_environment_url="http://localhost:9000",
            request_timeout=timeout,
        )


def test_metadata_exception_releases_remote_and_local_world(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cot_proxy.env import appworld_env

    calls = []

    def handle(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"output": {}})

    def bad_metadata(*args, **kwargs):
        raise ValueError("broken metadata")

    monkeypatch.setattr(appworld_env, "load_task_prompt_context", bad_metadata)
    with pytest.raises(ValueError, match="broken metadata"):
        RemoteAppWorldEnv(
            "id",
            "exp",
            remote_environment_url="http://localhost:9000",
            transport=httpx.MockTransport(handle),
        )
    assert calls == ["/initialize", "/close"]
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "appworld", SimpleNamespace(AppWorld=sdk))
    with monkeypatch.context() as patch:
        patch.setattr(appworld_env, "_extract_task_object_context", bad_metadata)
        with pytest.raises(ValueError, match="broken metadata"):
            create_appworld_env("id", "exp", experiment_root=tmp_path)
    sdk.return_value.close.assert_called_once()
    assert sdk.call_args.kwargs["timeout_seconds"] == (
        None if sys.platform == "win32" else 60
    )
    with create_appworld_env("id", "exp", experiment_root=tmp_path, timeout_seconds=17):
        assert sdk.call_args.kwargs["timeout_seconds"] == 17
    with create_appworld_env(
        "id", "exp", experiment_root=tmp_path, timeout_seconds=None
    ):
        assert sdk.call_args.kwargs["timeout_seconds"] is None

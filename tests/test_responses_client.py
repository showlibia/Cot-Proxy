import json

import httpx
import pytest

from cot_proxy.teacher import ResponsesAPIClient, ResponsesClientConfig


@pytest.mark.parametrize("base_path", ["", "/v1", "/v1/responses/"])
def test_response_parsing_and_reasoning_carry(base_path):
    requests = []
    encrypted = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "Inspect."}],
        "encrypted_content": "opaque",
    }
    output = [
        encrypted,
        {"type": "reasoning", "summary": [{"text": "  "}, {"text": "Then complete."}]},
        {"type": "message", "content": [{"text": "first "}, {"text": "action"}]},
    ]

    def respond(request):
        requests.append(json.loads(request.content))
        assert request.url.path == "/v1/responses"
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.headers["x-test"] == "relay"
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={"id": "resp_1", "output": output, "usage": {"input_tokens": 6}},
            )
        return httpx.Response(200, json={"output_text": "top-level action"})

    config = ResponsesClientConfig(
        f"https://relay.example{base_path}",
        "test-key",
        "teacher",
        extra_headers={"X-Test": "relay"},
    )
    with ResponsesAPIClient(config, transport=httpx.MockTransport(respond)) as client:
        previous = client.create_turn("Start")
        messages = [
            {"role": "user", "content": "Start"},
            {"role": "assistant", "content": previous.text},
            {"role": "user", "content": "Observation"},
        ]
        next_turn = client.create_turn(messages, previous)
    assert previous.text == "first action"
    assert previous.reasoning_summary == "Inspect.\nThen complete."
    assert previous.encrypted_reasoning_items == [encrypted]
    assert previous.response_id == "resp_1"
    assert previous.usage == {"input_tokens": 6}
    assert previous.raw_output_items == output
    assert next_turn.text == "top-level action"
    assert next_turn.reasoning_summary is None
    assert next_turn.encrypted_reasoning_items == []
    assert requests[0]["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert requests[0]["store"] is False
    assert requests[0]["include"] == ["reasoning.encrypted_content"]
    assert requests[1]["input"] == [messages[0], encrypted, *messages[1:]]
    assert len(messages) == 3


def test_previous_turn_without_assistant_message_replays_associated_output():
    requests = []
    output = [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
        {
            "type": "message",
            "role": "assistant",
            "id": "msg_1",
            "content": [{"text": "Action"}],
        },
    ]

    def respond(request):
        requests.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"output": output})

    config = ResponsesClientConfig("https://relay.example/v1", "", "teacher")
    with ResponsesAPIClient(config, transport=httpx.MockTransport(respond)) as client:
        previous = client.create_turn("Start")
        client.create_turn("Observation", previous)
    assert requests[1] == [*output, {"role": "user", "content": "Observation"}]


@pytest.mark.asyncio
async def test_async_include_fallback_with_explicit_history():
    requests = []
    history = [
        {"role": "user", "content": "Prompt"},
        {"type": "reasoning", "encrypted_content": "opaque"},
        {"role": "assistant", "content": "Action"},
        {"role": "user", "content": "Observation"},
    ]

    async def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if "include" in payload:
            return httpx.Response(
                422, json={"error": {"message": "include is unsupported"}}
            )
        return httpx.Response(200, json={"output_text": "ok"})

    config = ResponsesClientConfig(
        "https://relay.example/v1", "", "teacher", max_retries=0
    )
    async with ResponsesAPIClient(
        config, async_transport=httpx.MockTransport(respond)
    ) as client:
        assert (await client.acreate_turn(history)).text == "ok"
        assert (await client.acreate_turn(history)).text == "ok"
    assert len(requests) == 3
    assert requests[0]["input"] == history
    assert all("include" not in payload for payload in requests[1:])
    assert all(
        payload["input"] == [history[0], *history[2:]] for payload in requests[1:]
    )


def test_retry_timeout_429_and_5xx(monkeypatch):
    delays = []
    monkeypatch.setattr("cot_proxy.teacher.responses_client.time.sleep", delays.append)
    monkeypatch.setattr(
        "cot_proxy.teacher.responses_client.random.uniform", lambda low, high: high
    )
    attempts = iter([0, 429, 503, 200])

    def respond(request):
        status = next(attempts)
        if status == 0:
            raise httpx.ReadTimeout("timed out", request=request)
        if status == 200:
            return httpx.Response(200, json={"output_text": "ok"})
        return httpx.Response(
            status, headers={"Retry-After": "7"} if status == 429 else {}
        )

    config = ResponsesClientConfig(
        "https://relay.example/v1", "", "teacher", max_backoff_seconds=3
    )
    with ResponsesAPIClient(config, transport=httpx.MockTransport(respond)) as client:
        assert client.create_turn("Prompt").text == "ok"
    assert delays == [1.0, 7.0, 3.0]


@pytest.mark.parametrize(("status_code", "calls"), [(401, 1), (500, 3)])
def test_nonretryable_errors_and_exhausted_retries(status_code, calls):
    attempts = []

    def respond(request):
        attempts.append(request)
        return httpx.Response(status_code)

    config = ResponsesClientConfig(
        "https://relay.example/v1",
        "",
        "teacher",
        max_retries=2,
        initial_backoff_seconds=0,
    )
    with ResponsesAPIClient(config, transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(httpx.HTTPStatusError) as error:
            client.create_turn("Prompt")
    assert error.value.response.status_code == status_code
    assert len(attempts) == calls

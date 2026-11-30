"""HTTP client for teacher rollouts through a Responses API relay."""

import asyncio
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Self

import httpx

from ..schemas import ResponsesTurnResult

_ENCRYPTED_INCLUDE = "reasoning.encrypted_content"
InputItem = dict[str, Any]


@dataclass(frozen=True)
class ResponsesClientConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    reasoning_effort: str = "medium"
    reasoning_summary: str | None = "auto"
    carry_encrypted_reasoning: bool = True
    timeout_seconds: float = 120.0
    max_retries: int = 5
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    extra_headers: dict[str, str] = field(default_factory=dict, repr=False)
    max_output_tokens: int | None = None
    store: bool = False

    def __post_init__(self) -> None:
        if self.max_retries < 0 or self.timeout_seconds <= 0:
            raise ValueError(
                "max_retries must be nonnegative and timeout must be positive"
            )
        if min(self.initial_backoff_seconds, self.max_backoff_seconds) < 0:
            raise ValueError("retry backoff must be nonnegative")


def _responses_url(base_url: str) -> httpx.URL:
    url = httpx.URL(base_url)
    path = url.path.rstrip("/")
    if not path.endswith("/responses"):
        path = f"{path or '/v1'}/responses"
    return url.copy_with(path=path)


def _parse_turn(data: dict[str, Any]) -> ResponsesTurnResult:
    output = [item for item in data.get("output") or [] if isinstance(item, dict)]
    message_text: list[str] = []
    summaries: list[str] = []
    encrypted_items: list[InputItem] = []
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    message_text.append(part["text"])
        if item.get("type") == "reasoning":
            for part in item.get("summary") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    if part["text"].strip():
                        summaries.append(part["text"])
            if item.get("encrypted_content"):
                encrypted_items.append(item)
    text = data.get("output_text")
    return ResponsesTurnResult(
        text=text if isinstance(text, str) and text.strip() else "".join(message_text),
        reasoning_summary="\n".join(summaries) or None,
        encrypted_reasoning_items=encrypted_items,
        response_id=data.get("id"),
        usage=data.get("usage") or {},
        raw_output_items=output,
    )


def _retry_after(response: httpx.Response | None) -> float | None:
    value = response.headers.get("Retry-After") if response is not None else None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            return max(0.0, (date - datetime.now(UTC)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None


class _RetryableResponse(Exception):
    def __init__(self, response: httpx.Response) -> None:
        self.response = response


class ResponsesAPIClient:
    """Make stateless Responses requests with explicit per-rollout history."""

    def __init__(
        self,
        config: ResponsesClientConfig,
        *,
        transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.url = _responses_url(config.base_url)
        self._supports_encrypted = True
        headers = (
            {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        )
        headers.update(config.extra_headers)
        self._sync = httpx.Client(
            headers=headers,
            timeout=config.timeout_seconds,
            transport=transport if isinstance(transport, httpx.BaseTransport) else None,
        )
        self._async = httpx.AsyncClient(
            headers=headers,
            timeout=config.timeout_seconds,
            transport=async_transport
            if async_transport is not None
            else transport
            if isinstance(transport, httpx.AsyncBaseTransport)
            else None,
        )

    def _payload(
        self,
        messages: str | Sequence[InputItem],
        previous_turn: ResponsesTurnResult | None,
        carry_encrypted_reasoning: bool | None,
    ) -> dict[str, Any]:
        carry = (
            self.config.carry_encrypted_reasoning
            and carry_encrypted_reasoning is not False
        )
        items = (
            [{"role": "user", "content": messages}]
            if isinstance(messages, str)
            else list(messages)
        )
        reasoning = {"effort": self.config.reasoning_effort}
        if self.config.reasoning_summary is not None:
            reasoning["summary"] = self.config.reasoning_summary
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": items,
            "reasoning": reasoning,
            "store": self.config.store,
        }
        if self.config.max_output_tokens is not None:
            payload["max_output_tokens"] = self.config.max_output_tokens
        if carry and self._supports_encrypted:
            payload["include"] = [_ENCRYPTED_INCLUDE]
            if previous_turn is not None:
                previous_items = [
                    item
                    for item in previous_turn.encrypted_reasoning_items
                    if item not in items
                ]
                last_assistant = next(
                    (
                        i
                        for i in range(len(items) - 1, -1, -1)
                        if items[i].get("role") == "assistant"
                    ),
                    None,
                )
                if previous_items and last_assistant is None:
                    previous_messages = [
                        item
                        for item in previous_turn.raw_output_items
                        if item.get("type") == "message"
                        and item.get("role") == "assistant"
                    ]
                    previous_items.extend(
                        previous_messages
                        or [{"role": "assistant", "content": previous_turn.text}]
                    )
                    last_assistant = max(0, len(items) - 1)
                if last_assistant is not None:
                    items[last_assistant:last_assistant] = previous_items
        else:
            self._omit_encrypted(payload)
        return payload

    @staticmethod
    def _omit_encrypted(payload: dict[str, Any]) -> None:
        payload.pop("include", None)
        payload["input"] = [
            item for item in payload["input"] if item.get("type") != "reasoning"
        ]

    def _check_response(
        self, response: httpx.Response, payload: dict[str, Any]
    ) -> ResponsesTurnResult | None:
        if response.status_code in (400, 422) and "include" in payload:
            error = response.text.lower()
            if "include" in error or "encrypted_content" in error:
                self._supports_encrypted = False
                self._omit_encrypted(payload)
                return None
        if response.status_code == 429 or response.status_code >= 500:
            raise _RetryableResponse(response)
        response.raise_for_status()
        return _parse_turn(response.json())

    def _delay(
        self, error: httpx.TransportError | _RetryableResponse, attempt: int
    ) -> float:
        if attempt >= self.config.max_retries:
            if isinstance(error, _RetryableResponse):
                error.response.raise_for_status()
            raise error
        backoff = min(
            self.config.max_backoff_seconds,
            self.config.initial_backoff_seconds * 2**attempt,
        )
        retry_after = (
            _retry_after(error.response)
            if isinstance(error, _RetryableResponse)
            else None
        )
        return max(random.uniform(backoff / 2, backoff), retry_after or 0.0)

    def create_turn(
        self,
        messages: str | Sequence[InputItem],
        previous_turn: ResponsesTurnResult | None = None,
        *,
        carry_encrypted_reasoning: bool | None = None,
    ) -> ResponsesTurnResult:
        payload = self._payload(messages, previous_turn, carry_encrypted_reasoning)
        attempt = 0
        while True:
            try:
                result = self._check_response(
                    self._sync.post(self.url, json=payload), payload
                )
                if result is not None:
                    return result
            except (httpx.TransportError, _RetryableResponse) as error:
                time.sleep(self._delay(error, attempt))
                attempt += 1

    async def acreate_turn(
        self,
        messages: str | Sequence[InputItem],
        previous_turn: ResponsesTurnResult | None = None,
        *,
        carry_encrypted_reasoning: bool | None = None,
    ) -> ResponsesTurnResult:
        payload = self._payload(messages, previous_turn, carry_encrypted_reasoning)
        attempt = 0
        while True:
            try:
                response = await self._async.post(self.url, json=payload)
                result = self._check_response(response, payload)
                if result is not None:
                    return result
            except (httpx.TransportError, _RetryableResponse) as error:
                await asyncio.sleep(self._delay(error, attempt))
                attempt += 1

    def close(self) -> None:
        self._sync.close()

    async def aclose(self) -> None:
        await self._async.aclose()
        self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

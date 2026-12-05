"""Tích hợp LLM tách biệt hoàn toàn khỏi framework huấn luyện Neural Network.

Cung cấp adapter provider, cấu hình model, client HTTP stdlib, streaming SSE,
retry/timeout, quản lý API key qua biến môi trường và MockProvider để kiểm thử.
Không có khóa API nào bị ghi log hoặc lưu vào checkpoint.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence

__all__ = [
    "LLMConfig",
    "LLMError",
    "Provider",
    "OpenAICompatibleProvider",
    "MockProvider",
    "LLMClient",
    "create_provider",
]


class LLMError(RuntimeError):
    """Lỗi gọi LLM (cấu hình, mạng, HTTP hoặc dữ liệu trả về)."""


@dataclass
class LLMConfig:
    provider: str = "mock"
    model: str = "mock-1"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 30.0
    max_retries: int = 3
    temperature: float = 0.7
    max_tokens: int | None = None
    extra_headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.timeout <= 0:
            raise ValueError("timeout phải dương.")
        if self.max_retries < 0:
            raise ValueError("max_retries không được âm.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature phải trong [0, 2].")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens phải dương.")
        self.base_url = self.base_url.rstrip("/")

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None


class Provider:
    name = "abstract"

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def complete(self, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> str:
        raise NotImplementedError

    def stream(self, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> Iterator[str]:
        raise NotImplementedError


def _validate_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    result = []
    for message in messages:
        if not isinstance(message, Mapping):
            raise TypeError("Message phải là mapping có 'role' và 'content'.")
        role = str(message.get("role", ""))
        content = message.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"role không hợp lệ: {role!r}.")
        if not isinstance(content, str) or not content:
            raise ValueError("Nội dung message phải là chuỗi không rỗng.")
        result.append({"role": role, "content": content})
    if not result:
        raise ValueError("Cần ít nhất một message.")
    return result


class MockProvider(Provider):
    """Provider tất định cho kiểm thử; không gọi mạng."""

    name = "mock"

    def __init__(self, config: LLMConfig | None = None, response: str | None = None) -> None:
        super().__init__(config or LLMConfig(provider="mock"))
        self.response = response
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> str:
        validated = _validate_messages(messages)
        self.calls.append(validated)
        if self.response is not None:
            return self.response
        return "MOCK[" + validated[-1]["content"] + "]"

    def stream(self, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> Iterator[str]:
        text = self.complete(messages, **kwargs)
        size = max(1, len(text) // 4)
        for start in range(0, len(text), size):
            yield text[start : start + size]


class OpenAICompatibleProvider(Provider):
    """Provider cho API tương thích OpenAI chat completions."""

    name = "openai"

    def __init__(
        self,
        config: LLMConfig,
        *,
        opener: Callable[..., Any] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__(config)
        self._opener = opener or urllib.request.urlopen
        self._sleeper = sleeper or time.sleep

    def _headers(self) -> dict[str, str]:
        key = self.config.api_key()
        if not key:
            raise LLMError(
                f"Thiếu API key trong biến môi trường {self.config.api_key_env}."
            )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
        }
        headers.update({str(k): str(v) for k, v in self.config.extra_headers.items()})
        return headers

    def _payload(
        self,
        messages: Sequence[Mapping[str, str]],
        stream: bool,
        **kwargs: Any,
    ) -> dict[str, Any]:
        temperature = float(kwargs.get("temperature", self.config.temperature))
        if not 0.0 <= temperature <= 2.0:
            raise LLMError("temperature của lời gọi phải trong [0, 2].")
        payload: dict[str, Any] = {
            "model": kwargs.get("model", self.config.model),
            "messages": list(messages),
            "temperature": temperature,
            "stream": stream,
        }
        max_tokens = kwargs.get("max_tokens", self.config.max_tokens)
        if max_tokens is not None:
            max_tokens = int(max_tokens)
            if max_tokens <= 0:
                raise LLMError("max_tokens của lời gọi phải dương.")
            payload["max_tokens"] = max_tokens
        for key in ("top_p", "stop", "presence_penalty", "frequency_penalty"):
            if key in kwargs and kwargs[key] is not None:
                payload[key] = kwargs[key]
        return payload

    def _open(self, payload: dict[str, Any]):
        request = urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        return self._opener(request, timeout=self.config.timeout)

    def _with_retries(self, action: Callable[[], Any]) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return action()
            except urllib.error.HTTPError as error:
                # Chỉ retry lỗi tạm thời; 4xx cấu hình thì dừng ngay.
                if error.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    raise LLMError(f"HTTP {error.code} từ provider: {error.reason}") from error
                last_error = LLMError(f"HTTP {error.code} từ provider: {error.reason}")
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                last_error = LLMError(f"Lỗi mạng khi gọi provider: {error}")
            if attempt < self.config.max_retries:
                delay = min(8.0, 0.25 * (2**attempt))
                delay += random.random() * 0.1
                self._sleeper(delay)
        raise last_error or LLMError("Gọi provider thất bại.")

    def complete(self, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> str:
        validated = _validate_messages(messages)
        payload = self._payload(validated, False, **kwargs)

        def action() -> str:
            response = self._open(payload)
            try:
                raw = response.read().decode("utf-8")
                try:
                    data = json.loads(raw)
                    content = data["choices"][0]["message"]["content"]
                    if not isinstance(content, str):
                        raise TypeError("content không phải chuỗi")
                    return content
                except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
                    raise LLMError(
                        "Phản hồi provider không đúng cấu trúc chat completions."
                    ) from error
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()

        return self._with_retries(action)

    def stream(self, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> Iterator[str]:
        validated = _validate_messages(messages)
        payload = self._payload(validated, True, **kwargs)

        def make_response():
            return self._open(payload)

        response = self._with_retries(make_response)
        try:
            for raw_line in response:
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", errors="replace").strip()
                else:
                    line = str(raw_line).strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    parsed = json.loads(data)
                except json.JSONDecodeError as error:
                    raise LLMError("SSE của provider chứa JSON không hợp lệ.") from error
                try:
                    delta = parsed["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, TypeError):
                    # Các sự kiện usage/keepalive không có choices là hợp lệ.
                    continue
                if delta:
                    yield str(delta)
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()


class LLMClient:
    """Facade chat/stream với retry do provider đảm nhiệm."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider

    def chat(self, prompt: str, *, system: str | None = None, **kwargs: Any) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.provider.complete(messages, **kwargs)

    def stream(self, prompt: str, *, system: str | None = None, **kwargs: Any) -> Iterator[str]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        yield from self.provider.stream(messages, **kwargs)


def create_provider(config: LLMConfig, **kwargs: Any) -> Provider:
    key = config.provider.strip().lower()
    if key in ("mock", "test"):
        return MockProvider(config, **kwargs)
    if key in ("openai", "openai-compatible", "compatible"):
        return OpenAICompatibleProvider(config, **kwargs)
    raise LLMError(
        f"Provider LLM '{config.provider}' không được hỗ trợ. "
        "Hiện có: mock, openai (tương thích OpenAI)."
    )

"""Live LLM smoke test, chỉ chạy khi có đủ biến môi trường.

Không commit API key. Nếu thiếu cấu hình, test bị skip có chủ đích.
"""

from __future__ import annotations

import os

import pytest

from kyn.ml import LLMConfig, LLMError, OpenAICompatibleProvider

_REQUIRED = ("KYN_LLM_API_KEY", "KYN_LLM_BASE_URL", "KYN_LLM_MODEL")
pytestmark = pytest.mark.skipif(
    not all(os.environ.get(name) for name in _REQUIRED),
    reason="Thiếu KYN_LLM_API_KEY/KYN_LLM_BASE_URL/KYN_LLM_MODEL để chạy live test.",
)


def _config() -> LLMConfig:
    return LLMConfig(
        provider="openai",
        model=os.environ["KYN_LLM_MODEL"],
        base_url=os.environ["KYN_LLM_BASE_URL"],
        api_key_env="KYN_LLM_API_KEY",
        timeout=60.0,
        max_retries=1,
    )


def test_live_complete_returns_nonempty_text() -> None:
    provider = OpenAICompatibleProvider(_config())
    try:
        result = provider.complete(
            [{"role": "user", "content": "Trả lời đúng một từ: OK"}],
            max_tokens=8,
            temperature=0.0,
        )
    except LLMError as error:
        pytest.fail(f"Live provider lỗi: {error}")
    assert isinstance(result, str)
    assert result.strip()

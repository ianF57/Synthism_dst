"""Shared test fixtures for the SynthSim research library.

All unit tests run completely offline against a temporary SQLite database per
test, with external LLM/search endpoints pointed at RFC 863 discard port 9 so
no test can accidentally make a live network call.
"""

from __future__ import annotations

import pytest

from synthsim import config as config_module
from synthsim import db as db_module
from synthsim.interfaces import LLMCallContext, LLMResponse, ModelInfo
from synthsim.schemas import RunParameters, TokenUsage


class StubLLMProvider:
    """Deterministic in-process LLM provider for offline tests."""

    name = "stub"

    def __init__(self, model: str = "stub-1", digest: str = "stubdigest0000") -> None:
        self.model = model
        self.digest = digest
        self.calls: list[LLMCallContext] = []

    def describe(self) -> ModelInfo:
        return ModelInfo(provider=self.name, model=self.model, digest=self.digest)

    def complete(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        self.calls.append(ctx)
        seed = params.extra.get("seed", 0)
        flavour = ["useful", "expensive", "good value", "confusing", "solid"][seed % 5]
        text = f"ACTION: post\nTEXT: This looks {flavour} for my needs."
        prompt_tokens = max(1, len(prompt) // 4)
        completion_tokens = max(1, len(text) // 4)
        usage = TokenUsage(
            provider=self.name,
            model=self.model,
            model_digest=self.digest,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=1.0,
            cost_usd=None,
        )
        return LLMResponse(text=text, usage=usage)


class FailingLLMProvider(StubLLMProvider):
    """Stub provider that always raises to exercise error-handling paths."""

    name = "failing"

    def complete(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        raise RuntimeError("provider unreachable")


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Point SynthSim at an isolated SQLite database and discard network ports."""
    db_file = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("ENGINE", "reference")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:1b")
    monkeypatch.setenv("OLLAMA_API_KEY", "")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENCODE_API_KEY", "")
    monkeypatch.setenv("OPENCODE_BASE_URL", "http://127.0.0.1:9/inference/go/openai/v1")
    monkeypatch.setenv("OPENCODE_SESSION_ID", "")
    monkeypatch.setenv("SEARCH_MODE", "off")
    monkeypatch.setenv("BRAVE_API_KEY", "")
    monkeypatch.setenv("PRICE_TABLE", "")

    config_module.reset_settings_cache()
    db_module.reset_engine()
    yield
    config_module.reset_settings_cache()
    db_module.reset_engine()


@pytest.fixture
def settings():
    return config_module.get_settings()


@pytest.fixture
def session():
    db_module.init_engine()
    db_module.create_all()
    s = db_module.get_session_factory()()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def stub_provider():
    return StubLLMProvider()

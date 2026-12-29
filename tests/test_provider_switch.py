"""Provider switching is config-driven only.

Runs a real local HTTP server that speaks both wire formats, then proves that
flipping ``LLM_PROVIDER`` changes which endpoint is called and that usage is
parsed from each format correctly.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from synthsim import config as config_module
from synthsim.interfaces import LLMCallContext
from synthsim.llm import OllamaProvider, OpenAICompatProvider, build_provider
from synthsim.llm.factory import available_providers
from synthsim.schemas import RunParameters

SEEN: list[tuple[str, dict]] = []
SEEN_HEADERS: list[dict[str, str]] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [{"name": "llama3.2:1b", "digest": "deadbeefcafe"}]})
        else:
            self._json({})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        SEEN.append((self.path, payload))
        SEEN_HEADERS.append({key.lower(): value for key, value in self.headers.items()})

        if self.path == "/api/chat":
            self._json(
                {
                    "model": "llama3.2:1b",
                    "message": {"role": "assistant", "content": "ACTION: post\nTEXT: ollama says hi"},
                    "prompt_eval_count": 33,
                    "eval_count": 7,
                    "done_reason": "stop",
                }
            )
        elif self.path == "/chat/completions":
            if payload.get("model") == "empty-reasoning":
                self._json(
                    {
                        "model": "empty-reasoning",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "reasoning_content": "I spent the budget thinking.",
                                },
                                "finish_reason": "length",
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    }
                )
                return
            self._json(
                {
                    "model": "gpt-4o-mini-2024-07-18",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ACTION: post\nTEXT: openai says hi"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 44, "completion_tokens": 9},
                    "system_fingerprint": "fp_test",
                }
            )
        else:
            self._json({})


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _reload(monkeypatch, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    config_module.reset_settings_cache()
    return config_module.get_settings()


def test_registry_lists_every_provider():
    assert available_providers() == ["ollama", "openai_compat", "opencode"]


def test_ollama_provider_is_selected_and_calls_native_endpoint(monkeypatch, server):
    SEEN.clear()
    settings = _reload(
        monkeypatch,
        LLM_PROVIDER="ollama",
        OLLAMA_BASE_URL=server,
        OLLAMA_MODEL="llama3.2:1b",
    )
    provider = build_provider(settings)
    assert isinstance(provider, OllamaProvider)

    response = provider.complete(
        "hello", RunParameters(), LLMCallContext("run", 0, 0, "agent")
    )

    assert SEEN[-1][0] == "/api/chat"
    assert response.usage.prompt_tokens == 33
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 40
    assert response.usage.estimated is False
    assert "ollama says hi" in response.text
    # Native provider should pick up the model digest from /api/tags.
    assert provider.describe().digest == "deadbeefcafe"


def test_openai_compat_provider_is_selected_and_calls_chat_completions(monkeypatch, server):
    SEEN.clear()
    settings = _reload(
        monkeypatch,
        LLM_PROVIDER="openai_compat",
        OPENAI_BASE_URL=server,
        OPENAI_API_KEY="test-key",
        OPENAI_MODEL="gpt-4o-mini",
    )
    provider = build_provider(settings)
    assert isinstance(provider, OpenAICompatProvider)

    response = provider.complete(
        "hello", RunParameters(), LLMCallContext("run", 0, 1, "agent")
    )

    assert SEEN[-1][0] == "/chat/completions"
    assert response.usage.prompt_tokens == 44
    assert response.usage.completion_tokens == 9
    assert response.usage.model == "gpt-4o-mini-2024-07-18"  # server-resolved id
    assert "openai says hi" in response.text


def test_opencode_provider_uses_the_chat_endpoint_and_session_header(
    monkeypatch, server
):
    SEEN.clear()
    SEEN_HEADERS.clear()
    settings = _reload(
        monkeypatch,
        LLM_PROVIDER="opencode",
        OPENCODE_BASE_URL=server,
        OPENCODE_API_KEY="opencode-test-key",
        OPENCODE_MODEL="glm-5.3-flash",
        OPENCODE_SESSION_ID="ses_test_123",
    )
    provider = build_provider(settings)
    assert type(provider).__name__ == "OpenCodeProvider"

    response = provider.complete(
        "hello", RunParameters(), LLMCallContext("run", 0, 0, "agent")
    )

    assert SEEN[-1][0] == "/chat/completions"
    assert SEEN_HEADERS[-1]["x-opencode-session"] == "ses_test_123"
    assert SEEN_HEADERS[-1]["authorization"] == "Bearer opencode-test-key"
    assert response.usage.prompt_tokens == 44
    assert response.usage.completion_tokens == 9
    assert response.usage.estimated is False
    assert "openai says hi" in response.text


def test_opencode_empty_content_with_reasoning_is_flagged(monkeypatch, server):
    settings = _reload(
        monkeypatch,
        LLM_PROVIDER="opencode",
        OPENCODE_BASE_URL=server,
        OPENCODE_API_KEY="opencode-test-key",
        OPENCODE_MODEL="empty-reasoning",
    )
    provider = build_provider(settings)
    response = provider.complete(
        "hello", RunParameters(), LLMCallContext("run", 0, 0, "agent")
    )
    assert response.text == ""
    assert response.raw["empty_content_with_reasoning"] is True
    assert response.raw["finish_reason"] == "length"


def test_opencode_key_is_reported_as_set_but_never_printed(monkeypatch):
    settings = _reload(
        monkeypatch,
        LLM_PROVIDER="opencode",
        OPENCODE_BASE_URL="https://opencode.ai/inference/go/openai/v1",
        OPENCODE_API_KEY="oc_sk_secret_value",
        OPENCODE_MODEL="glm-5.3-flash",
    )
    redacted = config_module.redacted(settings)
    assert redacted["opencode_api_key_set"] is True
    assert "oc_sk_secret_value" not in json.dumps(redacted)


def test_same_config_knobs_change_only_the_endpoint(monkeypatch, server):
    """The switch is purely config: no code path differs but the URL/schema."""
    _reload(monkeypatch, LLM_PROVIDER="ollama", OLLAMA_BASE_URL=server)
    ollama = build_provider()
    _reload(monkeypatch, LLM_PROVIDER="openai_compat", OPENAI_BASE_URL=server)
    openai_compat = build_provider()

    assert type(ollama) is not type(openai_compat)
    assert ollama.name == "ollama"
    assert openai_compat.name == "openai_compat"


def test_cost_is_computed_when_price_table_is_set(monkeypatch, server):
    SEEN.clear()
    price_table = json.dumps({"ollama/llama3.2:1b": {"input": 3.0, "output": 15.0}})
    settings = _reload(
        monkeypatch,
        LLM_PROVIDER="ollama",
        OLLAMA_BASE_URL=server,
        OLLAMA_MODEL="llama3.2:1b",
        PRICE_TABLE=price_table,
    )
    assert settings.has_price_table is True

    provider = build_provider(settings)
    usage = provider.complete(
        "hello", RunParameters(), LLMCallContext("run", 0, 0, "agent")
    ).usage

    # 33 prompt @ $3/1k + 7 completion @ $15/1k
    expected = (33 / 1000) * 3.0 + (7 / 1000) * 15.0
    assert usage.cost_usd == pytest.approx(expected, rel=1e-6)


def test_malformed_price_table_is_rejected_at_config_load(monkeypatch):
    monkeypatch.setenv("PRICE_TABLE", "{not json")
    config_module.reset_settings_cache()
    with pytest.raises(Exception):
        config_module.get_settings()


def test_unknown_provider_name_is_rejected(monkeypatch):
    settings = _reload(monkeypatch, LLM_PROVIDER="ollama")
    with pytest.raises(ValueError, match="unknown llm provider"):
        build_provider(settings, name="definitely-not-a-provider")

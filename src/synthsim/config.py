"""Configuration for the SynthSim research engine.

All configuration is environment-driven (see ``.env.example``). Defaults run
completely offline with local SQLite storage and zero external infrastructure.

The price table (``PRICE_TABLE``) is deliberately **left unset** by default so
that unpriced runs report ``cost_usd = null`` ("unknown") rather than a
misleading ``0.0`` ("free").
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)

LLMProviderName = Literal["ollama", "openai_compat", "opencode"]
EngineName = Literal["reference", "oasis"]
SearchMode = Literal["off", "null", "brave", "auto"]
LogFormat = Literal["text", "json"]


class ConfigurationError(RuntimeError):
    """Raised when runtime configuration is invalid or unsafe."""


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------------------------------------------------------- storage
    #: Local SQLite database by default so experiments run with zero setup.
    database_url: str = Field(
        default="sqlite:///synthsim.db",
        alias="DATABASE_URL",
    )
    sql_echo: bool = Field(default=False, alias="SQL_ECHO")

    # ----------------------------------------------------------------- engine
    engine: EngineName = Field(default="reference", alias="ENGINE")
    #: Optional pinned engine build hash recorded verbatim on every run.
    engine_commit: str | None = Field(default=None, alias="ENGINE_COMMIT")

    # -------------------------------------------------------------------- llm
    llm_provider: LLMProviderName = Field(default="ollama", alias="LLM_PROVIDER")

    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="llama3.2:1b", alias="OLLAMA_MODEL")
    #: Optional Bearer token for remote Ollama endpoints; never logged or stored.
    ollama_api_key: str | None = Field(default=None, alias="OLLAMA_API_KEY")

    openai_base_url: str = Field(
        default="https://api.openai.com/v1", alias="OPENAI_BASE_URL"
    )
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    #: OpenCode Console inference endpoint. Go-plan endpoints require a stable
    #: ``x-opencode-session`` header per run/process.
    opencode_base_url: str = Field(
        default="https://opencode.ai/inference/go/openai/v1",
        alias="OPENCODE_BASE_URL",
    )
    opencode_api_key: str | None = Field(default=None, alias="OPENCODE_API_KEY")
    opencode_model: str = Field(default="glm-5.3-flash", alias="OPENCODE_MODEL")
    opencode_session_id: str | None = Field(
        default=None, alias="OPENCODE_SESSION_ID"
    )

    llm_timeout_seconds: float = Field(default=120.0, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")

    #: Disable Ollama reasoning scratchpad by default so reasoning models return
    #: parsable ``ACTION/TEXT/STANCE`` content instead of exhausting tokens in
    #: ``message.thinking``.
    ollama_think: bool | None = Field(default=False, alias="OLLAMA_THINK")

    # ---------------------------------------------------------------- logging
    log_format: LogFormat = Field(default="text", alias="LOG_FORMAT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # ----------------------------------------------------------------- limits
    max_seed_text_bytes: int = Field(default=200_000, alias="MAX_SEED_TEXT_BYTES")
    max_upload_bytes: int = Field(default=1_000_000, alias="MAX_UPLOAD_BYTES")
    max_seed_items: int = Field(default=50, alias="MAX_SEED_ITEMS")
    max_url_length: int = Field(default=2048, alias="MAX_URL_LENGTH")

    # ----------------------------------------------------------------- search
    search_mode: SearchMode = Field(default="off", alias="SEARCH_MODE")
    brave_api_key: str | None = Field(default=None, alias="BRAVE_API_KEY")
    search_max_results: int = Field(default=5, alias="SEARCH_MAX_RESULTS")

    # -------------------------------------------------------- knowledge cache
    knowledge_cache_enabled: bool = Field(default=True, alias="KNOWLEDGE_CACHE_ENABLED")
    knowledge_search_ttl_days: int = Field(default=30, alias="KNOWLEDGE_SEARCH_TTL_DAYS")
    knowledge_synthesis_ttl_days: int = Field(
        default=90, alias="KNOWLEDGE_SYNTHESIS_TTL_DAYS"
    )
    knowledge_page_ttl_days: int = Field(default=30, alias="KNOWLEDGE_PAGE_TTL_DAYS")
    archetype_ttl_days: int = Field(default=180, alias="ARCHETYPE_TTL_DAYS")
    archetype_max_per_run: int = Field(default=8, alias="ARCHETYPE_MAX_PER_RUN")

    # ------------------------------------------------------------------- cost
    #: JSON object: {"<provider>/<model>": {"input": <usd_per_1k>, "output": <usd_per_1k>}}
    #: Left unset by default so unknown costs remain ``None`` rather than ``0.0``.
    price_table_raw: str = Field(default="", alias="PRICE_TABLE")

    # --------------------------------------------------------------- defaults
    default_persona_count: int = Field(default=50, alias="DEFAULT_PERSONA_COUNT")
    default_round_count: int = Field(default=5, alias="DEFAULT_ROUND_COUNT")
    max_persona_count: int = Field(default=2000, alias="MAX_PERSONA_COUNT")
    max_round_count: int = Field(default=60, alias="MAX_ROUND_COUNT")

    # -------------------------------------------------------------- ingestion
    seed_fetch_urls: bool = Field(default=True, alias="SEED_FETCH_URLS")
    fetch_max_bytes: int = Field(default=2_000_000, alias="FETCH_MAX_BYTES")
    fetch_total_timeout_seconds: float = Field(
        default=20.0, alias="FETCH_TOTAL_TIMEOUT_SECONDS"
    )
    fetch_connect_timeout_seconds: float = Field(
        default=5.0, alias="FETCH_CONNECT_TIMEOUT_SECONDS"
    )
    fetch_max_redirects: int = Field(default=3, alias="FETCH_MAX_REDIRECTS")
    fetch_allowed_ports_raw: str = Field(default="80,443", alias="FETCH_ALLOWED_PORTS")
    extract_max_chars: int = Field(default=40_000, alias="EXTRACT_MAX_CHARS")
    max_document_bytes: int = Field(default=700_000, alias="MAX_DOCUMENT_BYTES")

    @property
    def fetch_allowed_ports(self) -> tuple[int, ...]:
        """Parsed outbound port allowlist. Empty disables the port check."""
        ports: list[int] = []
        for part in self.fetch_allowed_ports_raw.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                ports.append(int(part))
            except ValueError:
                continue
        return tuple(ports)

    @field_validator("fetch_allowed_ports_raw")
    @classmethod
    def _validate_ports(cls, v: str) -> str:
        for part in v.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                port = int(part)
            except ValueError as exc:
                raise ValueError(
                    f"FETCH_ALLOWED_PORTS contains {part!r}, which is not a port"
                ) from exc
            if not 1 <= port <= 65535:
                raise ValueError(
                    f"FETCH_ALLOWED_PORTS contains {port}, outside 1..65535"
                )
        return v

    @field_validator("price_table_raw")
    @classmethod
    def _validate_price_table(cls, v: str) -> str:
        if not v.strip():
            return v
        data = json.loads(v)
        if not isinstance(data, dict):
            raise ValueError("PRICE_TABLE must be a JSON object of model prices")
        for model, price in data.items():
            if not isinstance(model, str) or not model:
                raise ValueError("PRICE_TABLE keys must be non-empty model ids")
            if not isinstance(price, dict):
                raise ValueError(
                    f"PRICE_TABLE[{model!r}] must be an object of token rates"
                )
            for kind in ("input", "output"):
                if kind not in price:
                    raise ValueError(
                        f"PRICE_TABLE[{model!r}] is missing the {kind!r} rate; "
                        "a partial price is unknown, not free"
                    )
            for kind in ("input", "output", "cached_input"):
                if kind not in price or price[kind] is None:
                    continue
                value = price[kind]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"PRICE_TABLE[{model!r}].{kind} must be a number"
                    )
                if value < 0:
                    raise ValueError(
                        f"PRICE_TABLE[{model!r}].{kind} must not be negative"
                    )
        return v

    @field_validator(
        "ollama_api_key",
        "openai_api_key",
        "opencode_api_key",
        "opencode_session_id",
        "brave_api_key",
        "engine_commit",
        mode="before",
    )
    @classmethod
    def _blank_means_unset(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @property
    def price_table(self) -> dict[str, dict[str, float]]:
        """Parsed price table. Empty when unset ("cost unknown")."""
        if not self.price_table_raw.strip():
            return {}
        return json.loads(self.price_table_raw)

    def price_for(self, provider: str, model: str) -> dict[str, float] | None:
        """Look up per-1k token prices. Returns ``None`` when unset."""
        table = self.price_table
        for key in (f"{provider}/{model}", model):
            entry = table.get(key)
            if isinstance(entry, dict) and "input" in entry and "output" in entry:
                return entry
        return None

    @property
    def has_price_table(self) -> bool:
        return bool(self.price_table)


def default_model_for(settings: Settings, provider: str | None = None) -> str:
    """Return the configured default model identifier for ``provider``."""
    chosen = (provider or settings.llm_provider).lower()
    if chosen == "ollama":
        return settings.ollama_model
    if chosen == "openai_compat":
        return settings.openai_model
    if chosen == "opencode":
        return settings.opencode_model
    return settings.ollama_model


def with_model(settings: Settings, model: str | None) -> Settings:
    """Return a copy of ``settings`` targeting ``model`` on the active provider."""
    chosen = (model or "").strip()
    if not chosen:
        return settings
    provider = settings.llm_provider.lower()
    if provider == "ollama":
        return settings.model_copy(update={"ollama_model": chosen})
    if provider == "openai_compat":
        return settings.model_copy(update={"openai_model": chosen})
    if provider == "opencode":
        return settings.model_copy(update={"opencode_model": chosen})
    return settings


def compute_config_hash(settings: Settings) -> str:
    """Stable SHA-256 over the configuration fields that affect a simulation run.

    Secrets (API keys) are deliberately excluded.
    """
    material = {
        "engine": settings.engine,
        "engine_commit": settings.engine_commit,
        "llm_provider": settings.llm_provider,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        "openai_model": settings.openai_model,
        "openai_base_url": settings.openai_base_url,
        "opencode_model": settings.opencode_model,
        "opencode_base_url": settings.opencode_base_url,
        "search_mode": settings.search_mode,
        "default_persona_count": settings.default_persona_count,
        "default_round_count": settings.default_round_count,
        "price_table": settings.price_table,
    }
    blob = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()


def reset_settings_cache() -> None:
    """Testing hook: drop cached settings so env changes take effect."""
    get_settings.cache_clear()


def search_is_available(settings: Settings) -> bool:
    """True when an external search provider is configured and usable."""
    if settings.search_mode in ("brave", "auto"):
        return bool(settings.brave_api_key)
    return False


def redacted(settings: Settings) -> dict[str, Any]:
    """Safe settings summary with all credentials redacted to booleans."""
    return {
        "engine": settings.engine,
        "llm_provider": settings.llm_provider,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_model": settings.ollama_model,
        "ollama_api_key_set": bool(settings.ollama_api_key),
        "openai_base_url": settings.openai_base_url,
        "openai_model": settings.openai_model,
        "openai_api_key_set": bool(settings.openai_api_key),
        "opencode_base_url": settings.opencode_base_url,
        "opencode_model": settings.opencode_model,
        "opencode_api_key_set": bool(settings.opencode_api_key),
        "opencode_session_configured": bool(settings.opencode_session_id),
        "search_mode": settings.search_mode,
        "search_available": search_is_available(settings),
        "brave_api_key_set": bool(settings.brave_api_key),
        "knowledge_cache_enabled": settings.knowledge_cache_enabled,
        "archetype_ttl_days": settings.archetype_ttl_days,
        "fetch_max_bytes": settings.fetch_max_bytes,
        "fetch_allowed_ports": list(settings.fetch_allowed_ports),
        "price_table_set": settings.has_price_table,
        "database_url_scheme": settings.database_url.split(":", 1)[0],
    }


def validate_startup(settings: Settings) -> list[str]:
    """Return a list of fatal configuration problems. Empty means ready."""
    problems: list[str] = []
    if settings.engine == "oasis":
        problems.append(
            "ENGINE=oasis cannot be selected with token accounting enabled: "
            "OASIS routes LLM calls through CAMEL, bypassing TokenLedger."
        )
    return problems


def enforce_startup_config(settings: Settings) -> None:
    """Raise :class:`ConfigurationError` when configuration is invalid."""
    problems = validate_startup(settings)
    if problems:
        raise ConfigurationError(
            "invalid configuration:\n  - " + "\n  - ".join(problems)
        )


def configure_logging(
    level: str | None = None, fmt: str | None = None
) -> None:
    """Configure process logging via :mod:`synthsim.logging_setup`."""
    from .logging_setup import configure_logging as _configure

    _configure(
        level=level or os.getenv("LOG_LEVEL", "INFO"),
        fmt=fmt or os.getenv("LOG_FORMAT", "text"),
        environment="research",
    )

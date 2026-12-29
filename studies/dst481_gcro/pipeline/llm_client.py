"""Minimal OpenAI-compatible HTTP client used by the DST481 harness.

Credentials are read from standard environment variables (`OPENCODE_BASE_URL`,
`OPENCODE_API_KEY`) or an optional local `.env` file at runtime and are never
hardcoded or committed to this repository.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def load_env(env_path: Path | None = None) -> dict[str, str]:
    """Load credentials from os.environ, falling back to an optional local .env file."""
    env: dict[str, str] = {}
    candidates = [env_path] if env_path is not None else [Path.cwd() / ".env", ROOT / ".env"]
    for path in candidates:
        if path is not None and path.is_file():
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    for key in ("OPENCODE_BASE_URL", "OPENCODE_API_KEY", "DST481_MODEL"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


class OpenCodeClient:
    def __init__(
        self,
        model: str | None = None,
        concurrency: int = 6,
        env_path: Path | None = None,
    ) -> None:
        env = load_env(env_path)
        if "OPENCODE_BASE_URL" not in env or "OPENCODE_API_KEY" not in env:
            raise RuntimeError(
                "Missing OPENCODE_BASE_URL or OPENCODE_API_KEY in environment or local .env"
            )
        self.base_url = env["OPENCODE_BASE_URL"].rstrip("/")
        self.api_key = env["OPENCODE_API_KEY"]
        self.model = model or env.get("DST481_MODEL") or "deepseek-v4.1-flash"
        self.session_id = "ses_" + uuid.uuid4().hex[:24]
        self.sem = asyncio.Semaphore(concurrency)
        self.timeout = httpx.Timeout(30.0, connect=10.0)

    async def complete(
        self,
        prompt: str,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 512,
        retries: int = 2,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "x-opencode-session": self.session_id,
        }
        last = None
        async with self.sem:
            for attempt in range(retries + 1):
                started = time.perf_counter()
                try:
                    async with httpx.AsyncClient(timeout=self.timeout) as client:
                        r = await client.post(
                            f"{self.base_url}/chat/completions",
                            json=payload,
                            headers=headers,
                        )
                    if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                        await asyncio.sleep(2**attempt)
                        continue
                    r.raise_for_status()
                    data = r.json()
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    usage = data.get("usage") or {}
                    return {
                        "text": msg.get("content") or "",
                        "reasoning": msg.get("reasoning_content") or "",
                        "finish_reason": choice.get("finish_reason"),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "latency_ms": (time.perf_counter() - started) * 1000,
                        "model": data.get("model") or self.model,
                        "error": None,
                    }
                except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                    last = f"{type(exc).__name__}: {exc}"
                    if attempt < retries:
                        await asyncio.sleep(2**attempt)
                        continue
            return {
                "text": "",
                "reasoning": "",
                "finish_reason": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "latency_ms": None,
                "model": self.model,
                "error": last or "unknown",
            }

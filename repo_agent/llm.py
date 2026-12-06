"""Thin wrapper around the Anthropic SDK (Claude Opus 5.5 by default).

* Server-side refusal fallback is on by default (`fallbacks="default"`): if the safety
  classifier declines a request, the API transparently retries it on a fallback model.
  Disable with REPO_AGENT_FALLBACKS=0.
* Top-level automatic prompt caching: the stable system prompt + tool list are cached,
  so a multi-step tool loop doesn't pay full price for the repo summary on every step.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import config

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    pass


def has_credentials() -> bool:
    """Best-effort check so the app can degrade to retrieval-only mode instead of crashing."""
    if config.PROVIDER == "scripted":
        return True
    if config.PROVIDER == "openai_compatible":
        return bool(os.environ.get(config.API_KEY_ENV))
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    if os.environ.get("ANTHROPIC_PROFILE") or os.environ.get("ANTHROPIC_IDENTITY_TOKEN_FILE"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


class LLM:
    def __init__(self, model: str | None = None, client: Any = None, provider: str | None = None,
                 base_url: str | None = None, api_key: str | None = None):
        """provider/base_url/api_key override repo_agent.toml (e.g. chosen in the web UI for this session)."""
        self.model = model or config.MODEL
        self.provider = provider or (config.PROVIDER if client is None else getattr(client, "provider", "anthropic"))
        if self.provider not in config.SUPPORTED_PROVIDERS:
            raise LLMError(f"Провайдер {self.provider!r} не поддерживается: {sorted(config.SUPPORTED_PROVIDERS)}")
        if client is None and self.provider == "scripted":
            from .scripted import ScriptedClient
            client = ScriptedClient()
            self.model = model or "scripted"
        if client is None and self.provider == "openai_compatible":
            from .openai_compat import OpenAICompatClient
            key = api_key or os.environ.get(config.API_KEY_ENV or "", "")
            base = base_url or config.BASE_URL
            if not base:
                raise LLMError("Для openai_compatible нужен адрес API (base_url).")
            if not key:
                raise LLMError(f"Не задан ключ провайдера ({config.API_KEY_ENV or 'api key'}).")
            client = OpenAICompatClient(base, key, timeout=config.LLM_TIMEOUT, max_retries=config.LLM_MAX_RETRIES)
        elif client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key or None, timeout=config.LLM_TIMEOUT,
                                         max_retries=config.LLM_MAX_RETRIES)
        self.client = client
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "calls": 0}

    def create(self, *, messages: list, system: Any = None, tools: list | None = None,
               effort: str = "medium", max_tokens: int = 16000, output_format: dict | None = None,
               tool_choice: dict | None = None):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "cache_control": {"type": "ephemeral"},
            "output_config": {"effort": effort},
        }
        if system is not None:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        if output_format:
            kwargs["output_config"]["format"] = output_format
        if config.FALLBACKS_SETTING and self.provider == "anthropic":
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        resp = self._call(kwargs)
        self._track(resp)
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            cat = getattr(details, "category", None) if details else None
            raise LLMError(f"Модель отказалась отвечать (refusal, category={cat}).")
        return resp

    def _call(self, kwargs: dict):
        from .openai_compat import ProviderError
        try:
            import anthropic
        except ImportError:  # pragma: no cover
            anthropic = None
        try:
            resp = self.client.beta.messages.create(**kwargs)
            if getattr(resp, "content", None) is None or getattr(resp, "stop_reason", None) is None:
                raise LLMError("Некорректный ответ модели (нет content/stop_reason).")
            return resp
        except LLMError:
            raise
        except ProviderError as e:
            raise LLMError(f"Провайдер {config.PROVIDER}: {e}") from e
        except anthropic.AuthenticationError as e:
            raise LLMError("Нет доступа к Claude API: задайте ANTHROPIC_API_KEY.") from e
        except anthropic.BadRequestError as e:
            raise LLMError(f"Некорректный запрос к API: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Превышен лимит запросов к API, попробуйте позже.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Ошибка API ({e.status_code}): {e.message}") from e
        except anthropic.APITimeoutError as e:
            raise LLMError(f"Claude API не ответил за {config.LLM_TIMEOUT:.0f} с (таймаут).") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Нет соединения с Claude API.") from e
        except Exception as e:  # any other client failure must not crash the agent loop
            raise LLMError(f"Ошибка клиента модели: {type(e).__name__}: {e}") from e

    def _track(self, resp) -> None:
        u = getattr(resp, "usage", None)
        self.usage["calls"] += 1
        if u is None:
            return
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
            self.usage[k] += getattr(u, k, 0) or 0

    @staticmethod
    def text_of(resp) -> str:
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()

    def complete(self, prompt: str, system: str | None = None, effort: str = "medium",
                 max_tokens: int = 16000) -> str:
        resp = self.create(messages=[{"role": "user", "content": prompt}], system=system,
                           effort=effort, max_tokens=max_tokens)
        return self.text_of(resp)

    def json(self, prompt: str, schema: dict, system: str | None = None, effort: str = "high",
             max_tokens: int = 16000) -> dict:
        """Structured output: the response is guaranteed to match `schema`."""
        resp = self.create(messages=[{"role": "user", "content": prompt}], system=system,
                           effort=effort, max_tokens=max_tokens,
                           output_format={"type": "json_schema", "schema": schema})
        if resp.stop_reason == "max_tokens":
            raise LLMError("Ответ обрезан по max_tokens — уменьшите объём входа.")
        return parse_json_loose(self.text_of(resp))


def parse_json_loose(text: str):
    """Strict providers return pure JSON; others may wrap it in ```json fences or add prose around it."""
    import re
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        a, b = t.find(open_c), t.rfind(close_c)
        if a != -1 and b > a:
            try:
                return json.loads(t[a:b + 1])
            except ValueError:
                continue
    raise LLMError(f"Модель вернула не JSON: {t[:200]}")

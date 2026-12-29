"""Chat model factory and token/cost accounting. Any provider init_chat_model supports works.

Visitors may bring their own Anthropic key. It arrives with one request, is used for that request's
model calls only, and is never stored or logged.
"""
import os
import threading
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler

from app import config


PROVIDER_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
                 "google_genai": "GOOGLE_API_KEY"}


def has_server_key(model: str | None = None) -> bool:
    """True when the server itself can call this model (its provider key is set, or it's the fake)."""
    model = model or config.CHAT_MODEL
    if model == "fake":
        return True
    env = PROVIDER_KEYS.get(model.split(":", 1)[0])
    return bool(os.getenv(env)) if env else True


def _make(model: str, api_key: str | None = None):
    if model == "fake":
        from app.llm_fake import FakeRAGModel

        return FakeRAGModel()
    extra = {"api_key": api_key} if api_key else {}
    return init_chat_model(model, max_tokens=config.LLM_MAX_TOKENS, timeout=config.LLM_TIMEOUT_S,
                           max_retries=2, **extra)


@lru_cache(maxsize=1)
def _server_llm():
    return _make(config.CHAT_MODEL)


def get_llm(api_key: str | None = None):
    # A visitor's key builds a fresh client for their request; it is never cached.
    return _make(config.BYOK_MODEL, api_key) if api_key else _server_llm()


def model_for(api_key: str | None) -> str:
    return config.BYOK_MODEL if api_key else config.CHAT_MODEL


@lru_cache(maxsize=1)
def get_vision_llm():
    return _make(config.VISION_MODEL)


def text_of(message) -> str:
    t = message.text
    return (t if isinstance(t, str) else t()).strip()


def price_for(model: str) -> tuple[float, float]:
    name = model.split(":", 1)[-1]
    return config.MODEL_PRICES.get(name, (0.0, 0.0))


class UsageTracker(BaseCallbackHandler):
    """Adds up tokens across every model call in one request, for cost per query."""

    def __init__(self, model: str | None = None):
        model = model or config.CHAT_MODEL
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
        self._price = price_for(model)
        self._lock = threading.Lock()

    def on_llm_end(self, response, **kwargs):
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                with self._lock:
                    self.input_tokens += usage.get("input_tokens", 0)
                    self.output_tokens += usage.get("output_tokens", 0)
        with self._lock:
            self.calls += 1

    def summary(self) -> dict:
        pin, pout = self._price
        cost = (self.input_tokens * pin + self.output_tokens * pout) / 1_000_000
        return {"llm_calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(cost, 6)}

"""Chat model factory and token/cost accounting. Any provider init_chat_model supports works."""
import threading
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler

from app import config


def _make(model: str):
    if model == "fake":
        from app.llm_fake import FakeRAGModel

        return FakeRAGModel()
    return init_chat_model(model, max_tokens=config.LLM_MAX_TOKENS, timeout=config.LLM_TIMEOUT_S,
                           max_retries=2)


@lru_cache(maxsize=1)
def get_llm():
    return _make(config.CHAT_MODEL)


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

    def __init__(self, model: str = config.CHAT_MODEL):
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

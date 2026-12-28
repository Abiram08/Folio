"""A deterministic stand-in for the chat model (CHAT_MODEL=fake), so the whole app, including
streaming, can be run and tested end to end without an API key. Never used in production."""
import re
from collections.abc import Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


def _reply(messages) -> str:
    system = str(messages[0].content) if messages else ""
    user = str(messages[-1].content) if messages else ""
    if system.startswith("You judge"):
        return "YES" if "<passage" in user else "NO"
    if system.startswith("Rewrite the user's latest"):
        return user.rsplit("Latest message:", 1)[-1].strip()
    if system.startswith("The search below"):
        return user.split("\n", 1)[0].removeprefix("Question:").strip()
    if system.startswith("You answer questions"):
        m = re.search(r'<passage id="1"[^>]*>\n(.*?)\n</passage>', user, re.S)
        first = (m.group(1) if m else "").strip().split("\n")
        quote = " ".join(first[:3])[:240]
        return f"(Test model) The most relevant passage says: “{quote}” [1]"
    return "NONE"


class FakeRAGModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "fake-rag"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = _reply(messages)
        msg = AIMessage(content=text, usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        for word in re.findall(r"\S+\s*", _reply(messages)):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=word))
            if run_manager:
                run_manager.on_llm_new_token(word, chunk=chunk)
            yield chunk

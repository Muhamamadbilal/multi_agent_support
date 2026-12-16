"""Test fixtures: a scripted fake LLM and a tiny hashing embedder, so tests run with no model or network."""
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

TMP = Path(tempfile.mkdtemp())
os.environ["DATA_DIR"] = str(TMP / "data")
os.environ["CHROMA_DIR"] = str(TMP / "chroma")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
(TMP / "data").mkdir(parents=True, exist_ok=True)
import shutil  # noqa: E402
shutil.copytree(ROOT / "data" / "policies", TMP / "data" / "policies", dirs_exist_ok=True)

from langchain_core.messages import AIMessage  # noqa: E402


def hash_embed(texts):
    """Bag-of-words hashing embedding: good enough to retrieve the right policy section in tests."""
    vecs = []
    for t in texts:
        v = [0.0] * 256
        for w in re.findall(r"[a-z]+", t.lower()):
            if len(w) > 3:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        vecs.append([x / n for x in v])
    return vecs


class FakeLLM:
    """Mimics a chat model: routes with keywords, answers policy questions by quoting the context,
    and calls order tools when it sees an order ID and email."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if isinstance(messages, str):  # router prompt
            from app.agents import keyword_route
            latest = messages.split("Latest message:")[-1].split("Route:")[0]
            return AIMessage(keyword_route(latest))
        system = messages[0].content
        last = messages[-1]
        if "policy excerpts" in system.lower():
            first = re.search(r"\[(\w+)\] (.+)", system.split("Policy excerpts:")[1])
            return AIMessage(f"{first.group(2)[:120]} [{first.group(1)}]") if first else AIMessage("NOT_FOUND")
        if "order support agent" in system:
            if last.type == "tool":
                return AIMessage(f"Here is what I found: {last.content[:150]}")
            text = last.content
            oid, email = re.search(r"ORD-\d+", text), re.search(r"[\w.]+@[\w.]+", text)
            if not (oid and email):
                return AIMessage("Please share your order ID and the email used for the order.")
            name = "request_return" if "return" in text.lower() else "track_shipment" if "track" in text.lower() else "get_order_status"
            args = {"order_id": oid.group(), "email": email.group()}
            if name == "request_return":
                args["reason"] = "changed my mind"
            return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "call_1"}])
        return AIMessage("Hello! How can I help you today?")


@pytest.fixture(scope="session")
def system():
    from app.agents import SupportSystem
    from app.knowledge import KnowledgeBase
    return SupportSystem(llm=FakeLLM(), kb=KnowledgeBase(embedder=hash_embed))

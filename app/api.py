"""FastAPI service for the multi-agent support system.

    uvicorn app.api:app --reload        then open http://localhost:8000
"""
import time
import uuid
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.agents import SupportSystem
from app.llm import model_name

app = FastAPI(title="ShopNest Multi-Agent Support API", version="1.0.0")
SESSIONS: dict = defaultdict(list)
STATIC = Path(__file__).parent / "static"


@app.exception_handler(Exception)
def show_error(request, exc):
    """Startup errors (embedding model download, missing package...) reach the chat page as readable JSON.
    The full traceback is still printed in the terminal."""
    return JSONResponse(status_code=500, content={"detail": f"Startup error: {type(exc).__name__}: {exc}"})


@lru_cache
def get_system() -> SupportSystem:
    return SupportSystem()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    route: str
    agents: list
    sources: list
    tool_calls: list
    ticket_id: str | None
    latency_s: float


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(system: SupportSystem = Depends(get_system)):
    return {"status": "ok", "model": model_name(), "knowledge_chunks": system.kb.count()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, system: SupportSystem = Depends(get_system)):
    session_id = req.session_id or uuid.uuid4().hex
    started = time.perf_counter()
    try:
        out = system.ask(req.message, SESSIONS[session_id])
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Agent error: {exc}") from exc
    SESSIONS[session_id] += [{"role": "user", "content": req.message}, {"role": "assistant", "content": out["answer"]}]
    SESSIONS[session_id] = SESSIONS[session_id][-12:]
    return ChatResponse(session_id=session_id, latency_s=round(time.perf_counter() - started, 2), **out)


@app.post("/ingest")
def ingest(system: SupportSystem = Depends(get_system)):
    return {"chunks_indexed": system.kb.ingest()}


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"cleared": session_id}

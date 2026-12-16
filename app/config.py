"""Settings, read from environment variables (or a .env file)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
POLICY_DIR = DATA_DIR / "policies"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BASE_DIR / ".chroma"))

# "ollama" (local, default) or "openai" (OpenAI, or any OpenAI-compatible API such as Groq)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
RAG_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "1.2"))  # above this, retrieval counts as "not found"
MAX_TOOL_STEPS = 4

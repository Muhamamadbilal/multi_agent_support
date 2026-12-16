"""LLM factory: local Llama 3.1 through Ollama, or an OpenAI-compatible API."""
from app import config


def get_llm():
    if config.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=config.OPENAI_MODEL, base_url=config.OPENAI_BASE_URL,
                          api_key=config.OPENAI_API_KEY, temperature=0)
    from langchain_ollama import ChatOllama
    return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0)


def model_name() -> str:
    return config.OPENAI_MODEL if config.LLM_PROVIDER == "openai" else config.OLLAMA_MODEL

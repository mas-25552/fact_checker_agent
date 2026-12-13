"""Configuration, LLM factory, and web search client helpers."""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from tavily import TavilyClient

load_dotenv()

DEFAULT_GROQ_MODEL = os.getenv("HORIZON_LLM_MODEL", "openai/gpt-oss-120b")
DEFAULT_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

AVAILABLE_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]


def resolve_api_key(ui_key: str | None, env_var: str) -> str:
    """Return a trimmed API key from the UI input or fall back to environment variables."""
    if ui_key and ui_key.strip():
        return ui_key.strip()
    return os.getenv(env_var, "").strip()


def get_fact_check_llm(
    groq_api_key: str | None = None,
    model_name: str | None = None,
    temperature: float = 0,
    max_tokens: int = 8192,
) -> ChatOpenAI:
    """Instantiate a ChatOpenAI client backed by Groq's OpenAI-compatible API."""
    api_key = resolve_api_key(groq_api_key, "GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set the GROQ_API_KEY environment variable before running the agent."
        )

    return ChatOpenAI(
        model=model_name or os.getenv("HORIZON_LLM_MODEL", "openai/gpt-oss-120b"),
        api_key=SecretStr(api_key),
        base_url="https://api.groq.com/openai/v1",
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_llm(
    groq_api_key: str,
    model_name: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 8192,
) -> ChatOpenAI:
    """Instantiate a Groq-backed ChatOpenAI client with the given API key and model."""
    return get_fact_check_llm(
        groq_api_key=groq_api_key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_tavily_client(tavily_api_key: str | None = None) -> TavilyClient:
    """Instantiate a TavilyClient, raising RuntimeError if TAVILY_API_KEY is missing."""
    api_key = resolve_api_key(tavily_api_key, "TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set the TAVILY_API_KEY environment variable before using web search."
        )
    return TavilyClient(api_key=api_key)

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://copilot:copilot@localhost:5432/copilot"

    # Model provider: "auto" picks anthropic when ANTHROPIC_API_KEY is set, else openai_compat
    # when LLM_API_KEY / GEMINI_API_KEY is set. See app/providers.py.
    llm_provider: str = "auto"
    llm_model: str = "claude-opus-5-5"
    compat_base_url: str = ""  # blank: preset for GROQ_API_KEY / GEMINI_API_KEY
    compat_model: str = ""  # blank: the preset's default model
    compat_min_interval_s: float = 0.0  # e.g. 6 for a 10-requests-per-minute free tier
    judge_model: str = ""  # eval judge; blank: claude-haiku-5-5 or the preset's judge model
    llm_effort: str = "low"  # support answers are short; raise for harder routes after evals
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    rerank_enabled: bool = True
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120
    top_k: int = 5
    candidates_k: int = 20  # retrieved per method before fusion
    docs_dir: str = "data/policies"

    # Agent
    agent_effort: str = "medium"
    max_tool_rounds: int = 8
    mcp_url: str = "http://localhost:8001/mcp"
    supervisor_key: str = ""  # required to approve actions; empty disables approvals

    # Router: a small fine-tuned model behind any OpenAI-compatible server (vLLM in this repo)
    # that does triage instead of the main LLM. Blank router_base_url: the main LLM triages.
    router_base_url: str = ""  # e.g. http://localhost:8002/v1
    router_model: str = "novamart-router"
    router_disable_thinking: bool = True  # Qwen3 chat template: match how the router was trained


@lru_cache
def get_settings() -> Settings:
    return Settings()

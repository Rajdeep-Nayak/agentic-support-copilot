from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://copilot:copilot@localhost:5432/copilot"
    llm_model: str = "claude-opus-5-5"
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


@lru_cache
def get_settings() -> Settings:
    return Settings()

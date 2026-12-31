from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://copilot:copilot@localhost:5432/copilot"
    db_pool_size: int = 10  # connections per process, per pool (sync and async)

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
    embed_batch_size: int = 8  # ONNX Runtime keeps its peak memory: big batches cost ~240 MiB
    rerank_enabled: bool = True
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_pool: int = 15  # fused candidates the cross-encoder rescores
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120
    top_k: int = 5
    candidates_k: int = 20  # retrieved per method before fusion
    docs_dir: str = "data/policies"

    # Agent
    agent_effort: str = "medium"
    max_tool_rounds: int = 8
    mcp_url: str = "http://localhost:8001/mcp"
    mcp_token: str = ""  # shared secret between the API and the MCP server
    max_concurrent_turns: int = 20  # one lock connection is held for each running turn
    supervisor_key: str = ""  # required to approve actions; empty disables approvals

    # Router: a small fine-tuned model behind any OpenAI-compatible server (vLLM in this repo)
    # that does triage instead of the main LLM. Blank router_base_url: the main LLM triages.
    router_base_url: str = ""  # e.g. http://localhost:8002/v1
    router_model: str = "novamart-router"
    router_disable_thinking: bool = True  # Qwen3 chat template: match how the router was trained
    triage_context_turns: int = 4  # earlier messages the main model sees when triaging

    # Sessions and the public demo
    session_secret: str = ""  # signs session tokens; blank: random per process
    session_ttl_hours: float = 24
    header_auth: bool = True  # accept X-Customer-Id (dev and tests); false in any deployment
    demo_mode: bool = False  # POST /demo/session hands each visitor a private sandbox
    sandbox_ttl_hours: float = 24

    # Rate limits (0 disables a rule), keyed by client IP
    trust_proxy: bool = False  # take the client IP from X-Forwarded-For (behind a proxy)
    rate_chat_per_minute: int = 0
    rate_chat_per_day: int = 0
    rate_sessions_per_hour: int = 0
    trusted_proxy_hops: int = 1  # proxies in front that append to X-Forwarded-For
    daily_model_budget: int = 0  # model-backed requests per UTC day, site-wide


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Configuration management."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ASTA_", env_file=".env", extra="ignore")
    
    # Semantic Scholar
    ss_api_key: str | None = None
    ss_timeout: int = 30
    
    # LLM
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1024
    
    # Graph
    default_depth: int = 10
    min_depth: int = 5
    max_depth: int = 20
    top_k: int = 5
    
    # UI
    default_query: str = "Chain of Thought Prompting"


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config

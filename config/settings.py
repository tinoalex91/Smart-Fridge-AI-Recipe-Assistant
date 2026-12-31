"""Central configuration. Every value can be overridden through environment variables or `.env`."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Used when MODEL_NAME / VISION_MODEL_NAME are blank. Both models accept images and tools.
DEFAULT_MODELS = {
    "ollama": "qwen3-vl:4b-instruct",
    "huggingface": "google/gemma-4-31B-it",
}


class Settings(BaseSettings):
    # `env_ignore_empty` makes a blank line such as `HF_TOKEN=` mean "not set".
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_ignore_empty=True, extra="ignore", populate_by_name=True
    )

    # Models
    model_provider: Literal["ollama", "huggingface"] = "ollama"
    model_name: str = ""
    vision_model_name: str = ""
    hf_token: SecretStr | None = Field(
        None, validation_alias=AliasChoices("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN")
    )
    hf_inference_provider: str = "auto"
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(8192, ge=2048)

    # Generation
    temperature: float = Field(0.5, ge=0, le=2)
    extraction_temperature: float = Field(0.1, ge=0, le=2)
    max_output_tokens: int = Field(900, ge=64)
    extraction_max_output_tokens: int = Field(1200, ge=64)
    streaming_enabled: bool = True

    # Reliability
    request_timeout: float = Field(120, gt=0)
    tavily_timeout: float = Field(25, gt=0)
    max_retries: int = Field(2, ge=0, le=5)
    retry_delay: float = Field(1.0, ge=0)
    max_tool_rounds: int = Field(4, ge=1, le=10)
    max_search_attempts: int = Field(2, ge=1, le=5)

    # Search
    tavily_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("TAVILY_API_KEY", "Tavily_API_KEY")
    )
    tavily_max_results: int = Field(8, ge=1, le=20)
    max_recommendations: int = Field(3, ge=1, le=6)

    # Images
    max_image_mb: float = Field(10, gt=0)
    max_image_edge: int = Field(1280, ge=256)
    confidence_threshold: float = Field(0.8, ge=0, le=1)

    # LangSmith: both the older LANGCHAIN_* and the newer LANGSMITH_* names are accepted.
    tracing_enabled: bool = Field(
        False, validation_alias=AliasChoices("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING")
    )
    langsmith_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("LANGCHAIN_API_KEY", "LANGSMITH_API_KEY")
    )
    langsmith_project: str = Field(
        "smart-fridge-recipe-agent",
        validation_alias=AliasChoices("LANGCHAIN_PROJECT", "LANGSMITH_PROJECT"),
    )

    @property
    def text_model(self) -> str:
        return self.model_name or DEFAULT_MODELS[self.model_provider]

    @property
    def vision_model(self) -> str:
        return self.vision_model_name or DEFAULT_MODELS[self.model_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_tracing(settings: Settings | None = None) -> bool:
    """Export LangSmith settings for the SDK, which reads `os.environ` rather than `.env`.

    Tracing is switched off when no key is configured, so that every run does not log a 401.
    """
    settings = settings or get_settings()
    enabled = settings.tracing_enabled and settings.langsmith_api_key is not None
    os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = str(enabled).lower()
    if enabled and settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return enabled

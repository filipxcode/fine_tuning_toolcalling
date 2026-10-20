from typing import Literal

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelSpec(BaseModel):
    name: str  
    provider: Literal["vllm", "openai", "google"]
    model: str  
    temperature: float | None = 0.0 
    max_concurrency: int = 4


class ApiConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    max_concurrency: int = 3
    max_tokens: int = 1024
    vllm_base_url: str = "http://127.0.0.2:8010/v1"
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    openai_model: str | None = None  
    gemini_model: str | None = None  

    def models(self) -> list[ModelSpec]:
        specs = [
            ModelSpec(name="qwen-base", provider="vllm", model="qwen-base"),
            ModelSpec(name="qwen-ft", provider="vllm", model="qwen-ft"),
        ]
        if self.openai_model:
            specs.append(ModelSpec(name="openai", provider="openai", model=self.openai_model))
        if self.gemini_model:
            specs.append(ModelSpec(name="gemini", provider="google", model=self.gemini_model))
        return specs

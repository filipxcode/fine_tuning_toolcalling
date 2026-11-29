from typing import Literal

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelSpec(BaseModel):
    name: str  
    provider: Literal["vllm", "openai", "google", "anthropic"]
    model: str  
    temperature: float | None = 0.0 
    max_concurrency: int = 4


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_concurrency: int = 16  # semafor dla OpenAI
    max_tokens: int = 1024
    vllm_base_url: str = "http://127.0.0.2:8010/v1"
    agent_model: str = "qwen0.5b-ft"  # model systemu agentowego (nazwa adaptera w vLLM, --lora-modules)
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_model: str | None = None  
    openai_reasoning_effort: str | None = None  
    gemini_model: str | None = None  
    claude_model: str | None = None  

    def models(self) -> list[ModelSpec]:
        specs = [
            ModelSpec(name="qwen-base", provider="vllm", model="qwen-base"),
            ModelSpec(name="qwen-ft", provider="vllm", model="qwen-ft"),
        ]
        if self.openai_model:
            specs.append(ModelSpec(name="openai", provider="openai", model=self.openai_model, max_concurrency=self.api_concurrency))
        if self.gemini_model:
            specs.append(ModelSpec(name="gemini", provider="google", model=self.gemini_model, max_concurrency=self.api_concurrency))
        if self.claude_model:
            specs.append(ModelSpec(name="claude", provider="anthropic", model=self.claude_model, temperature=None,
                                   max_concurrency=self.api_concurrency))
        return specs

    def agent_spec(self) -> ModelSpec:
        return ModelSpec(name=self.agent_model, provider="vllm", model=self.agent_model)

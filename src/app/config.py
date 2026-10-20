from pydantic_settings import BaseSettings

class ModelConfig(BaseSettings):
    model: str

class ApiConfig(BaseSettings):
    max_concurrency: int = 3
    
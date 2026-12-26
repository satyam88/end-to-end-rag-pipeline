from pydantic import SecretStr
from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    APP_NAME: str = "RagForge"
    APP_VERSION: str = "2.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    LOG_LEVEL: str = "INFO"
    # set it in .env; the app does not start without it
    OPENAI_API_KEY: SecretStr
    # local Qdrant in Docker; set QDRANT_API_KEY only for Qdrant Cloud
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    COLLECTION_NAME: str = "ragforge_openai"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIM: int = 1536
    LLM_MODEL: str = "gpt-6-luna"
    LLM_REASONING_EFFORT: str = "low"
    EVAL_LLM_MODEL: str = ""
    EVAL_TIMEOUT_SECONDS: float = 60.0

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def eval_model(self) -> str:
        return self.EVAL_LLM_MODEL or self.LLM_MODEL

@lru_cache
def get_settings() -> Settings:
    return Settings()

settings = get_settings()

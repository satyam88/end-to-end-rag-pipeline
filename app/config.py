from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    APP_NAME: str = "RagForge"
    APP_VERSION: str = "1.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    LOG_LEVEL: str = "INFO"
    OPENAI_API_KEY: str
    QDRANT_URL: str
    QDRANT_API_KEY: str
    COLLECTION_NAME: str = "ragforge_documents"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.0
    RAGAS_LLM_MODEL: str = ""
    RAGAS_TIMEOUT_SECONDS: float = 30.0
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "ragforge-production"

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def ragas_model(self) -> str:
        return self.RAGAS_LLM_MODEL or self.LLM_MODEL

@lru_cache
def get_settings() -> Settings:
    return Settings()

settings = get_settings()

from functools import lru_cache
from langchain_openai import OpenAIEmbeddings
from app.config import settings

@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    # chunks are far below the 8,192 token limit, so the local length check is not needed
    return OpenAIEmbeddings(model=settings.EMBEDDING_MODEL, dimensions=settings.EMBEDDING_DIM, check_embedding_ctx_length=False, api_key=settings.OPENAI_API_KEY)

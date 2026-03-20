from langchain.schema import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import Distance, VectorParams
from app.config import settings
from app.core.embeddings import get_embeddings
from app.utils.logger import get_logger

logger = get_logger(__name__)

class VectorStore:
    def __init__(self):
        self.embeddings = get_embeddings()
        self.collection = settings.COLLECTION_NAME

    def _sync_client(self): return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
    def _async_client(self): return AsyncQdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)

    async def _ensure_collection(self, client):
        collections = await client.get_collections()
        if self.collection not in [c.name for c in collections.collections]:
            await client.create_collection(self.collection, vectors_config=VectorParams(size=1536, distance=Distance.COSINE))
            logger.info(f"Created collection: {self.collection}")

    async def add_documents(self, docs: list[Document]) -> list[str]:
        client = self._async_client()
        await self._ensure_collection(client)
        store = QdrantVectorStore(client=self._sync_client(), collection_name=self.collection, embedding=self.embeddings)
        ids = store.add_documents(docs)
        await client.close()
        return ids

    async def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        store = QdrantVectorStore(client=self._sync_client(), collection_name=self.collection, embedding=self.embeddings)
        return store.similarity_search(query, k=k)

    async def get_collection_info(self) -> dict:
        client = self._async_client()
        try:
            info = await client.get_collection(self.collection)
            return {"total_vectors": info.points_count or 0, "status": str(info.status)}
        except Exception:
            return {"total_vectors": 0, "status": "not_found"}
        finally:
            await client.close()

    async def delete_collection(self):
        client = self._async_client()
        await client.delete_collection(self.collection)
        await client.close()

    def as_retriever(self, k: int = 4):
        store = QdrantVectorStore(client=self._sync_client(), collection_name=self.collection, embedding=self.embeddings)
        return store.as_retriever(search_kwargs={"k": k})

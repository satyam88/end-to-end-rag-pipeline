import uuid
from langchain_core.documents import Document
from qdrant_client import AsyncQdrantClient, QdrantClient, models
from app.config import settings
from app.core.embeddings import get_embeddings
from app.utils.logger import get_logger

logger = get_logger(__name__)

class VectorStore:
    """Stores chunks in Qdrant: one point = vector + payload {page_content, metadata}."""

    def __init__(self):
        self.embeddings = get_embeddings()
        self.collection = settings.COLLECTION_NAME

    def _sync_client(self): return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY or None)
    def _async_client(self): return AsyncQdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY or None)

    async def _ensure_collection(self, client):
        if not await client.collection_exists(self.collection):
            await client.create_collection(self.collection, vectors_config=models.VectorParams(size=settings.EMBEDDING_DIM, distance=models.Distance.COSINE))
            logger.info(f"Created collection: {self.collection}")

    async def add_documents(self, docs: list[Document]) -> list[str]:
        client = self._async_client()
        await self._ensure_collection(client)
        vectors = await self.embeddings.aembed_documents([d.page_content for d in docs])
        ids = [str(uuid.uuid4()) for _ in docs]
        await client.upsert(self.collection, points=[
            models.PointStruct(id=i, vector=v, payload={"page_content": d.page_content, "metadata": d.metadata})
            for i, v, d in zip(ids, vectors, docs)
        ])
        await client.close()
        return ids

    def search(self, query: str, k: int = 4) -> list[Document]:
        client = self._sync_client()
        if not client.collection_exists(self.collection):
            return []
        hits = client.query_points(self.collection, query=self.embeddings.embed_query(query), limit=k).points
        return [Document(page_content=h.payload["page_content"], metadata={**h.payload["metadata"], "score": round(h.score, 3)}) for h in hits]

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

import time
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.api.schemas import QueryRequest, QueryResponse, SearchRequest, SearchResponse, SourceDocument
from app.core.rag_chain import RagChain
from app.core.vector_store import VectorStore
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

@router.post("", response_model=QueryResponse)
async def query(request: QueryRequest):
    start = time.time()
    try:
        chain = RagChain()
        result = await chain.invoke(question=request.question, top_k=request.top_k, include_sources=request.include_sources, enable_evaluation=request.enable_evaluation)
        result["processing_time_ms"] = round((time.time() - start) * 1000, 2)
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(500, f"Query failed: {str(e)}")

@router.post("/stream")
async def query_stream(request: QueryRequest):
    async def token_generator():
        try:
            chain = RagChain()
            async for token in chain.stream(question=request.question, top_k=request.top_k):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"
    return StreamingResponse(token_generator(), media_type="text/event-stream")

@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    try:
        vs = VectorStore()
        docs = await vs.similarity_search(request.query, k=request.top_k)
        return SearchResponse(query=request.query, results=[SourceDocument(content=d.page_content, metadata=d.metadata) for d in docs], total_found=len(docs))
    except Exception as e:
        raise HTTPException(500, f"Search failed: {str(e)}")

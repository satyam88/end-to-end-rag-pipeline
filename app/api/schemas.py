from pydantic import BaseModel, Field
from typing import Optional

class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_created: int
    document_ids: list[str]

class DocumentInfo(BaseModel):
    collection_name: str
    total_vectors: int
    embedding_model: str
    chunk_size: int
    chunk_overlap: int

class DeleteResponse(BaseModel):
    message: str
    collection_name: str

class SourceDocument(BaseModel):
    content: str
    metadata: dict

class EvaluationResult(BaseModel):
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    evidence: Optional[str] = None
    evaluation_time_ms: Optional[float] = None
    error: Optional[str] = None

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    include_sources: bool = True
    enable_evaluation: bool = False
    top_k: int = Field(default=4, ge=1, le=10)

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: Optional[list[SourceDocument]] = None
    processing_time_ms: float
    evaluation: Optional[EvaluationResult] = None

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)

class SearchResponse(BaseModel):
    query: str
    results: list[SourceDocument]
    total_found: int

class HealthResponse(BaseModel):
    status: str
    app: str
    version: str

class ReadinessResponse(BaseModel):
    status: str
    vector_store: str
    details: Optional[dict] = None

from fastapi import APIRouter
from app.api.schemas import HealthResponse, ReadinessResponse
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok", app=settings.APP_NAME, version=settings.APP_VERSION)

@router.get("/health/ready", response_model=ReadinessResponse)
async def readiness_check():
    from app.core.vector_store import VectorStore
    try:
        vs = VectorStore()
        info = await vs.get_collection_info()
        return ReadinessResponse(status="ready", vector_store="connected", details=info)
    except Exception as e:
        logger.warning(f"Readiness check failed: {e}")
        return ReadinessResponse(status="degraded", vector_store="disconnected", details={"error": str(e)})

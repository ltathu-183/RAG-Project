# app/api/routes/health.py

import psutil

from fastapi import (
    APIRouter,
    Depends,
)

from app.api.deps import (
    get_vector_service,
    get_llm_service,
)

from app.services.vector_service import VectorService
from app.services.llm_service import LLMService


router = APIRouter()


@router.get("/")
async def health_check(
    vector_service: VectorService = Depends(
        get_vector_service
    ),
    llm_service: LLMService = Depends(
        get_llm_service
    ),
):

    return {

        "status": "healthy",

        "services": {
            "vector_db": vector_service.is_ready(),
            "llm": llm_service.is_ready(),
        },

        "system": {
            "cpu_percent": psutil.cpu_percent(),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage('/').percent,
        }
    }
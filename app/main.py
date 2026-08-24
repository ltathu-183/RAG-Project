import asyncio, os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.core.logger import logger
from app.api.deps import get_queue_manager, get_vector_service, get_document_service
from app.workers.document_worker import DocumentWorker
from app.api.v1.endpoints import documents, health
from app.api.v1.endpoints import chat
from app.observability.prometheus_middleware import PrometheusMiddleware, get_metrics
from fastapi.responses import Response

settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG API...")
    try:
        for p in [settings.DATA_PATH, settings.VECTOR_DB_PATH, settings.METADATA_PATH, settings.LOGS_PATH]:
            os.makedirs(p, exist_ok=True)
        
        qm, vs, ds = get_queue_manager(), get_vector_service(), get_document_service()
        await qm.recover_orphaned_tasks()
        
        if await vs.load_local():
            logger.info("FAISS index loaded")
        else:
            logger.warning("️ No index. Upload documents to build.")
            
        worker = DocumentWorker(qm, ds, vs)
        app.state.worker_task = asyncio.create_task(worker.start())
        app.state.worker = worker
        logger.info("Application ready")
        yield
    except Exception as e:
        logger.exception("Startup failed"); raise e
    finally:
        w = getattr(app.state, "worker", None)
        if w: await w.stop()
        logger.info("Shutdown complete")

app = FastAPI(title=settings.APP_NAME, version=settings.VERSION, lifespan=lifespan)

# Add Prometheus middleware for metrics collection
app.add_middleware(PrometheusMiddleware)

app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS if not settings.DEBUG else ["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

app.include_router(documents.router, prefix=f"{settings.API_PREFIX}/documents", tags=["Documents"])
app.include_router(health.router, prefix=f"{settings.API_PREFIX}/health", tags=["Health"])
app.include_router(chat.router, prefix=f"{settings.API_PREFIX}/chat", tags=["Chat"])

# Prometheus metrics endpoint
@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint — returns plain text for Prometheus scraping."""
    return Response(content=get_metrics(), media_type="text/plain; version=0.0.4")

@app.get("/")
async def root(): return {"name": settings.APP_NAME, "version": settings.VERSION, "status": "running"}
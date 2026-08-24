# app/api/deps.py
from functools import lru_cache
from app.core.config import Settings, settings
from app.core.queue_manager import QueueManager
from app.services.document_service import DocumentService
from app.services.vector_service import VectorService
from app.services.llm_service import LLMService

_qm = _ds = _vs = _llm = None

@lru_cache()
def get_settings() -> Settings: return settings
def get_queue_manager() -> QueueManager:
    global _qm
    if _qm is None: _qm = QueueManager(settings.QUEUE_FILE)
    return _qm
def get_document_service() -> DocumentService:
    global _ds
    if _ds is None: _ds = DocumentService(data_path=settings.DATA_PATH, metadata_db_path=f"{settings.METADATA_PATH}/metadata.db")
    return _ds
def get_vector_service() -> VectorService:
    global _vs
    if _vs is None: _vs = VectorService(db_path=settings.VECTOR_DB_PATH, embedding_model=settings.EMBEDDING_MODEL, metadata_db_path=f"{settings.METADATA_PATH}/metadata.db")
    return _vs
def get_llm_service():
    global _llm
    if _llm is None:
        # Pass the settings field directly. 
        # The __init__ above will handle the SecretStr extraction.
        _llm = LLMService(api_key=settings.GEMINI_API_KEY)
    return _llm

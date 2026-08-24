from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Optional

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    APP_NAME: str = "RAG"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = False
    GEMINI_API_KEY: str = ""

    # Paths
    DATA_PATH: str = "data"
    VECTOR_DB_PATH: str = "vector_db"
    LOGS_PATH: str = "logs"
    METADATA_PATH: str = "metadata"
    QUEUE_FILE: str = "queue.json"

    # Embedding 
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2" 
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_BATCH_SIZE: int = 32

    # Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # Worker & Queue
    WORKER_MAX_CONCURRENCY: int = 2
    WORKER_INTERVAL_SECONDS: int = 15
    RETRY_ON_429_SECONDS: int = 3600
    MAX_RETRIES: int = 3
    RETRY_BASE_DELAY_MIN: int = 5

    # Retrieval
    TOP_K: int = 3
    SCORE_THRESHOLD: float = 0.75
    MAX_TOP_K: int = 20
    AUDIT_LOG_PATH: str = "logs/audit.jsonl"

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Phase 4: Observability
    PROMETHEUS_ENABLED: bool = True
    
    # Langfuse (Phase 4 tracing)
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"

    LANGFUSE_ENABLED: bool = False
    LANGFUSE_PUBLIC_KEY: Optional[str] = None
    LANGFUSE_SECRET_KEY: Optional[str] = None
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

settings = Settings()

def get_settings():
    """Wrapper để tương thích với dependency injection"""
    return settings

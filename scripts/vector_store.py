from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def estimate_memory_requirements(model_name, context_size=4096):
    """Estimate VRAM requirements for GPU acceleration"""
    # Llama 3.2 1B: ~2GB base + 0.5GB per 1K tokens
    base_memory = 2.0  # GB
    context_memory = context_size * 0.0005  # GB per token
    embedding_memory = 0.5  # GB for multilingual-e5-small
    
    total_memory = base_memory + context_memory + embedding_memory
    return total_memory

def setup_gpu_faiss(vector_db, gpu_id=0):
    """Move FAISS index to GPU if available"""
    if torch.cuda.is_available():
        try:
            gpu_count = torch.cuda.device_count()
            gpu_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1e9  # GB
            
            logger.info(f"Found {gpu_count} GPU(s). Using GPU {gpu_id} with {gpu_memory:.1f}GB VRAM")
            
            # Check if we have enough VRAM
            required_memory = estimate_memory_requirements("llama3.2:1b")
            if gpu_memory >= required_memory:
                logger.info(f"GPU has sufficient VRAM ({gpu_memory:.1f}GB >= {required_memory:.1f}GB)")
                return vector_db.to_gpu(gpu_id)
            else:
                logger.warning(f"Insufficient VRAM: {gpu_memory:.1f}GB < {required_memory:.1f}GB. Using CPU")
                return vector_db
        except Exception as e:
            logger.error(f"Failed to setup GPU FAISS: {e}. Falling back to CPU")
            return vector_db
    else:
        logger.info("CUDA not available. Using CPU")
        return vector_db

def get_vector_store(documents, embedding_model, db_path, use_gpu=True):
    """Enhanced vector store with GPU optimization"""
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() and use_gpu else 'cpu'}
    )
    
    # KIỂM TRA CHẶT CHẼ: Phải có cả thư mục VÀ file index bên trong thì mới Load
    index_file = os.path.join(db_path, "index.faiss")
    
    if os.path.exists(index_file):
        logger.info(" Loading existing Vector DB...")
        try:
            vector_db = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
            
            # GPU optimization
            if use_gpu:
                vector_db = setup_gpu_faiss(vector_db)
            
            return vector_db
        except Exception as e:
            logger.error(f" Index lỗi: {e}. Đang tiến hành tạo mới...")
            # Nếu load lỗi (do lệch dimension), code sẽ chạy xuống dưới để tạo mới
    
    # TRƯỜNG HỢP TẠO MỚI: Nếu không có documents thì không thể tạo
    if not documents:
        logger.error(" Error: No documents provided to create Vector DB!")
        return None

    logger.info(" Creating new Vector DB...")
    # Đảm bảo thư mục cha tồn tại
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    
    vector_db = FAISS.from_documents(documents, embeddings)
    
    # GPU optimization
    if use_gpu:
        vector_db = setup_gpu_faiss(vector_db)
    
    vector_db.save_local(db_path)
    return vector_db

def get_gpu_info():
    """Get GPU information for monitoring"""
    if torch.cuda.is_available():
        gpu_info = {
            "gpu_count": torch.cuda.device_count(),
            "current_device": torch.cuda.current_device(),
            "device_name": torch.cuda.get_device_name(0),
            "memory_total": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "memory_allocated": torch.cuda.memory_allocated(0) / 1e9,
            "memory_cached": torch.cuda.memory_reserved(0) / 1e9
        }
        return gpu_info
    return {"gpu_count": 0, "message": "CUDA not available"}
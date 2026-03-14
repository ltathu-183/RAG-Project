from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os


def get_vector_store(documents, embedding_model, db_path):
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    
    # KIỂM TRA CHẶT CHẼ: Phải có cả thư mục VÀ file index bên trong thì mới Load
    index_file = os.path.join(db_path, "index.faiss")
    
    if os.path.exists(index_file):
        print("⚡ Loading existing Vector DB...")
        try:
            return FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
        except Exception as e:
            print(f"⚠️ Index lỗi: {e}. Đang tiến hành tạo mới...")
            # Nếu load lỗi (do lệch dimension), code sẽ chạy xuống dưới để tạo mới
    
    # TRƯỜNG HỢP TẠO MỚI: Nếu không có documents thì không thể tạo
    if not documents:
        print("❌ Error: No documents provided to create Vector DB!")
        return None

    print("🆕 Creating new Vector DB...")
    # Đảm bảo thư mục cha tồn tại
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    
    vector_db = FAISS.from_documents(documents, embeddings)
    vector_db.save_local(db_path)
    return vector_db
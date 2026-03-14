import os
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pdfplumber
from underthesea import word_tokenize
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

from scripts.data_loader import load_pdfs
from scripts.vector_store import get_vector_store

# --- CẤU HÌNH HỆ THỐNG ---
DB_FAISS_PATH = 'vector_db/db_faiss'
DATA_PATH = 'data/'
MODEL_NAME = "intfloat/multilingual-e5-large"

# 1. Khởi tạo bộ não nhúng (Embedding)
print("🧠 Đang khởi tạo Embedding model...")
embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)

# 2. Hàm xử lý dữ liệu PDF
def create_vector_db():
    print("📄 Đang quét thư mục data để tìm PDF...")
    documents = []
    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf"):
            path = os.path.join(DATA_PATH, file)
            with pdfplumber.open(path) as pdf:
                text_data = ""
                for page in pdf.pages:
                    content = page.extract_text()
                    if content:
                        text_data += word_tokenize(content, format="text") + "\n"
                
                # Cắt nhỏ đoạn văn (Chunking)
                chunks = [text_data[i:i+1000] for i in range(0, len(text_data), 1000)]
                for chunk in chunks:
                    documents.append(Document(page_content=chunk, metadata={"source": file}))
    
    # Tạo và lưu kho Vector xuống ổ cứng
    vector_db = FAISS.from_documents(documents, embeddings)
    vector_db.save_local(DB_FAISS_PATH)
    print(f"✅ Đã lưu kho tri thức vào: {DB_FAISS_PATH}")
    return vector_db

# 3. Hàm khởi động hệ thống (Logic chuyên nghiệp)
def load_system():
    if os.path.exists(DB_FAISS_PATH):
        print("⚡ Tìm thấy kho tri thức cũ, đang nạp lên...")
        # Cho phép nạp file an toàn
        return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        print("🆕 Kho tri thức trống. Bắt đầu tạo mới...")
        return create_vector_db()

# --- KHỞI CHẠY ---
llm = OllamaLLM(model="llama3")
vector_db = load_system()

template = """Bạn là chuyên gia phân tích tài chính. Dựa vào thông tin sau:
{context}
Câu hỏi: {question}
Trả lời chuyên sâu (Tiếng Việt):"""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])

def ask_ai(query):
    # Tìm kiếm với tiền tố 'query:' cho model E5
    related_docs = vector_db.similarity_search(f"query: {query}", k=3)
    context = "\n".join([f"[{d.metadata['source']}]: {d.page_content}" for d in related_docs])
    
    final_prompt = prompt.format(context=context, question=query)
    print("\n🤖 AI đang phân tích dữ liệu...")
    return llm.invoke(final_prompt)

if __name__ == "__main__":
    while True:
        q = input("\n❓ Bạn muốn hỏi gì? (exit để thoát): ")
        if q.lower() == 'exit': break
        print("-" * 50)
        print(ask_ai(q))
        print("-" * 50)
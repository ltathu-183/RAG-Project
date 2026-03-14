import streamlit as st
from dotenv import load_dotenv
import os
import shutil
import time
from scripts.data_loader import load_pdfs
from scripts.vector_store import get_vector_store
from scripts.re_ranker import re_rank_results
from scripts.logger import log_query, get_logs
from langchain_ollama import OllamaLLM

load_dotenv()

# --- CẤU HÌNH ---
DATA_PATH = os.getenv("DATA_PATH", "data/")
DB_FAISS_PATH = os.getenv("DB_FAISS_PATH", "vector_db/db_faiss")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2:1b")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

st.set_page_config(page_title="AI Research Assistant Pro", layout="wide", page_icon="🚀")

# --- KHỞI TẠO HỆ THỐNG ---
@st.cache_resource
def init_system():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
    docs = load_pdfs(DATA_PATH)
    if not docs:
        return None
    return get_vector_store(docs, EMBED_MODEL, DB_FAISS_PATH)

SYSTEM_PROMPT = """Bạn là một trợ lý AI nghiên cứu chuyên nghiệp. 
Chỉ sử dụng thông tin từ ngữ cảnh được cung cấp để trả lời câu hỏi. 
Nếu không có thông tin trong ngữ cảnh, hãy trả lời: 'Tôi không tìm thấy thông tin này trong tài liệu'. 
Tuyệt đối không tự bịa ra thông tin.

NGỮ CẢNH:
{context}

CÂU HỎI: {question}
TRẢ LỜI:"""

# --- SIDEBAR ---
with st.sidebar:
    st.title("📂 Quản lý tài liệu")
    uploaded_files = st.file_uploader("Tải lên PDF", type=["pdf"], accept_multiple_files=True)
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_path = os.path.join(DATA_PATH, uploaded_file.name)
            if not os.path.exists(file_path):
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
        st.success("Đã cập nhật tài liệu!")
        st.cache_resource.clear()
        st.rerun()
    st.markdown("### 📄 Tài liệu hiện có")

    if os.path.exists(DATA_PATH):
        files = os.listdir(DATA_PATH)
        
        if files:
            for f in files:
                st.write(f"📄 {f}")
        else:
            st.write("Chưa có tài liệu")
    st.markdown("---")
    temp = st.slider("Độ sáng tạo (Temperature)", 0.0, 1.0, 0.1)
    top_k_initial = st.number_input("Số đoạn tìm kiếm sơ bộ", 5, 20, 20)
    top_n_rerank = st.number_input("Số đoạn sau khi Re-rank", 1, 10, 8)

    st.markdown("---")
    if st.button("📊 Nhật ký Đánh giá (Logs)"):
        st.session_state.view_logs = not st.session_state.get("view_logs", False)

    if st.button("🗑️ Xóa sạch dữ liệu"):
        if os.path.exists(DATA_PATH): shutil.rmtree(DATA_PATH)
        if os.path.exists("vector_db"): shutil.rmtree("vector_db")
        st.cache_resource.clear()
        st.rerun()

# --- KHỞI TẠO ---
vector_db = init_system()
llm = OllamaLLM(model=MODEL_NAME, temperature=temp)

# --- HIỂN THỊ DASHBOARD LOGS (Nếu bật) ---
if st.session_state.get("view_logs"):
    st.subheader("📋 Hệ thống Giám sát Hiệu suất RAG")
    logs_df = get_logs()
    if logs_df is not None:
        st.dataframe(logs_df, use_container_width=True)
        st.download_button("📥 Tải File Gold Dataset", logs_df.to_csv(index=False).encode('utf-8-sig'), "rag_evaluation.csv", "text/csv")
    else:
        st.info("Chưa có dữ liệu truy vấn.")
    st.markdown("---")

# --- GIAO DIỆN CHAT ---
st.title("🚀 RAG AI Pro - Research Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Hỏi về tài liệu đã tải lên..."):
    if not vector_db:
        st.error("Vui lòng tải tài liệu lên trước!")
    else:
        # 1. User Message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. Assistant Message
        with st.chat_message("assistant"):
            start_time = time.time()
            
            with st.status("🔍 Đang truy xuất và Re-rank...") as status:
                # Bước 1: Retrieval
                initial_docs = vector_db.similarity_search(prompt, k=top_k_initial)
                # Bước 2: Re-rank
                refined_docs = re_rank_results(prompt, initial_docs, top_n=top_n_rerank)
                status.update(label="✅ Đã tối ưu xong ngữ cảnh!", state="complete")

            # Bước 3: LLM Generation
            context_text = "\n\n".join([f"[{d.metadata.get('source', 'Unknown')}]: {d.page_content}" for d in refined_docs])
            full_prompt = SYSTEM_PROMPT.format(context=context_text, question=prompt)
            
            with st.spinner("🤖 AI đang suy luận..."):
                response = llm.invoke(full_prompt)
                st.markdown(response)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            # --- LOGGING ---
            scores = [d.metadata.get('re_rank_score', 0) for d in refined_docs]
            log_query(prompt, refined_docs, response, scores, MODEL_NAME, processing_time)

            # Nguồn trích dẫn
            with st.expander("🎯 Chi tiết nguồn tham chiếu (Re-rank Score)"):
                for doc in refined_docs:
                    score = doc.metadata.get('re_rank_score', 0)
                    st.write(f"📄 **{doc.metadata.get('source', 'N/A')}** | Score: `{score:.4f}`")
                    st.caption(doc.page_content[:300] + "...")

        st.session_state.messages.append({"role": "assistant", "content": response})
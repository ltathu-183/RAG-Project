import streamlit as st
from dotenv import load_dotenv
import os
import shutil
import time
import json
from scripts.data_loader import load_pdfs
from scripts.vector_store import get_vector_store
from scripts.re_ranker import re_rank_results
from scripts.hybrid_retriever import create_hybrid_retriever
from scripts.llmops_monitor import get_monitor, estimate_tokens
from scripts.citation_manager import get_citation_manager, AnswerWithCitations
from scripts.logger import log_query, get_logs
from langchain_ollama import OllamaLLM

load_dotenv()

# --- CẤU HÌNH ---
DATA_PATH = os.getenv("DATA_PATH", "data/")
DB_FAISS_PATH = os.getenv("DB_FAISS_PATH", "vector_db/db_faiss")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2:1b")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")  # Upgraded to bge-large-en-v1.5
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-large")

st.set_page_config(page_title="AI Research Assistant Pro", layout="wide", page_icon="🚀")

# --- KHỞI TẠO HỆ THỐNG ---
@st.cache_resource
def init_system():
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
    # Load PDFs with hi_res strategy for better table parsing
    docs = load_pdfs(DATA_PATH, use_hi_res=True, convert_tables=True, track_metadata=True)
    if not docs:
        return None
    vector_db = get_vector_store(docs, EMBED_MODEL, DB_FAISS_PATH)
    # Initialize hybrid retriever
    hybrid_retriever = create_hybrid_retriever(vector_db, docs, bm25_weight=0.4, embedding_model=EMBED_MODEL)
    # Initialize LLMOps monitor
    monitor = get_monitor()
    # Initialize citation manager
    citation_manager = get_citation_manager()
    return vector_db, hybrid_retriever, monitor, citation_manager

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
    
    # New settings for hybrid retrieval
    use_hybrid = st.checkbox("Sử dụng Hybrid Search (Semantic + BM25)", value=True)
    bm25_weight = st.slider("Trọng số BM25", 0.0, 1.0, 0.4)
    
    # New settings for citations
    use_citations = st.checkbox("Bật Trích dẫn Nguồn (Verifiable Citations)", value=True)

    st.markdown("---")
    if st.button("📊 Nhật ký Đánh giá (Logs)"):
        st.session_state.view_logs = not st.session_state.get("view_logs", False)

    if st.button("🗑️ Xóa sạch dữ liệu"):
        if os.path.exists(DATA_PATH): shutil.rmtree(DATA_PATH)
        if os.path.exists("vector_db"): shutil.rmtree("vector_db")
        st.cache_resource.clear()
        st.rerun()

# --- KHỞI TẠO ---
system_components = init_system()
if system_components:
    vector_db, hybrid_retriever, monitor, citation_manager = system_components
else:
    vector_db, hybrid_retriever, monitor, citation_manager = None, None, None, None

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
            
            # Start LLMOps monitoring
            tracking = monitor.start_request(prompt) if monitor else None
            
            with st.status("🔍 Đang truy xuất và Re-rank...") as status:
                # Bước 1: Retrieval (Hybrid or Semantic only)
                if use_hybrid and hybrid_retriever:
                    retrieval_start = time.time()
                    initial_docs = hybrid_retriever.hybrid_search(prompt, k=top_k_initial)
                    retrieval_time = time.time() - retrieval_start
                    if tracking:
                        monitor.record_retrieval(tracking, retrieval_time, len(initial_docs))
                else:
                    retrieval_start = time.time()
                    initial_docs = vector_db.similarity_search(prompt, k=top_k_initial)
                    retrieval_time = time.time() - retrieval_start
                    if tracking:
                        monitor.record_retrieval(tracking, retrieval_time, len(initial_docs))
                
                # Bước 2: Re-rank
                rerank_start = time.time()
                refined_docs = re_rank_results(prompt, initial_docs, top_n=top_n_rerank)
                rerank_time = time.time() - rerank_start
                if tracking:
                    monitor.record_rerank(tracking, rerank_time, len(refined_docs))
                
                status.update(label="✅ Đã tối ưu xong ngữ cảnh!", state="complete")

            # Bước 3: LLM Generation with streaming
            context_text = "\n\n".join([f"[{d.metadata.get('source', 'Unknown')}]: {d.page_content}" for d in refined_docs])
            
            # Estimate input tokens
            input_tokens = estimate_tokens(context_text) if monitor else 0
            
            with st.spinner("🤖 AI đang suy luận..."):
                generation_start = time.time()
                
                # Use citation manager if enabled
                if use_citations and citation_manager:
                    answer_with_citations = citation_manager.generate_answer_with_citations(
                        llm=llm,
                        question=prompt,
                        documents=refined_docs,
                        force_json=True
                    )
                    response = answer_with_citations.answer
                    citations = answer_with_citations.citations
                else:
                    # Use standard prompt
                    full_prompt = SYSTEM_PROMPT.format(context=context_text, question=prompt)
                    response = llm.invoke(full_prompt)
                    citations = []
                
                generation_time = time.time() - generation_start
                
                # Record first token time (simulated for non-streaming)
                if tracking:
                    monitor.record_first_token(tracking)
                    output_tokens = estimate_tokens(response)
                    monitor.record_generation(tracking, generation_time, input_tokens, output_tokens)
                
                st.markdown(response)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            # --- LOGGING ---
            scores = [d.metadata.get('re_rank_score', 0) for d in refined_docs]
            log_query(prompt, refined_docs, response, scores, MODEL_NAME, processing_time)
            
            # --- MLFLOW MONITORING ---
            if tracking and monitor:
                metrics = monitor.end_request(tracking, MODEL_NAME, EMBED_MODEL)
                
                # Display performance metrics
                with st.expander("📊 Hiệu suất Hệ thống (LLMOps)"):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("TTFT", f"{metrics.ttft:.2f}s", delta=f"{'✅' if metrics.ttft < 1.5 else '⚠️'}")
                    col2.metric("Total Latency", f"{metrics.total_latency:.2f}s")
                    col3.metric("Cost", f"${metrics.cost_usd:.6f}")
                    
                    st.write(f"**Tokens:** Input: {metrics.input_tokens}, Output: {metrics.output_tokens}")
                    st.write(f"**Retrieval:** {metrics.retrieval_time:.3f}s | **Rerank:** {metrics.rerank_time:.3f}s")

            # Nguồn trích dẫn
            with st.expander("🎯 Chi tiết nguồn tham chiếu (Re-rank Score)"):
                for doc in refined_docs:
                    score = doc.metadata.get('re_rank_score', 0)
                    hybrid_score = doc.metadata.get('hybrid_score', 0)
                    st.write(f"📄 **{doc.metadata.get('source', 'N/A')}** | Re-rank: `{score:.4f}` | Hybrid: `{hybrid_score:.4f}`")
                    st.caption(doc.page_content[:300] + "...")
            
            # Verifiable Citations with clickable links
            if use_citations and citations:
                with st.expander("📚 Trích dẫn Nguồn (Verifiable Citations)"):
                    st.markdown("### Nguồn tham khảo với trích dẫn chính xác:")
                    
                    for i, citation in enumerate(citations, 1):
                        # Format citation for display
                        source = citation.source
                        page = citation.page_number
                        chunk_id = citation.chunk_id
                        
                        # Create clickable link (placeholder for PDF viewer)
                        citation_link = f"file://{DATA_PATH}{source}#page={page}"
                        
                        col1, col2 = st.columns([4, 1])
                        with col1:
                            st.markdown(f"**{i}. [{source}, Trang {page}]({citation_link})**")
                            st.caption(f"Chunk ID: {chunk_id}")
                            st.text(citation.text_snippet)
                        with col2:
                            st.metric("Confidence", f"{citation.confidence:.2f}")
                    
                    # Add JSON export option
                    if st.button("📥 Export Citations JSON"):
                        citation_data = {
                            "answer": response,
                            "citations": [
                                {
                                    "source": c.source,
                                    "page_number": c.page_number,
                                    "chunk_id": c.chunk_id,
                                    "text_snippet": c.text_snippet,
                                    "confidence": c.confidence
                                }
                                for c in citations
                            ]
                        }
                        st.download_button(
                            "Download JSON",
                            data=json.dumps(citation_data, ensure_ascii=False, indent=2),
                            file_name="citations.json",
                            mime="application/json"
                        )

        st.session_state.messages.append({"role": "assistant", "content": response})
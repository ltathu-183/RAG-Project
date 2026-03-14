import os
import pandas as pd
import ollama
from datetime import datetime
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from app import get_vector_store
import re

# --- CONFIGURATION ---
DB_PATH = "vector_db/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2"

def judge_score(question, ai_answer, ground_truth):
    prompt = f"""
    You are an objective evaluator for a Retrieval-Augmented Generation (RAG) system.

    Your task is to compare the AI Answer with the Ground Truth and assign a score.

    Scoring Criteria (0–5):

    5 = Fully correct and matches the ground truth.
    4 = Mostly correct but missing minor details.
    3 = Partially correct but incomplete or slightly inaccurate.
    2 = Mostly incorrect but contains some relevant information.
    1 = Incorrect with minimal relevance.
    0 = Completely incorrect or hallucinated.

    Rules:
    - Penalize hallucinated information.
    - Prefer factual accuracy over verbosity.
    - Only evaluate based on the Ground Truth.

    Output Format:
    Score | Reason

    Question:
    {question}

    Ground Truth:
    {ground_truth}

    AI Answer:
    {ai_answer}
    """
    try:
        res = ollama.chat(model=LLM_MODEL, messages=[{'role': 'user', 'content': prompt}], options={"temperature":0})
        content = res['message']['content'].strip()
        lines = [l for l in content.split('\n') if '|' in l]
        if lines:
            score, reason = lines[0].split('|', 1)
            # Chỉ lấy số để tính toán
            match = re.search(r"\d", score)
            score_val = int(match.group()) if match else 0
            return int(score_val) if score_val else 0, reason.strip()
        return 0, content
    except:
        return 0, "Connection failed"

def run_eval():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    if not os.path.exists(DB_PATH):
        print("❌ Lỗi: Không tìm thấy Vector DB!")
        return
    
    vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    input_file = "RAG_Evaluation.xlsx"
    if not os.path.exists(input_file):
        print(f"❌ Lỗi: Thiếu file {input_file}")
        return
        
    df = pd.read_excel(input_file)
    results = []

    print(f"🚀 Đang đánh giá {len(df)} câu hỏi...")

    for index, row in df.iterrows():
        question = row['question']
        truth = row['ground_truth']

        start_time = datetime.now()
        docs = vector_db.similarity_search(question, k=10)
        context = "\n".join([doc.page_content for doc in docs])
        
        response = ollama.chat(model=LLM_MODEL, messages=[
            {'role': 'system', 'content': f"Context: {context}"},
            {'role': 'user', 'content': question}
        ])
        ai_answer = response['message']['content']
        latency = (datetime.now() - start_time).total_seconds()

        score, reasoning = judge_score(question, ai_answer, truth)

        results.append({
            "Câu hỏi": question,
            "Đáp án chuẩn": truth,
            "AI trả lời": ai_answer,
            "Điểm số (1-5)": score,
            "Lý luận": reasoning,
            "Độ trễ (s)": latency
        })
        print(f"✅ Q{index+1}: Score {score}")

    # --- TÍNH ĐIỂM TRUNG BÌNH ---
    df_results = pd.DataFrame(results)
    avg_score = df_results["Điểm số (1-5)"].mean()
    avg_latency = df_results["Độ trễ (s)"].mean()

    # Thêm một dòng trống và dòng tổng kết vào cuối DataFrame
    summary_row = {
        "Câu hỏi": "TỔNG KẾT TRUNG BÌNH",
        "Điểm số (1-5)": f"{avg_score:.2f} / 5.0",
        "Độ trễ (s)": f"{avg_latency:.2f} s",
        "Lý luận": f"Đánh giá trên {len(df)} câu hỏi."
    }
    df_results = pd.concat([df_results, pd.DataFrame([summary_row])], ignore_index=True)

    # Xuất báo cáo
    output_file = "Quality_Report.xlsx"
    df_results.to_excel(output_file, index=False)
    
    print("-" * 30)
    print(f"📊 ĐIỂM TRUNG BÌNH: {avg_score:.2f} / 5.0")
    print(f"⏱️ THỜI GIAN TRUNG BÌNH: {avg_latency:.2f} s")
    print(f"📂 Báo cáo chi tiết: {output_file}")

if __name__ == "__main__":
    run_eval()
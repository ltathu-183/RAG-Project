import pandas as pd
import datetime
import os

LOG_FILE = "evaluation_logs.csv"

def log_query(query, context, response, re_rank_scores, model_name, processing_time):
    """Lưu lại mọi thông tin của một lượt truy vấn để đánh giá"""
    
    # Gom các nguồn và score thành chuỗi để lưu
    context_summary = "\n---\n".join([f"Source: {d.metadata.get('source')} | Content: {d.page_content[:200]}..." for d in context])
    scores_str = ", ".join([f"{s:.4f}" for s in re_rank_scores]) if re_rank_scores else "N/A"
    
    new_data = {
        "Timestamp": [datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        "Query": [query],
        "Response": [response],
        "Re-rank Scores": [scores_str],
        "Context Snippets": [context_summary],
        "Model": [model_name],
        "Latency (s)": [round(processing_time, 2)]
    }
    
    df = pd.DataFrame(new_data)
    
    # Nếu file chưa tồn tại thì tạo mới có header, nếu có rồi thì append không header
    if not os.path.isfile(LOG_FILE):
        df.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    else:
        df.to_csv(LOG_FILE, mode='a', index=False, header=False, encoding="utf-8-sig")

def get_logs():
    
    if os.path.isfile(LOG_FILE):
        return pd.read_csv(LOG_FILE)
    return None
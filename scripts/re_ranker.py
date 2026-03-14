from sentence_transformers import CrossEncoder

# Sử dụng model siêu nhẹ chuyên dụng cho việc xếp hạng
re_ranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def re_rank_results(query, documents, top_n=3):
    if not documents:
        return []
    
    # Tạo cặp [Câu hỏi, Đoạn văn]
    pairs = [[query, doc.page_content] for doc in documents]
    scores = re_ranker_model.predict(pairs)
    
    # Gán điểm và sắp xếp
    for i, doc in enumerate(documents):
        doc.metadata['re_rank_score'] = float(scores[i])
    
    sorted_docs = sorted(documents, key=lambda x: x.metadata['re_rank_score'], reverse=True)
    return sorted_docs[:top_n]
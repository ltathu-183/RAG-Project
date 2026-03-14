import os
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdfs(data_path):
    all_docs = []
    if not os.path.exists(data_path) or not os.listdir(data_path):
        return []

    for file in os.listdir(data_path):
        if file.endswith(".pdf"):
            full_path = os.path.join(data_path, file)
            # Dùng strategy="hi_res" để nhận diện bảng biểu và layout 2 cột
            loader = UnstructuredPDFLoader(
                full_path, 
                mode="elements", 
                strategy="fast" # Đổi thành "hi_res" nếu máy khỏe và cần độ chính xác bảng cao
            )
            all_docs.extend(loader.load())

    # Chunking có Overlap để không mất ngữ cảnh giữa các đoạn
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200, 
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    return text_splitter.split_documents(all_docs)
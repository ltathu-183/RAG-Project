FROM python:3.11-slim

WORKDIR /app

# Cài system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Copy & cài dependencies (tận dụng cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code
COPY . .

# Tạo thư mục runtime & phân quyền
RUN mkdir -p data vector_db metadata logs && \
    useradd -m appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Chạy uvicorn (KHÔNG dùng streamlit, KHÔNG dùng gunicorn --workers >1 vì FAISS không thread-safe)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/policies ./data/policies

# Download the embedding model and build the vector index at build time, so the container starts fast
RUN python -c "from app.knowledge import KnowledgeBase; print(KnowledgeBase().ingest(), 'chunks indexed')"

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT}"]

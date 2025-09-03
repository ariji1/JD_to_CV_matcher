FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app/Ollama-JD

# System dependencies (libgomp1 for BLAS/OpenMP used by faiss/torch) and curl
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama inside the container
RUN curl -fsSL https://ollama.com/install.sh | sh

# Install Python dependencies first (better layer caching)
COPY Ollama-JD/requirements.txt /app/Ollama-JD/requirements.txt
RUN pip install --no-cache-dir -U pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY Ollama-JD/ /app/Ollama-JD/

# Default to internal Ollama server in the same container
ENV OLLAMA_HOST=http://127.0.0.1:11434 \
    OLLAMA_MODELS=/models \
    API_BASE=http://localhost:7860
RUN mkdir -p /models

EXPOSE 7860 8501

# Entrypoint launches FastAPI backend then Streamlit UI
RUN chmod +x /app/Ollama-JD/entrypoint.sh
ENTRYPOINT ["bash", "/app/Ollama-JD/entrypoint.sh"]



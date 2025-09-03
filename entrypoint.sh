#!/usr/bin/env bash
set -euo pipefail

ollama serve &

if [[ -n "${CHAT_MODEL:-}" ]]; then
  ollama pull "$CHAT_MODEL" || true
fi
if [[ -n "${EMBED_MODEL:-}" ]]; then
  ollama pull "$EMBED_MODEL" || true
fi

uvicorn app:app --host 0.0.0.0 --port 7860 &

exec streamlit run /app/Ollama-JD/streamlit_app.py --server.port 8501 --server.address 0.0.0.0



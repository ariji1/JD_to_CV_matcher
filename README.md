## JD Matcher (Local Ollama)

This service uses a local Ollama LLM and a local embedding model to perform hybrid JD-to-resume matching with dense embeddings + BM25 + LLM re-ranking.

### 1) Install and prepare Ollama (Windows PowerShell)

```powershell
# 1. Choose where you want models stored
New-Item -ItemType Directory -Force -Path D:\ollama_models | Out-Null

# 2. Make it persistent for future shells
setx OLLAMA_MODELS "D:\ollama_models"

# 3. Also set for the current shell session
$env:OLLAMA_MODELS = "D:\ollama_models"

# 4. Start Ollama server (keep this running in a terminal)
ollama serve

# 5. In another PowerShell, pull a medium instruct model and an embedding model
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

Suggested chat model: `qwen2.5:7b-instruct` (balanced quality/speed). You can also try `mistral:7b-instruct` or `llama3.1:8b-instruct` if you have more RAM.

### 2) Create and activate Python env

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r Ollama-JD/requirements.txt
```

### 3) Run the API

```powershell
uvicorn Ollama-JD.app:app --host 0.0.0.0 --port 7860 --reload
```

### Docker (API + Streamlit UI)

Build and run (Windows PowerShell):

```powershell
# Ensure Ollama is running on host at 11434 and models are pulled
docker build -t jd-matcher-ollama -f Ollama-JD/Dockerfile .
docker run --rm -p 7860:7860 -p 8501:8501 --name jd-matcher `
  -e OLLAMA_HOST=http://host.docker.internal:11434 `
  jd-matcher-ollama

# FastAPI:  http://localhost:7860/docs
# Streamlit: http://localhost:8501
```

### 4) Ingest data

You can either:

- Provide a local CSV file path (e.g., exported from Kaggle). Or
- If you have Kaggle credentials configured (`~/.kaggle/kaggle.json`), pass `kaggle_dataset` like `"zhaoyu1995/job-recommendation-dataset"`.

Example requests (use Swagger at http://localhost:7860/docs):

1) Ingest CSV you already downloaded:
```
POST /ingest
{
  "csv_path": "C:\\path\\to\\resumes.csv",
  "text_column": "resume_text",
  "id_column": "id"
}
```

2) or Ingest via Kaggle (optional, requires Kaggle API configured):
```
POST /ingest
{
  "kaggle_dataset": "zhaoyu1995/job-recommendation-dataset",
  "csv_filename": "resumes.csv",
  "text_column": "resume_text",
  "id_column": "id"
}
```

### 5) Search and Match

```
POST /search
{
  "query": "Senior Data Scientist with NLP and MLOps",
  "top_k": 10
}

POST /match
{
  "job_description": "We need a Senior Data Scientist...",
  "top_k": 5
}
```

Artifacts (embeddings, indices, and metadata) are stored under `Ollama-JD/artifacts/`.




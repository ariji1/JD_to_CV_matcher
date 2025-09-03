from __future__ import annotations

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import joblib
import faiss
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from tenacity import retry, stop_after_attempt, wait_exponential

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer

import ollama

BASE_DIR: Path = Path(__file__).resolve().parent
ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_EMBED_MODEL: str = os.environ.get(
    "EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")

INDEX_FILE: Path = ARTIFACTS_DIR / "faiss.index"
IDS_FILE: Path = ARTIFACTS_DIR / "ids.pkl"
BM25_FILE: Path = ARTIFACTS_DIR / "bm25.pkl"
TOKENS_FILE: Path = ARTIFACTS_DIR / "tokens.pkl"
META_FILE: Path = ARTIFACTS_DIR / "meta.csv"
CONFIG_FILE: Path = ARTIFACTS_DIR / "config.json"
RUBRIC_FILE: Path = ARTIFACTS_DIR / "rubric.json"


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    return text


def tokenize(text: str) -> List[str]:
    text = text.lower()
    tokens = [t for t in text.split() if t not in ENGLISH_STOP_WORDS and t.isalpha()]
    return tokens


class HybridSearcher:
    def __init__(
        self,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self.embed_model_name: str = embed_model_name
        self.embedder: SentenceTransformer = SentenceTransformer(embed_model_name)
        self.index: Optional[faiss.Index] = None
        self.document_id_list: List[str] = []
        self.bm25: Optional[BM25Okapi] = None
        self.doc_tokens: List[List[str]] = []
        self.metadata: Optional[pd.DataFrame] = None

        self._maybe_load_artifacts()

    def _maybe_load_artifacts(self) -> None:
        try:
            if all(p.exists() for p in [INDEX_FILE, IDS_FILE, BM25_FILE, TOKENS_FILE, META_FILE, CONFIG_FILE]):
                self.index = faiss.read_index(str(INDEX_FILE))
                self.document_id_list = joblib.load(IDS_FILE)
                self.bm25 = joblib.load(BM25_FILE)
                self.doc_tokens = joblib.load(TOKENS_FILE)
                self.metadata = pd.read_csv(META_FILE)
                return
        except Exception:
            self.index = None
            self.document_id_list = []
            self.bm25 = None
            self.doc_tokens = []
            self.metadata = None

    def _save_artifacts(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(INDEX_FILE))
        joblib.dump(self.document_id_list, IDS_FILE)
        if self.bm25 is not None:
            joblib.dump(self.bm25, BM25_FILE)
        joblib.dump(self.doc_tokens, TOKENS_FILE)
        if self.metadata is not None:
            self.metadata.to_csv(META_FILE, index=False)
        with CONFIG_FILE.open("w", encoding="utf-8") as f:
            json.dump({"embed_model_name": self.embed_model_name}, f)

    def ingest_dataframe(self, df: pd.DataFrame, text_col: str, id_col: str) -> Dict[str, int]:
        if text_col not in df.columns or id_col not in df.columns:
            raise ValueError(f"Input must contain columns '{text_col}' and '{id_col}'")

        df = df[[id_col, text_col]].dropna().copy()
        df[id_col] = df[id_col].astype(str)
        df[text_col] = df[text_col].map(normalize_text)

        texts: List[str] = df[text_col].tolist()
        self.doc_tokens = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(self.doc_tokens)

        embeddings: np.ndarray = self.embedder.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype("float32"))

        self.document_id_list = df[id_col].tolist()
        self.metadata = df.rename(columns={id_col: "id", text_col: "text"})

        self._save_artifacts()
        return {"num_documents": len(self.document_id_list), "embedding_dim": dim}

    def dense_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        if self.index is None:
            return []
        q_emb = self.embedder.encode([normalize_text(query)], normalize_embeddings=True).astype("float32")
        scores, idxs = self.index.search(q_emb, top_k)
        return [(int(i), float(s)) for i, s in zip(idxs[0].tolist(), scores[0].tolist())]

    def lexical_search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        if self.bm25 is None:
            return []
        tokens = tokenize(normalize_text(query))
        scores = self.bm25.get_scores(tokens)
        top_idxs = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_idxs]

    def hybrid_search(self, query: str, top_k: int = 10, alpha: float = 0.5) -> List[Tuple[int, float]]:
        dense = self.dense_search(query, top_k=top_k)
        lex = self.lexical_search(query, top_k=top_k)

        score_map: Dict[int, float] = {}
        if dense:
            d_scores = np.array([s for _, s in dense])
            d_min, d_max = float(d_scores.min()), float(d_scores.max())
            for i, s in dense:
                s_norm = 0.0 if d_max == d_min else (s - d_min) / (d_max - d_min)
                score_map[i] = score_map.get(i, 0.0) + alpha * s_norm

        if lex:
            l_scores = np.array([s for _, s in lex])
            l_min, l_max = float(l_scores.min()), float(l_scores.max())
            for i, s in lex:
                s_norm = 0.0 if l_max == l_min else (s - l_min) / (l_max - l_min)
                score_map[i] = score_map.get(i, 0.0) + (1 - alpha) * s_norm

        ranked = sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return ranked


def _ollama_client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_HOST)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def llm_score_resume_for_jd(job_description: str, resume_text: str) -> Tuple[float, str]:
    client = _ollama_client()
    system_prompt = (
        "You are an expert technical recruiter. Score how well the resume matches the job description "
        "on a 0-100 scale. Return a JSON with keys: score (number), rationale (short string)."
    )
    user_prompt = (
        f"Job Description:\n{job_description}\n\nResume:\n{resume_text}\n\n"
        "Respond with JSON only."
    )
    response = client.chat(model=OLLAMA_MODEL, messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    content = response.get("message", {}).get("content", "{}")
    try:
        data = json.loads(content)
        score = float(data.get("score", 0.0))
        rationale = str(data.get("rationale", ""))
    except Exception:
        score = 0.0
        rationale = content[:500]
    score = max(0.0, min(100.0, score))
    return score, rationale

class Criterion(BaseModel):
    name: str
    description: str
    weight: float


class Rubric(BaseModel):
    criteria: List[Criterion]

    def normalize(self) -> None:
        total = sum(c.weight for c in self.criteria) or 1.0
        for c in self.criteria:
            c.weight = max(0.0, c.weight) / total


def _default_rubric_from_dataset_vocab() -> Rubric:
    crits = [
        Criterion(name="Python", description="Proficiency in Python", weight=0.25),
        Criterion(name="SQL", description="Ability to write and optimize SQL", weight=0.2),
        Criterion(name="Machine Learning", description="ML algorithms and practical application", weight=0.25),
        Criterion(name="Data Science", description="End-to-end data science workflow", weight=0.2),
        Criterion(name="AI", description="General AI concepts and tools", weight=0.1),
    ]
    rub = Rubric(criteria=crits)
    rub.normalize()
    return rub


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _llm_extract_rubric(job_description: str) -> Rubric:
    client = _ollama_client()
    system_prompt = (
        "You extract evaluation criteria from a job description for a Senior Data Scientist role. "
        "Return strictly JSON with key 'criteria' as a list of objects with fields: name, description, weight (0-1). "
        "Weights must be positive and sum to 1."
    )
    user_prompt = (
        f"Job Description:\n{job_description}\n\n"
        "Return JSON only."
    )
    resp = client.chat(model=OLLAMA_MODEL, messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    content = resp.get("message", {}).get("content", "{}")
    try:
        data = json.loads(content)
        criteria = [Criterion(**c) for c in data.get("criteria", [])]
        rub = Rubric(criteria=criteria)
        if not rub.criteria:
            raise ValueError("empty criteria")
        rub.normalize()
        return rub
    except Exception:
        return _default_rubric_from_dataset_vocab()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _llm_score_criteria(job_description: str, resume_text: str, rubric: Rubric) -> Dict[str, Tuple[float, str]]:
    client = _ollama_client()
    system_prompt = (
        "Score each criterion on a 0-1 scale based on the resume. "
        "Return strictly JSON mapping criterion name to an object with fields: score (0-1), rationale (string)."
    )
    user_prompt = (
        "Job Description (context):\n" + job_description + "\n\n" +
        "Rubric criteria (JSON):\n" + json.dumps({"criteria": [c.dict() for c in rubric.criteria]}, ensure_ascii=False) + "\n\n" +
        "Resume:\n" + resume_text + "\n\nReturn JSON only."
    )
    resp = client.chat(model=OLLAMA_MODEL, messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    content = resp.get("message", {}).get("content", "{}")
    out: Dict[str, Tuple[float, str]] = {}
    try:
        data = json.loads(content)
        for c in rubric.criteria:
            obj = data.get(c.name) or data.get(c.name.lower())
            if isinstance(obj, dict):
                score = float(obj.get("score", 0.0))
                rationale = str(obj.get("rationale", ""))
            else:
                score = 0.0
                rationale = ""
            score = max(0.0, min(1.0, score))
            out[c.name] = (score, rationale)
    except Exception:
        for c in rubric.criteria:
            out[c.name] = (0.0, "")
    return out


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _llm_email(candidate_id: str, resume_text: str, job_description: str) -> str:
    client = _ollama_client()
    system_prompt = (
        "Draft a concise, friendly outreach email inviting the candidate to interview. "
        "Keep it 120-180 words, highlight 2-3 matching strengths from the resume, and include a scheduling call-to-action."
    )
    user_prompt = f"Candidate ID: {candidate_id}\nJob Description:\n{job_description}\n\nResume:\n{resume_text}\n\nEmail:"
    resp = client.chat(model=OLLAMA_MODEL, messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    return resp.get("message", {}).get("content", "")

class IngestRequest(BaseModel):
    csv_path: Optional[str] = Field(None, description="Path to a local CSV file")
    kaggle_dataset: Optional[str] = Field(None, description="e.g., 'zhaoyu1995/job-recommendation-dataset'")
    csv_filename: Optional[str] = Field(None, description="CSV name inside Kaggle dataset zip")
    text_column: str = Field(..., description="Column containing resume/profile text")
    id_column: str = Field(..., description="Unique id column")


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


class MatchRequest(BaseModel):
    job_description: str
    top_k: int = 5


class MatchResult(BaseModel):
    id: str
    score: float
    hybrid_score: float
    rationale: str
    text: str


app = FastAPI(title="Ollama JD Matcher", version="1.0.0")
searcher = HybridSearcher()

@app.post("/ingest")
def ingest(req: IngestRequest) -> Dict[str, int]:
    if not req.csv_path and not req.kaggle_dataset:
        raise HTTPException(status_code=400, detail="Provide either csv_path or kaggle_dataset")

    if req.csv_path:
        csv_path = Path(req.csv_path)
        if not csv_path.exists():
            raise HTTPException(status_code=400, detail=f"CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        try:
            from kaggle import api  # type: ignore
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Kaggle API not available: {e}")
        tmp_dir = ARTIFACTS_DIR / "kaggle_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        api.dataset_download_files(req.kaggle_dataset, path=str(tmp_dir), unzip=True)
        target_csv: Optional[Path] = None
        if req.csv_filename:
            candidate = tmp_dir / req.csv_filename
            if candidate.exists():
                target_csv = candidate
        if target_csv is None:
            candidates = list(tmp_dir.glob("*.csv"))
            if not candidates:
                raise HTTPException(status_code=400, detail="No CSV found in Kaggle dataset contents")
            target_csv = candidates[0]
        df = pd.read_csv(target_csv)

    try:
        stats = searcher.ingest_dataframe(df, text_col=req.text_column, id_col=req.id_column)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ingestion failed: {e}")
    return stats

@app.post("/search")
def search(req: SearchRequest) -> List[Dict[str, object]]:
    results = searcher.hybrid_search(req.query, top_k=req.top_k)
    output: List[Dict[str, object]] = []
    for idx, hybrid_score in results:
        row = searcher.metadata.iloc[idx]
        output.append({
            "id": row["id"],
            "hybrid_score": float(hybrid_score),
            "text": row["text"],
        })
    return output

@app.post("/match")
def match(req: MatchRequest) -> List[MatchResult]:
    prelim = searcher.hybrid_search(req.job_description, top_k=req.top_k * 3)
    candidates: List[Tuple[int, float]] = prelim[: req.top_k]

    ranked: List[Tuple[int, float, float, str]] = []
    for idx, hybrid_score in candidates:
        row = searcher.metadata.iloc[idx]
        llm_score, rationale = llm_score_resume_for_jd(req.job_description, row["text"])
        ranked.append((idx, float(hybrid_score), float(llm_score), rationale))

    final: List[Tuple[int, float, float, float, str]] = []
    for idx, h_score, l_score, rationale in ranked:
        final_score = 0.7 * l_score + 0.3 * (h_score * 100.0)
        final.append((idx, final_score, h_score, l_score, rationale))

    final_sorted = sorted(final, key=lambda x: x[1], reverse=True)[: req.top_k]
    results: List[MatchResult] = []
    for idx, final_score, h_score, l_score, rationale in final_sorted:
        row = searcher.metadata.iloc[idx]
        results.append(MatchResult(
            id=str(row["id"]),
            score=float(final_score),
            hybrid_score=float(h_score),
            rationale=rationale,
            text=row["text"],
        ))
    return results

class RubricRequest(BaseModel):
    job_description: str


class RubricResponse(BaseModel):
    criteria: List[Criterion]


@app.post("/rubric", response_model=RubricResponse)
def build_rubric(req: RubricRequest) -> RubricResponse:
    rub = _llm_extract_rubric(req.job_description)
    with RUBRIC_FILE.open("w", encoding="utf-8") as f:
        json.dump(rub.dict(), f, ensure_ascii=False, indent=2)
    return RubricResponse(criteria=rub.criteria)


class EvaluateRequest(BaseModel):
    job_description: Optional[str] = None
    top_k: int = 20
    rubric: Optional[Rubric] = None


class CandidateEvaluation(BaseModel):
    id: str
    weighted_score: float
    per_criterion: Dict[str, float]
    rationales: Dict[str, str]
    text: str


@app.post("/evaluate")
def evaluate(req: EvaluateRequest) -> List[CandidateEvaluation]:
    if searcher.metadata is None or searcher.index is None or searcher.bm25 is None:
        raise HTTPException(status_code=400, detail="No data ingested yet")

    job_description = req.job_description or ""
    rub: Rubric
    if req.rubric is not None:
        rub = req.rubric
        rub.normalize()
    elif RUBRIC_FILE.exists():
        with RUBRIC_FILE.open("r", encoding="utf-8") as f:
            rub = Rubric(**json.load(f))
            rub.normalize()
    else:
        if not job_description:
            raise HTTPException(status_code=400, detail="Provide job_description or prebuilt rubric")
        rub = _llm_extract_rubric(job_description)

    prelim = searcher.hybrid_search(job_description or "data scientist", top_k=req.top_k)
    out: List[CandidateEvaluation] = []
    for idx, _score in prelim:
        row = searcher.metadata.iloc[idx]
        per = _llm_score_criteria(job_description, row["text"], rub)
        per_scores = {k: v[0] for k, v in per.items()}
        per_rats = {k: v[1] for k, v in per.items()}
        weighted = 0.0
        for c in rub.criteria:
            weighted += per_scores.get(c.name, 0.0) * c.weight
        out.append(CandidateEvaluation(
            id=str(row["id"]),
            weighted_score=float(weighted),
            per_criterion={k: float(v) for k, v in per_scores.items()},
            rationales=per_rats,
            text=row["text"],
        ))
    out.sort(key=lambda x: x.weighted_score, reverse=True)
    return out


class SelectTopRequest(BaseModel):
    job_description: str
    shortlist_k: int = 30
    top_k: int = 3


class SelectedCandidate(BaseModel):
    id: str
    score: float
    explanation: str
    email: str
    text: str


@app.post("/select_top")
def select_top(req: SelectTopRequest) -> List[SelectedCandidate]:
    evaluations = evaluate(EvaluateRequest(job_description=req.job_description, top_k=req.shortlist_k))
    top = evaluations[: req.top_k]
    results: List[SelectedCandidate] = []
    for ev in top:
        expl = "; ".join([f"{k}: {v:.2f}" for k, v in ev.per_criterion.items()])
        email = _llm_email(ev.id, ev.text, req.job_description)
        results.append(SelectedCandidate(
            id=ev.id,
            score=ev.weighted_score,
            explanation=expl,
            email=email,
            text=ev.text,
        ))
    return results


@app.get("/")
def health() -> Dict[str, str]:
    return {"status": "ok", "embed_model": searcher.embed_model_name, "ollama_model": OLLAMA_MODEL}




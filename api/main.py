"""
ContextGuard API Server
Run: uvicorn main:app --reload --port 8001
"""
import sys
import sqlite3
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))
from pipeline import ContextGuardPipeline, GuardedResponse
from dataclasses import asdict

app = FastAPI(title="ContextGuard API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3001", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = ContextGuardPipeline(domain="healthcare")


class IngestRequest(BaseModel):
    text: str
    doc_id: str
    doc_title: str = ""


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/health")
def health():
    return {"status": "ok", "service": "ContextGuard"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    """Ingest a document into the vector store."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Document text cannot be empty")
    if len(req.text) > 500_000:
        raise HTTPException(status_code=400, detail="Document too large (max 500k chars)")

    chunk_count = pipeline.ingest(req.text, req.doc_id)
    return {
        "status": "ingested",
        "doc_id": req.doc_id,
        "chunks": chunk_count,
    }


@app.post("/query")
def query(req: QueryRequest):
    """Query the RAG pipeline. Returns answer + citations + safety status."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result: GuardedResponse = pipeline.query(req.question, top_k=req.top_k)
    return asdict(result)


@app.get("/audit")
def get_audit_log(limit: int = 50):
    """Return recent audit log entries."""
    try:
        conn = sqlite3.connect(pipeline.audit.conn.database if hasattr(pipeline.audit.conn, 'database') else "audit.db")
        rows = conn.execute(
            "SELECT id, timestamp, query_hash, hallu_risk, safety_pass, latency_ms FROM audit_log ORDER BY timestamp DESC LIMIT ?",
            (min(limit, 200),)
        ).fetchall()
        return {
            "entries": [
                {
                    "id": r[0], "timestamp": r[1], "query_hash": r[2],
                    "hallucination_risk": r[3], "safety_passed": bool(r[4]), "latency_ms": r[5]
                }
                for r in rows
            ]
        }
    except Exception as e:
        return {"entries": [], "error": str(e)}

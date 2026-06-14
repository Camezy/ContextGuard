# ContextGuard — Enterprise RAG with Compliance Layer

> A RAG system built for regulated industries. Not "chat with your PDF" —
> a production-grade architecture with source traceability, hallucination
> detection, and a Constitutional AI output filter.

## What makes this different from every other RAG demo

| Generic RAG demo | ContextGuard |
|---|---|
| Fixed-size chunking | Semantic chunking (sentence-boundary aware) |
| Returns answers | Returns answers + source citations + similarity scores |
| No safety layer | Constitutional AI filter (second Claude call) |
| No audit trail | SQLite audit log of every query/response |
| "It works" | Hallucination risk scoring per response |

---

## Architecture

```
Document
  ↓
SemanticChunker         Split on sentence boundaries, 20% overlap
  ↓
VoyageEmbedder          voyage-large-2 (Anthropic recommended)
  ↓
ChromaVectorStore       Cosine similarity retrieval
  ↓
Claude (generation)     Answer grounded in retrieved chunks
  ↓
HallucinationCheck      Cosine sim: response vs. source chunks
  ↓
ConstitutionalFilter    Second Claude call against domain ruleset
  ↓
AuditLogger             Hash-based audit trail (no raw PII stored)
  ↓
Response + Citations
```

---

## Setup (new machine)

### Prerequisites
- Python 3.11+
- Node.js 20+
- Anthropic API key → https://console.anthropic.com
- (Optional) Voyage AI key → https://dash.voyageai.com

### 1. Clone and configure
```bash
git clone https://github.com/Camezy/ContextGuard
cd ContextGuard
cp .env.example .env
# Fill in your keys in .env
```

### 2. Python backend
```bash
pip install -r requirements.txt
```

### 3. Test the pipeline directly (no frontend needed)
```bash
python pipeline.py
# Should ingest a sample doc and run a test query
```

### 4. Start the API server
```bash
cd api
uvicorn main:app --reload --port 8001
```

### 5. Start the frontend
```bash
cd frontend
npm install
npm run dev
# UI at http://localhost:3001
```

---

## Key design decisions (interview talking points)

**Why semantic chunking?**
Fixed-size chunking breaks semantic units mid-sentence. A chunk describing a drug
interaction split across two chunks becomes meaningless without its context. Semantic
chunking respects sentence boundaries. Tradeoff: 1.2x storage cost. For regulated
industries, source-traceability is non-negotiable.

**Why Voyage AI over OpenAI ada-002?**
Anthropic recommends Voyage AI as their preferred embedding provider. voyage-large-2
outperforms on long-form document retrieval benchmarks, especially in domain-specific
content. This signals you understand Anthropic's recommended stack.

**Why hash queries in the audit log?**
Storing raw queries risks capturing PHI (patient names, diagnoses). Hashing allows
deduplication, pattern analysis, and compliance audit trails without PII exposure.
HIPAA §164.312(b) requires audit controls — this is how you satisfy them.

**Why does the Constitutional AI filter add latency?**
~400-600ms. The tradeoff is explicit: a liability event in healthcare costs orders
of magnitude more than half a second. Enterprise compliance requirements often make
that latency acceptable. Document this tradeoff — it shows you think like an architect.

**Production path:**
- ChromaDB → pgvector (stays within existing Postgres security boundary)
- SQLite audit log → Postgres + row-level security + HIPAA export endpoint
- Healthcare domain ruleset → Financial/Legal/Government variants available

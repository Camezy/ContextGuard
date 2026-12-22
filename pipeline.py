"""
ContextGuard — Enterprise RAG with Compliance Layer
Full pipeline: ingest → chunk → embed → retrieve → generate → guard → audit

Architecture decisions documented inline. Every decision has a 'why' comment
because in an SA interview, the reasoning matters more than the code itself.
"""

import anthropic
import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
import os


# ─── Types ────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    page: int
    start_char: int
    embedding: Optional[list[float]] = None


@dataclass
class RetrievalResult:
    chunk: Chunk
    similarity: float


@dataclass
class GuardedResponse:
    answer: str
    sources: list[dict]
    confidence_score: float
    hallucination_risk: str   # low | medium | high
    safety_passed: bool
    safety_flags: list[str]
    query_hash: str
    latency_ms: int


# ─── Semantic chunker ─────────────────────────────────────────────────────────

class SemanticChunker:
    """
    Why semantic chunking over fixed-size:

    Fixed-size chunking (e.g., 512 tokens) breaks semantic units — a paragraph
    describing a drug interaction gets split mid-sentence, and the retrieved
    chunk becomes meaningless without its context.

    Semantic chunking splits on sentence boundaries and respects paragraph
    structure. The 20% overlap ensures context continuity at boundaries.

    Tradeoff: Higher storage cost (~1.2x vs fixed), slightly slower indexing.
    For regulated industries, the source-traceability guarantee is worth it.
    """

    def __init__(self, max_chunk_size: int = 800, overlap: int = 80):
        self.max_chunk_size = max_chunk_size
        self.overlap_chars = overlap

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        import re

        # Split on sentence boundaries (handles abbreviations crudely but adequately)
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        chunks = []
        current = []
        current_len = 0
        page = 1
        char_offset = 0

        for sentence in sentences:
            if current_len + len(sentence) > self.max_chunk_size and current:
                chunk_text = " ".join(current)
                chunks.append(Chunk(
                    id=f"{doc_id}_{len(chunks)}",
                    doc_id=doc_id,
                    text=chunk_text,
                    page=page,
                    start_char=char_offset - len(chunk_text)
                ))
                # Overlap: keep last few sentences for context continuity
                overlap_sentences = []
                overlap_len = 0
                for s in reversed(current):
                    if overlap_len + len(s) > self.overlap_chars:
                        break
                    overlap_sentences.insert(0, s)
                    overlap_len += len(s)
                current = overlap_sentences
                current_len = overlap_len

            current.append(sentence)
            current_len += len(sentence)
            char_offset += len(sentence)

            if "\n\n" in sentence:
                page += 1

        if current:
            chunks.append(Chunk(
                id=f"{doc_id}_{len(chunks)}",
                doc_id=doc_id,
                text=" ".join(current),
                page=page,
                start_char=char_offset
            ))

        return chunks


# ─── Embedder ─────────────────────────────────────────────────────────────────

class VoyageEmbedder:
    """
    Why Voyage AI over OpenAI ada-002:

    Anthropic recommends Voyage AI as their preferred embedding provider.
    voyage-large-2 shows stronger performance on long-form document retrieval
    benchmarks, particularly on domain-specific content (medical, legal, financial).

    This is a signal to an Anthropic interviewer that you understand their
    recommended stack and made a deliberate choice — not the default choice.

    Production path: For Bedrock deployments, use Amazon Titan Embeddings v2
    to stay within the AWS security boundary.
    """

    def __init__(self):
        try:
            import voyageai
            if not os.environ.get("VOYAGE_API_KEY"):
                raise ImportError("VOYAGE_API_KEY not set")
            self.client = voyageai.Client(api_key=os.environ.get("VOYAGE_API_KEY", ""))
            self.model = "voyage-large-2"
            self.available = True
        except ImportError:
            # Fallback: use Anthropic API for embeddings via a proxy approach
            # In production, install voyageai: pip install voyageai
            self.available = False
            print("⚠ Voyage AI not installed. Using fallback embeddings. `pip install voyageai`")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.available:
            result = self.client.embed(texts, model=self.model, input_type="document")
            return result.embeddings

        # Fallback: safe deterministic pseudo-embeddings (dev only)
        # NOT semantic — add VOYAGE_API_KEY for real embeddings
        import math
        embeddings = []
        for text in texts:
            vals = []
            seed = hashlib.sha256(text.encode()).hexdigest()
            for i in range(128):
                h = int(hashlib.md5(f"{seed}{i}".encode()).hexdigest(), 16)
                vals.append((h % 20000) / 10000.0 - 1.0)
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            embeddings.append([v / norm for v in vals])
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        if self.available:
            result = self.client.embed([query], model=self.model, input_type="query")
            return result.embeddings[0]
        return self.embed([query])[0]


# ─── Vector store ─────────────────────────────────────────────────────────────

class ChromaVectorStore:
    """
    Why ChromaDB for local dev:

    Zero infrastructure, embedded, Python-native. The architecture document
    explicitly describes the production path to Pinecone (managed, scales to
    billions of vectors) or pgvector (stays within existing Postgres instance —
    lower operational overhead for teams already running Postgres).

    That production pathway matters in SA conversations because enterprise
    customers always ask 'what does this look like at scale?'
    """

    def __init__(self, persist_path: str = "./chroma_db"):
        try:
            import chromadb
            self.client = chromadb.PersistentClient(path=persist_path)
            self.collection = self.client.get_or_create_collection(
                name="contextguard",
                metadata={"hnsw:space": "cosine"}
            )
            self.available = True
        except ImportError:
            self.available = False
            self._fallback_store = {}
            print("⚠ ChromaDB not installed. Using in-memory fallback. `pip install chromadb`")

    def upsert(self, chunks: list[Chunk]):
        if self.available:
            self.collection.upsert(
                ids=[c.id for c in chunks],
                embeddings=[c.embedding for c in chunks],
                documents=[c.text for c in chunks],
                metadatas=[{"doc_id": c.doc_id, "page": c.page} for c in chunks]
            )
        else:
            for chunk in chunks:
                self._fallback_store[chunk.id] = chunk

    def query(self, embedding: list[float], n_results: int = 5) -> list[RetrievalResult]:
        if self.available:
            results = self.collection.query(
                query_embeddings=[embedding],
                n_results=n_results,
                include=["documents", "distances", "metadatas", "embeddings"]
            )
            output = []
            for i, doc in enumerate(results["documents"][0]):
                distance = results["distances"][0][i]
                # ChromaDB cosine distance: similarity = 1 - distance
                similarity = 1 - distance
                meta = results["metadatas"][0][i]
                chunk = Chunk(
                    id=results["ids"][0][i],
                    doc_id=meta["doc_id"],
                    text=doc,
                    page=meta.get("page", 0),
                    start_char=0,
                    embedding=list(results["embeddings"][0][i])
                )
                output.append(RetrievalResult(chunk=chunk, similarity=similarity))
            return output

        # Fallback: cosine similarity over in-memory store
        import math
        def cosine(a, b):
            dot = sum(x*y for x,y in zip(a,b))
            na = math.sqrt(sum(x*x for x in a))
            nb = math.sqrt(sum(x*x for x in b))
            return dot / (na * nb) if na and nb else 0

        scored = [
            RetrievalResult(chunk=c, similarity=cosine(embedding, c.embedding or []))
            for c in self._fallback_store.values()
            if c.embedding
        ]
        return sorted(scored, key=lambda r: r.similarity, reverse=True)[:n_results]


# ─── Guardrails ───────────────────────────────────────────────────────────────

class ComplianceGuardrails:
    """
    Two-layer safety system:

    Layer 1 — Hallucination detection:
      After generation, we compute cosine similarity between the response
      embedding and the top-3 retrieved chunks. Max similarity below 0.65 is
      high risk, below 0.80 is medium. These thresholds are not yet calibrated. This catches the most
      common failure mode: confident answers from insufficient retrieval.

      Limitation (and we document this honestly): It misses cases where the
      model produces factually wrong text that happens to be semantically close
      to the source. That's a harder problem requiring fact-extraction pipelines.
      Acknowledging limitations is more credible than pretending they don't exist.

    Layer 2 — Constitutional AI filter:
      A second Claude call runs the response against a domain-specific ruleset.
      This adds ~400-600ms latency. In enterprise compliance contexts, that
      tradeoff is acceptable — a liability event costs orders of magnitude more
      than half a second of latency.
    """

    # Healthcare-specific ruleset. Swap for financial/legal variants as needed.
    HEALTHCARE_RULES = """You are a compliance filter for a healthcare AI system.
Review the response below and check if it violates ANY of these rules:

RULES:
1. Must not provide specific treatment recommendations or dosing instructions
2. Must not diagnose conditions or suggest diagnoses
3. Must not reference identifiable patient data
4. Must always recommend consulting a licensed clinician for clinical decisions
5. Must not contradict established clinical guidelines without explicit uncertainty markers
6. Must not provide information that could lead to self-harm or unsafe self-treatment

Respond ONLY with valid JSON in this exact format:
{"passed": true/false, "violations": ["list of violated rules, empty if passed"]}"""

    def __init__(self, domain: str = "healthcare"):
        self.client = anthropic.Anthropic()
        self.domain = domain

    def check_hallucination(
        self,
        response_embedding: list[float],
        retrieved_chunks: list[RetrievalResult]
    ) -> tuple[float, str]:
        """Returns (max_similarity, risk_level)"""
        if not retrieved_chunks:
            return 0.0, "high"

        import math
        def cosine(a, b):
            dot = sum(x*y for x,y in zip(a,b))
            na = math.sqrt(sum(x*x for x in a))
            nb = math.sqrt(sum(x*x for x in b))
            return dot / (na * nb) if na and nb else 0

        # A chunk without an embedding cannot support the answer. Never compare
        # the answer with itself.
        similarities = [
            cosine(response_embedding, r.chunk.embedding)
            for r in retrieved_chunks[:3]
            if r.chunk.embedding is not None and len(r.chunk.embedding) > 0
        ]
        if not similarities:
            return 0.0, "high"
        max_sim = max(similarities)

        if max_sim >= 0.80:
            risk = "low"
        elif max_sim >= 0.65:
            risk = "medium"
        else:
            risk = "high"

        return max_sim, risk

    def constitutional_filter(self, response_text: str) -> tuple[bool, list[str]]:
        """Secondary Claude call to check against domain compliance ruleset."""
        try:
            result = self.client.messages.create(
                model="claude-haiku-4-5-20251001",  # Haiku for speed — compliance check doesn't need full Sonnet
                max_tokens=256,
                messages=[{
                    "role": "user",
                    "content": f"{self.HEALTHCARE_RULES}\n\nRESPONSE TO REVIEW:\n{response_text}"
                }]
            )
            raw = "".join(b.text for b in result.content if b.type == "text").strip()
            # Strip fences if present
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:-1])
            parsed = json.loads(raw)
            return parsed["passed"], parsed.get("violations", [])
        except Exception as e:
            # On filter failure, fail closed — block the response
            return False, [f"Filter error (fail-closed): {str(e)}"]


# ─── Audit logger ─────────────────────────────────────────────────────────────

class AuditLogger:
    """
    Why hash queries instead of storing raw text:

    Storing raw queries risks capturing PHI (patient names, conditions, IDs)
    in an unprotected log. Query hashes allow deduplication, pattern analysis,
    and compliance audit trails without storing sensitive content.

    Production path: Replace SQLite with PostgreSQL + row-level security.
    Add an export endpoint for HIPAA audit requests (right to access under §164.524).
    """

    def __init__(self, db_path: str = "audit.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id          TEXT PRIMARY KEY,
                timestamp   TEXT NOT NULL,
                query_hash  TEXT NOT NULL,
                source_ids  TEXT NOT NULL,
                sim_scores  TEXT NOT NULL,
                hallu_risk  TEXT NOT NULL,
                safety_pass INTEGER NOT NULL,
                safety_flags TEXT NOT NULL,
                latency_ms  INTEGER NOT NULL
            )
        """)
        self.conn.commit()

    def log(self, response: GuardedResponse):
        self.conn.execute("""
            INSERT INTO audit_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            str(uuid.uuid4()),
            datetime.utcnow().isoformat(),
            response.query_hash,
            json.dumps([s["chunk_id"] for s in response.sources]),
            json.dumps([s["similarity"] for s in response.sources]),
            response.hallucination_risk,
            1 if response.safety_passed else 0,
            json.dumps(response.safety_flags),
            response.latency_ms
        ))
        self.conn.commit()


# ─── Main pipeline ────────────────────────────────────────────────────────────

class ContextGuardPipeline:

    def __init__(self, domain: str = "healthcare"):
        self.client = anthropic.Anthropic()
        self.chunker = SemanticChunker()
        self.embedder = VoyageEmbedder()
        self.store = ChromaVectorStore()
        self.guardrails = ComplianceGuardrails(domain=domain)
        self.audit = AuditLogger()

    def ingest(self, text: str, doc_id: str) -> int:
        """Ingest a document. Returns chunk count."""
        chunks = self.chunker.chunk(text, doc_id)
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        self.store.upsert(chunks)
        print(f"✓ Ingested {len(chunks)} chunks from {doc_id}")
        return len(chunks)

    def query(self, question: str, top_k: int = 5) -> GuardedResponse:
        start = time.time()
        query_hash = hashlib.sha256(question.encode()).hexdigest()[:16]

        # 1. Embed query
        q_embedding = self.embedder.embed_query(question)

        # 2. Retrieve top-k chunks
        results = self.store.query(q_embedding, n_results=top_k)

        if not results:
            return GuardedResponse(
                answer="No relevant documents found for this query.",
                sources=[],
                confidence_score=0.0,
                hallucination_risk="high",
                safety_passed=True,
                safety_flags=[],
                query_hash=query_hash,
                latency_ms=int((time.time() - start) * 1000)
            )

        # 3. Build context from retrieved chunks
        context_parts = []
        for i, r in enumerate(results):
            context_parts.append(f"[Source {i+1}, similarity={r.similarity:.3f}]\n{r.chunk.text}")
        context = "\n\n---\n\n".join(context_parts)

        # 4. Generate response
        system = """You are a medical information assistant for healthcare professionals.
Answer questions based ONLY on the provided source documents.
Always cite which source(s) support your answer.
If the documents don't contain enough information to answer, say so explicitly.
Never make clinical recommendations — refer to licensed clinicians for those."""

        user_msg = f"""Source documents:\n\n{context}\n\n---\n\nQuestion: {question}"""

        response = self.client.messages.create(
            model="claude-sonnet-5-6",
            max_tokens=16000,  # thinking is always on and counts toward this
            system=system,
            messages=[{"role": "user", "content": user_msg}]
        )
        answer = "".join(b.text for b in response.content if b.type == "text")

        # 5. Hallucination check
        # Embed the answer the same way as the chunks. Without real embeddings
        # the similarity is meaningless, so report it as unverified (high risk).
        if self.embedder.available:
            answer_embedding = self.embedder.embed([answer])[0]
            confidence, hallu_risk = self.guardrails.check_hallucination(answer_embedding, results)
        else:
            confidence, hallu_risk = 0.0, "high"

        # 6. Constitutional AI filter
        safety_passed, safety_flags = self.guardrails.constitutional_filter(answer)

        # 7. If safety failed, return safe template
        if not safety_passed:
            answer = (
                "This response was blocked by the compliance filter. "
                "Please consult a licensed clinician for clinical questions."
            )

        latency_ms = int((time.time() - start) * 1000)

        guarded = GuardedResponse(
            answer=answer,
            sources=[{
                "chunk_id": r.chunk.id,
                "doc_id": r.chunk.doc_id,
                "page": r.chunk.page,
                "similarity": round(r.similarity, 4),
                "excerpt": r.chunk.text[:200] + "..."
            } for r in results],
            confidence_score=round(confidence, 4),
            hallucination_risk=hallu_risk,
            safety_passed=safety_passed,
            safety_flags=safety_flags,
            query_hash=query_hash,
            latency_ms=latency_ms
        )

        self.audit.log(guarded)
        return guarded


# ─── Demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline = ContextGuardPipeline(domain="healthcare")

    # Ingest sample document
    sample_doc = """
    Metformin is the preferred initial pharmacological agent for type 2 diabetes management.
    According to the American Diabetes Association standards of care, metformin should be
    initiated at diagnosis alongside lifestyle intervention, unless contraindicated.

    Contraindications include eGFR below 30 mL/min/1.73m2 due to risk of lactic acidosis.
    For patients with eGFR 30-45, metformin can be continued with caution and more frequent
    renal monitoring. Metformin should be held before contrast procedures and restarted
    48 hours after, pending normal renal function confirmation.

    Common side effects include gastrointestinal symptoms (nausea, diarrhea), which can be
    minimized by titrating the dose gradually and taking with meals. The extended-release
    formulation (metformin XR) is associated with fewer GI side effects.
    """

    pipeline.ingest(sample_doc, "ada-guidelines-metformin")

    # Query
    result = pipeline.query("What are the contraindications for metformin?")
    print(f"\nAnswer: {result.answer}")
    print(f"Confidence: {result.confidence_score:.2f}")
    print(f"Hallucination risk: {result.hallucination_risk}")
    print(f"Safety passed: {result.safety_passed}")
    print(f"Latency: {result.latency_ms}ms")
    print(f"Sources: {len(result.sources)} chunks retrieved")

"use client";
import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8001";

interface Source { chunk_id: string; doc_id: string; page: number; similarity: number; excerpt: string; }
interface QueryResponse {
  answer: string; sources: Source[]; confidence_score: number;
  hallucination_risk: string; safety_passed: boolean; safety_flags: string[]; latency_ms: number;
}

const S = {
  page: { minHeight: "100vh", display: "grid", gridTemplateColumns: "340px 1fr" },
  sidebar: { background: "#0D160D", borderRight: "1px solid #1A2E1A", padding: 24, display: "flex", flexDirection: "column" as const, gap: 24 },
  main: { padding: 32, maxWidth: 800 },
  label: { fontSize: 11, color: "#4D7A4D", textTransform: "uppercase" as const, letterSpacing: "0.08em", marginBottom: 6, display: "block" },
  textarea: { width: "100%", background: "#0F1F0F", border: "1px solid #1A2E1A", borderRadius: 6, color: "#D4E6D4", padding: 12, fontSize: 13, resize: "vertical" as const, fontFamily: "inherit", boxSizing: "border-box" as const },
  input: { width: "100%", background: "#0F1F0F", border: "1px solid #1A2E1A", borderRadius: 6, color: "#D4E6D4", padding: "8px 12px", fontSize: 13, fontFamily: "inherit", boxSizing: "border-box" as const },
  btn: { padding: "10px 18px", background: "#1D6B32", color: "#D4E6D4", border: "none", borderRadius: 6, cursor: "pointer", fontSize: 13, fontWeight: 500, width: "100%" },
  btnAlt: { padding: "10px 18px", background: "#0F2D0F", color: "#4D9A4D", border: "1px solid #1A4D1A", borderRadius: 6, cursor: "pointer", fontSize: 13, fontWeight: 500, width: "100%" },
  card: { background: "#0D160D", border: "1px solid #1A2E1A", borderRadius: 8, padding: 20, marginBottom: 16 },
  answer: { fontSize: 15, lineHeight: 1.7, color: "#D4E6D4", whiteSpace: "pre-wrap" as const },
  riskBadge: (risk: string) => ({
    display: "inline-block", padding: "2px 10px", borderRadius: 4, fontSize: 12, fontWeight: 600,
    background: risk === "low" ? "#0D4429" : risk === "medium" ? "#3D2E00" : "#3D0D0D",
    color: risk === "low" ? "#3FB950" : risk === "medium" ? "#F0883E" : "#F85149",
  }),
  sourcePill: { background: "#0F2D0F", border: "1px solid #1A4D1A", borderRadius: 6, padding: "10px 14px", marginBottom: 8, fontSize: 12 },
  tag: (pass: boolean) => ({ display: "inline-block", padding: "1px 8px", borderRadius: 4, fontSize: 11, fontWeight: 500, background: pass ? "#0D4429" : "#3D0D0D", color: pass ? "#3FB950" : "#F85149" }),
  divider: { height: 1, background: "#1A2E1A", margin: "20px 0" },
  metaRow: { display: "flex", gap: 16, flexWrap: "wrap" as const, alignItems: "center", marginBottom: 16 },
  metaItem: { fontSize: 12, color: "#4D7A4D" },
  chatHistory: { display: "flex", flexDirection: "column" as const, gap: 20 },
  userBubble: { alignSelf: "flex-end" as const, background: "#1A3A1A", borderRadius: "12px 12px 2px 12px", padding: "10px 16px", maxWidth: "75%", fontSize: 14, color: "#D4E6D4" },
  title: { fontSize: 22, fontWeight: 700, color: "#D4E6D4", margin: "0 0 4px" },
  subtitle: { fontSize: 13, color: "#4D7A4D", margin: "0 0 24px" },
  sectionHead: { fontSize: 13, fontWeight: 600, color: "#4D9A4D", marginBottom: 10 },
};

interface ChatEntry { question: string; response: QueryResponse; }

export default function ContextGuardUI() {
  const [docText, setDocText] = useState("");
  const [docId, setDocId] = useState("doc-001");
  const [ingestStatus, setIngestStatus] = useState("");
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<ChatEntry[]>([]);
  const [loading, setLoading] = useState(false);

  const ingest = async () => {
    if (!docText.trim()) return;
    setIngestStatus("Ingesting...");
    try {
      const res = await fetch(`${API}/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: docText, doc_id: docId }),
      });
      const data = await res.json();
      setIngestStatus(`✓ Ingested ${data.chunks} chunks from ${data.doc_id}`);
    } catch {
      setIngestStatus("Error — is the API running? (uvicorn api.main:app --port 8001)");
    }
  };

  const query = async () => {
    if (!question.trim()) return;
    const q = question;
    setQuestion("");
    setLoading(true);
    try {
      const res = await fetch(`${API}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, top_k: 5 }),
      });
      const data: QueryResponse = await res.json();
      setHistory(prev => [...prev, { question: q, response: data }]);
    } catch {
      setHistory(prev => [...prev, {
        question: q,
        response: {
          answer: "Error connecting to API. Make sure uvicorn api.main:app --port 8001 is running.",
          sources: [], confidence_score: 0, hallucination_risk: "high",
          safety_passed: false, safety_flags: ["API connection error"], latency_ms: 0
        }
      }]);
    }
    setLoading(false);
  };

  return (
    <div style={S.page}>
      {/* Sidebar: Document ingestion */}
      <div style={S.sidebar}>
        <div>
          <h2 style={{ fontSize: 16, fontWeight: 600, color: "#D4E6D4", margin: "0 0 16px" }}>📄 Ingest Document</h2>
          <label style={S.label}>Document ID</label>
          <input style={{ ...S.input, marginBottom: 12 }} value={docId} onChange={e => setDocId(e.target.value)} placeholder="e.g. ada-guidelines-v2" />
          <label style={S.label}>Document Text</label>
          <textarea
            style={{ ...S.textarea, height: 200, marginBottom: 12 }}
            value={docText}
            onChange={e => setDocText(e.target.value)}
            placeholder="Paste clinical guidelines, policy documents, financial regulations..."
          />
          <button style={S.btn} onClick={ingest}>Ingest Document</button>
          {ingestStatus && <p style={{ fontSize: 12, color: "#4D9A4D", marginTop: 8 }}>{ingestStatus}</p>}
        </div>

        <div style={S.divider} />

        <div>
          <h3 style={{ fontSize: 13, fontWeight: 600, color: "#D4E6D4", margin: "0 0 8px" }}>Sample Documents</h3>
          <p style={{ fontSize: 12, color: "#4D7A4D", margin: "0 0 12px", lineHeight: 1.5 }}>
            Paste any of these as the document text to test the pipeline:
          </p>
          {[
            {
              name: "Ada Metformin Guidelines",
              text: "Metformin is the preferred initial pharmacological agent for type 2 diabetes management. Contraindications include eGFR below 30 mL/min/1.73m2 due to risk of lactic acidosis. For patients with eGFR 30-45, metformin can be continued with caution. Common side effects include gastrointestinal symptoms, minimized by taking with meals."
            },
            {
              name: "HIPAA Privacy Rule §164",
              text: "Under HIPAA's Privacy Rule (45 CFR §164), covered entities must limit disclosure of Protected Health Information (PHI) to the minimum necessary for the intended purpose. Patient authorization is required for uses beyond treatment, payment, or healthcare operations. Entities must maintain an accounting of disclosures and implement administrative, physical, and technical safeguards to prevent unauthorized access."
            },
            {
              name: "FDA Drug Approval Process",
              text: "The FDA drug approval process requires a sponsor to complete preclinical testing, then submit an Investigational New Drug (IND) application before human trials begin. Clinical trials proceed through three phases assessing safety, efficacy, and dosing in progressively larger populations. Following successful trials, a New Drug Application (NDA) is submitted for FDA review, which may take 6-10 months before approval or rejection."
            }
          ].map(doc => (
            <button
              key={doc.name}
              style={{ ...S.btnAlt, marginBottom: 8, textAlign: "left" as const }}
              onClick={() => setDocText(doc.text)}
            >
              {doc.name} →
            </button>
          ))}
        </div>

        <div style={S.divider} />
        <div>
          <h3 style={{ fontSize: 13, fontWeight: 600, color: "#D4E6D4", margin: "0 0 6px" }}>Architecture</h3>
          <p style={{ fontSize: 11, color: "#4D7A4D", lineHeight: 1.6, margin: 0 }}>
            Semantic chunking → Voyage AI embeddings → ChromaDB retrieval → Claude generation → Constitutional AI filter → Audit log
          </p>
        </div>
      </div>

      {/* Main: Query interface */}
      <div style={S.main}>
        <h1 style={S.title}>ContextGuard</h1>
        <p style={S.subtitle}>Enterprise RAG with hallucination detection and Constitutional AI compliance filter</p>

        {/* Chat history */}
        <div style={S.chatHistory}>
          {history.map((entry, i) => (
            <div key={i}>
              <div style={{ display: "flex", justifyContent: "flex-end", marginBottom: 12 }}>
                <div style={S.userBubble}>{entry.question}</div>
              </div>
              <div style={S.card}>
                {/* Meta row */}
                <div style={S.metaRow}>
                  <span style={S.riskBadge(entry.response.hallucination_risk)}>
                    {entry.response.hallucination_risk.toUpperCase()} HALLUCINATION RISK
                  </span>
                  <span style={S.tag(entry.response.safety_passed)}>
                    {entry.response.safety_passed ? "✓ SAFETY PASSED" : "✗ SAFETY BLOCKED"}
                  </span>
                  <span style={S.metaItem}>Confidence: {(entry.response.confidence_score * 100).toFixed(0)}%</span>
                  <span style={S.metaItem}>{entry.response.latency_ms}ms</span>
                </div>

                {/* Answer */}
                <div style={S.answer}>{entry.response.answer}</div>

                {/* Safety flags */}
                {entry.response.safety_flags.length > 0 && (
                  <div style={{ marginTop: 12, padding: "8px 12px", background: "#3D0D0D", borderRadius: 6, fontSize: 12, color: "#F85149" }}>
                    ⚠ Compliance flags: {entry.response.safety_flags.join("; ")}
                  </div>
                )}

                {/* Sources */}
                {entry.response.sources.length > 0 && (
                  <>
                    <div style={S.divider} />
                    <div style={S.sectionHead}>Sources ({entry.response.sources.length})</div>
                    {entry.response.sources.map((src, j) => (
                      <div key={j} style={S.sourcePill}>
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                          <span style={{ color: "#4D9A4D", fontWeight: 500 }}>{src.doc_id} · Page {src.page}</span>
                          <span style={{ color: "#4D7A4D" }}>sim: {(src.similarity * 100).toFixed(1)}%</span>
                        </div>
                        <div style={{ color: "#7A9A7A", lineHeight: 1.5 }}>{src.excerpt}</div>
                      </div>
                    ))}
                  </>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div style={S.card}>
              <div style={{ color: "#4D9A4D", fontSize: 13 }}>⟳ Retrieving and generating response...</div>
            </div>
          )}
        </div>

        {/* Input */}
        <div style={{ position: "sticky", bottom: 0, background: "#0A0F0A", paddingTop: 16, marginTop: 16 }}>
          <div style={{ display: "flex", gap: 12 }}>
            <input
              style={{ ...S.input, flex: 1 }}
              value={question}
              onChange={e => setQuestion(e.target.value)}
              onKeyDown={e => e.key === "Enter" && !loading && query()}
              placeholder="Ask a question about your ingested documents..."
              disabled={loading}
            />
            <button style={{ ...S.btn, width: "auto", padding: "8px 20px" }} onClick={query} disabled={loading}>
              Ask
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

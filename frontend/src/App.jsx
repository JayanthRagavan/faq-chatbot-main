import React, { useEffect, useRef, useState } from "react";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");
const apiUrl = (path) => `${API_BASE}${path}`;

const CATEGORIES = [
  "Admissions",
  "Academics",
  "Placements",
  "Scholarships",
  "Examinations",
  "Campus Facilities",
  "General",
];

const SAMPLE_QUESTIONS = [
  "How can I apply for admission?",
  "Are scholarships available?",
  "Can I live in a hostel on campus?",
  "What companies recruit students?",
];

function initialsFor(name) {
  const parts = (name || "").trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "U";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

export default function App() {
  const [status, setStatus] = useState(null);
  const [profile, setProfile] = useState(null);
  const [loginName, setLoginName] = useState("");
  const [loginRole, setLoginRole] = useState("Student");
  const [loginError, setLoginError] = useState("");

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loadingAsk, setLoadingAsk] = useState(false);
  const [uploadingPdf, setUploadingPdf] = useState(false);
  const fileInputRef = useRef(null);

  const [threshold, setThreshold] = useState(0.45);
  const [panelRetrieval, setPanelRetrieval] = useState(false);
  const [panelManage, setPanelManage] = useState(false);
  const [panelUnknown, setPanelUnknown] = useState(false);
  const [panelEval, setPanelEval] = useState(false);

  const [pcKey, setPcKey] = useState("");
  const [pcIndex, setPcIndex] = useState("college-faq-chatbot");
  const [pcEnabled, setPcEnabled] = useState(false);
  const [pcMsg, setPcMsg] = useState("");
  const [geminiKey, setGeminiKey] = useState("");
  const [geminiEnabled, setGeminiEnabled] = useState(false);

  const [manageTab, setManageTab] = useState("add");
  const [faqs, setFaqs] = useState([]);
  const [addCat, setAddCat] = useState("Admissions");
  const [addQ, setAddQ] = useState("");
  const [addA, setAddA] = useState("");
  const [editId, setEditId] = useState("");
  const [editCat, setEditCat] = useState("Admissions");
  const [editQ, setEditQ] = useState("");
  const [editA, setEditA] = useState("");
  const [delId, setDelId] = useState("");
  const [delConfirm, setDelConfirm] = useState(false);
  const [manageFeedback, setManageFeedback] = useState({ type: "", text: "" });

  const [unknownRows, setUnknownRows] = useState([]);
  const [evalReport, setEvalReport] = useState(null);
  const [evalLoading, setEvalLoading] = useState(false);

  const isAdmin = profile?.role === "Staff / Admin";

  async function fetchStatus() {
    const res = await fetch(apiUrl("/api/status"));
    const data = await res.json();
    setStatus(data);
    setThreshold(data.default_thresholds?.[data.method] ?? data.threshold ?? 0.45);
    setPcIndex(data.pinecone_index || "college-faq-chatbot");
    setPcEnabled(Boolean(data.use_pinecone));
    setGeminiEnabled(Boolean(data.use_gemini));
  }

  async function fetchFaqs() {
    const res = await fetch(apiUrl("/api/faqs"));
    const data = await res.json();
    const list = data.faqs || [];
    setFaqs(list);
    if (list.length > 0 && !editId) {
      setEditId(list[0].id);
      setEditCat(list[0].category);
      setEditQ(list[0].question);
      setEditA(list[0].answer);
      setDelId(list[0].id);
    }
  }

  async function fetchUnknown() {
    const res = await fetch(apiUrl("/api/unknown"));
    const data = await res.json();
    setUnknownRows(data.rows || []);
  }

  useEffect(() => {
    fetchStatus();
  }, []);

  useEffect(() => {
    if (isAdmin && panelManage) fetchFaqs();
  }, [isAdmin, panelManage]);

  useEffect(() => {
    if (isAdmin && panelUnknown) fetchUnknown();
  }, [isAdmin, panelUnknown]);

  async function updateSettings(patch) {
    const res = await fetch(apiUrl("/api/settings"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await res.json();
    if (res.ok) {
      setStatus(data);
      setThreshold(data.default_thresholds?.[data.method] ?? data.threshold ?? 0.45);
    }
  }

  async function submitQuestion(qText) {
    const q = (qText || "").trim();
    if (!q || loadingAsk) return;
    const now = new Date().toISOString().slice(0, 19).replace("T", " ");
    setMessages((prev) => [...prev, { role: "user", content: q, timestamp: now }]);
    setInput("");
    setLoadingAsk(true);
    try {
      const res = await fetch(apiUrl("/api/ask"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          threshold,
          top_k: 4,
          ...(pcKey ? { pinecone_api_key: pcKey } : {}),
          ...(pcIndex ? { pinecone_index: pcIndex } : {}),
          ...(geminiKey ? { gemini_api_key: geminiKey } : {}),
        }),
      });
      const result = await res.json();
      if (!res.ok) {
        setMessages((prev) => [
          ...prev,
          {
            role: "bot",
            result: {
              answer: `Error: ${result.error || "Request failed."}`,
              score: 0,
              category: null,
              confident: false,
              top_matches: [],
              corrections: {},
            },
            timestamp: now,
          },
        ]);
      } else {
        setMessages((prev) => [...prev, { role: "bot", result, timestamp: now }]);
      }
    } finally {
      setLoadingAsk(false);
    }
  }

  async function handlePdfUpload(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          result: {
            answer: "Please select a valid PDF (.pdf) file.",
            score: 0,
            category: null,
            confident: false,
            top_matches: [],
            corrections: {},
          },
          timestamp: new Date().toISOString().slice(0, 19).replace("T", " "),
        },
      ]);
      return;
    }

    setUploadingPdf(true);
    const now = new Date().toISOString().slice(0, 19).replace("T", " ");
    try {
      const dataBase64 = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(new Error("Failed to read PDF file."));
        reader.readAsDataURL(file);
      });
      const res = await fetch(apiUrl("/api/upload-pdf"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: file.name,
          dataBase64,
          ...(pcKey ? { pinecone_api_key: pcKey } : {}),
          ...(pcIndex ? { pinecone_index: pcIndex } : {}),
        }),
      });
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          result: res.ok
            ? {
                answer: `📄 Uploaded "${data.filename}" (${data.chunks} chunks indexed in Pinecone). You can now ask questions from this document!`,
                score: 1.0,
                category: "Uploaded Document",
                confident: true,
                top_matches: [],
                corrections: {},
              }
            : {
                answer: `PDF upload failed: ${data.error || "Unknown error"}`,
                score: 0,
                category: null,
                confident: false,
                top_matches: [],
                corrections: {},
              },
          timestamp: now,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          result: {
            answer: `PDF upload failed: ${err.message}`,
            score: 0,
            category: null,
            confident: false,
            top_matches: [],
            corrections: {},
          },
          timestamp: now,
        },
      ]);
    } finally {
      setUploadingPdf(false);
    }
  }

  function exportCsv() {
    const lines = ["timestamp,role,message,category,similarity,method"];
    for (const msg of messages) {
      const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
      if (msg.role === "user") {
        lines.push([msg.timestamp, profile?.name || "Student", msg.content, "", "", ""].map(esc).join(","));
      } else {
        const r = msg.result;
        lines.push([msg.timestamp, "Assistant", r.answer, r.category || "", r.score, r.method || ""].map(esc).join(","));
      }
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "chat_transcript.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportEvalCsv() {
    if (!evalReport?.detailed) return;
    const lines = ["Query,Type,Expected,Best Match,Score,Outcome"];
    for (const r of evalReport.detailed) {
      const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
      lines.push([r.query, r.type, r.expected, r.best_match, r.score, r.outcome].map(esc).join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `evaluation_report_${evalReport.method}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleLogin(e) {
    e.preventDefault();
    if (!loginName.trim()) {
      setLoginError("Please enter your name or ID.");
      return;
    }
    setLoginError("");
    setProfile({ name: loginName.trim(), role: loginRole });
  }

  function handleSignOut() {
    setProfile(null);
    setPanelRetrieval(false);
    setPanelManage(false);
    setPanelUnknown(false);
    setPanelEval(false);
    setEvalReport(null);
  }

  async function handleAddFaq(e) {
    e.preventDefault();
    setManageFeedback({ type: "", text: "" });
    const res = await fetch(apiUrl("/api/faqs"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: addCat, question: addQ, answer: addA }),
    });
    const data = await res.json();
    if (res.ok) {
      setAddQ("");
      setAddA("");
      setManageFeedback({ type: "ok", text: `Added ${data.id}.` });
      fetchFaqs();
      fetchStatus();
    } else {
      setManageFeedback({ type: "err", text: data.error || "Failed to add FAQ." });
    }
  }

  async function handleEditFaq(e) {
    e.preventDefault();
    setManageFeedback({ type: "", text: "" });
    const res = await fetch(apiUrl("/api/faqs"), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: editId, category: editCat, question: editQ, answer: editA }),
    });
    const data = await res.json();
    if (res.ok) {
      setManageFeedback({ type: "ok", text: `Updated ${editId}.` });
      fetchFaqs();
      fetchStatus();
    } else {
      setManageFeedback({ type: "err", text: data.error || "Failed to update FAQ." });
    }
  }

  async function handleDeleteFaq() {
    setManageFeedback({ type: "", text: "" });
    const res = await fetch(apiUrl(`/api/faqs?id=${encodeURIComponent(delId)}`), { method: "DELETE" });
    const data = await res.json();
    if (res.ok) {
      setDelConfirm(false);
      setManageFeedback({ type: "ok", text: `Deleted ${delId}.` });
      setEditId("");
      fetchFaqs();
      fetchStatus();
    } else {
      setManageFeedback({ type: "err", text: data.error || "Failed to delete FAQ." });
    }
  }

  async function handleSyncPinecone() {
    setPcMsg("");
    const res = await fetch(apiUrl("/api/pinecone/sync"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pinecone_api_key: pcKey, pinecone_index: pcIndex }),
    });
    const data = await res.json();
    if (res.ok) {
      setPcMsg(`Synced ${data.synced} FAQs to Pinecone index '${data.index}'.`);
      fetchStatus();
    } else {
      setPcMsg(`Error: ${data.error}`);
    }
  }

  async function handleRunEval() {
    setEvalLoading(true);
    try {
      const res = await fetch(apiUrl("/api/evaluate"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ threshold }),
      });
      const data = await res.json();
      if (res.ok) setEvalReport(data);
    } finally {
      setEvalLoading(false);
    }
  }

  return (
    <div className="layout">
      {/* Sidebar */}
      <aside className="sidebar">
        <h2 className="sidebar-title">🎓 Helpdesk Portal</h2>

        {!profile ? (
          <div className="card">
            <form onSubmit={handleLogin}>
              <strong>Sign in to your profile</strong>
              <label>Full Name or Student ID</label>
              <input
                type="text"
                placeholder="e.g. Aarav / 22CS104"
                value={loginName}
                onChange={(e) => setLoginName(e.target.value)}
              />
              <label>Role</label>
              <select value={loginRole} onChange={(e) => setLoginRole(e.target.value)}>
                <option value="Student">Student</option>
                <option value="Staff / Admin">Staff / Admin</option>
              </select>
              {loginError && <div className="alert alert-err">{loginError}</div>}
              <div style={{ marginTop: 10 }}>
                <button className="btn btn-primary" type="submit">
                  Sign In
                </button>
              </div>
            </form>
            <div style={{ marginTop: 8 }}>
              <button
                className="btn"
                type="button"
                onClick={() => setProfile({ name: "Guest Student", role: "Student" })}
              >
                Continue as Guest Student
              </button>
            </div>
          </div>
        ) : (
          <>
            <div className="profile-card">
              <div className="avatar">{initialsFor(profile.name)}</div>
              <div>
                <div className="profile-name">{profile.name}</div>
                <div className="profile-role">{profile.role}</div>
              </div>
            </div>
            <button className="btn" onClick={handleSignOut}>
              🚪 Sign Out
            </button>
          </>
        )}

        <hr style={{ border: "none", borderTop: "1px solid #93c5fd", width: "100%" }} />
        <strong style={{ fontSize: "0.86rem" }}>Workspace Options</strong>

        <button className="btn btn-left" onClick={() => setPanelRetrieval((v) => !v)}>
          {panelRetrieval ? "▾" : "▸"} ⚙️ Retrieval Settings
        </button>

        {panelRetrieval && status && (
          <div className="card">
            <label>Retrieval Method</label>
            <select
              value={status.requested_method}
              onChange={(e) => updateSettings({ method: e.target.value })}
            >
              <option value="auto">auto (Dynamic Hybrid)</option>
              <option value="hybrid">hybrid (BGE + TF-IDF)</option>
              <option value="embeddings">embeddings (BGE Semantic)</option>
              <option value="tfidf">tfidf (Lexical)</option>
            </select>

            {status.smu_available && (
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={status.include_smu}
                  onChange={(e) => updateSettings({ include_smu: e.target.checked })}
                />
                Include SMU_FAQDataset (250 FAQs)
              </label>
            )}

            <label>Confidence Threshold: {threshold.toFixed(2)}</label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
            />

            <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid #e0f2fe" }}>
              <strong style={{ fontSize: "0.82rem" }}>☁️ Pinecone Vector DB</strong>
              <label>Pinecone API Key</label>
              <input
                type="password"
                value={pcKey}
                placeholder="pcsk_..."
                onChange={(e) => setPcKey(e.target.value)}
              />
              <label>Index Name</label>
              <input type="text" value={pcIndex} onChange={(e) => setPcIndex(e.target.value)} />
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={pcEnabled}
                  onChange={(e) => {
                    setPcEnabled(e.target.checked);
                    updateSettings({
                      use_pinecone: e.target.checked,
                      pinecone_api_key: pcKey,
                      pinecone_index: pcIndex,
                    });
                  }}
                />
                Use Pinecone Vector DB
              </label>
              <button className="btn" type="button" onClick={handleSyncPinecone}>
                ☁️ Sync FAQs to Pinecone
              </button>
              {pcMsg && <div className="alert alert-info">{pcMsg}</div>}
            </div>

            <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid #e0f2fe" }}>
              <strong style={{ fontSize: "0.82rem" }}>✨ Gemini RAG (gemini-4-hydrogen)</strong>
              <label>Gemini API Key</label>
              <input
                type="password"
                value={geminiKey}
                placeholder="AIza..."
                onChange={(e) => setGeminiKey(e.target.value)}
              />
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={geminiEnabled}
                  onChange={(e) => {
                    setGeminiEnabled(e.target.checked);
                    updateSettings({
                      use_gemini: e.target.checked,
                      gemini_api_key: geminiKey,
                    });
                  }}
                />
                Enable Gemini RAG Answers
              </label>
            </div>

            {status.fallback_reason && <div className="alert alert-info">{status.fallback_reason}</div>}
            <div className="muted-note">
              Active: <b>{status.method}</b> · DB: <b>{status.pinecone_active ? "Pinecone" : "Local"}</b> · FAQs:{" "}
              <b>{status.faq_count}</b>
            </div>
            <button
              className="btn"
              style={{ marginTop: 6 }}
              onClick={() => fetch(apiUrl("/api/reload"), { method: "POST" }).then(fetchStatus)}
            >
              🔄 Reload Knowledge Base
            </button>
          </div>
        )}

        {isAdmin ? (
          <>
            <button className="btn btn-left" onClick={() => setPanelManage((v) => !v)}>
              {panelManage ? "▾" : "▸"} 📚 Manage FAQs
            </button>
            {panelManage && (
              <div className="card">
                <div className="tabs">
                  <button
                    className={`tab-btn ${manageTab === "add" ? "active" : ""}`}
                    onClick={() => setManageTab("add")}
                  >
                    Add
                  </button>
                  <button
                    className={`tab-btn ${manageTab === "edit" ? "active" : ""}`}
                    onClick={() => setManageTab("edit")}
                  >
                    Edit
                  </button>
                  <button
                    className={`tab-btn ${manageTab === "del" ? "active" : ""}`}
                    onClick={() => setManageTab("del")}
                  >
                    Delete
                  </button>
                </div>

                {manageFeedback.text && (
                  <div className={`alert ${manageFeedback.type === "ok" ? "alert-ok" : "alert-err"}`}>
                    {manageFeedback.text}
                  </div>
                )}

                {manageTab === "add" && (
                  <form onSubmit={handleAddFaq}>
                    <label>Category</label>
                    <select value={addCat} onChange={(e) => setAddCat(e.target.value)}>
                      {CATEGORIES.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                    <label>Question</label>
                    <input type="text" value={addQ} onChange={(e) => setAddQ(e.target.value)} />
                    <label>Answer</label>
                    <textarea rows={3} value={addA} onChange={(e) => setAddA(e.target.value)} />
                    <button className="btn btn-primary" style={{ marginTop: 8 }} type="submit">
                      Add FAQ
                    </button>
                  </form>
                )}

                {manageTab === "edit" && (
                  <form onSubmit={handleEditFaq}>
                    <label>Select FAQ</label>
                    <select
                      value={editId}
                      onChange={(e) => {
                        const row = faqs.find((f) => f.id === e.target.value);
                        if (row) {
                          setEditId(row.id);
                          setEditCat(row.category);
                          setEditQ(row.question);
                          setEditA(row.answer);
                        }
                      }}
                    >
                      {faqs.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.id} — {f.question.slice(0, 36)}
                        </option>
                      ))}
                    </select>
                    <label>Category</label>
                    <select value={editCat} onChange={(e) => setEditCat(e.target.value)}>
                      {CATEGORIES.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                    <label>Question</label>
                    <input type="text" value={editQ} onChange={(e) => setEditQ(e.target.value)} />
                    <label>Answer</label>
                    <textarea rows={3} value={editA} onChange={(e) => setEditA(e.target.value)} />
                    <button className="btn btn-primary" style={{ marginTop: 8 }} type="submit">
                      Save Changes
                    </button>
                  </form>
                )}

                {manageTab === "del" && (
                  <div>
                    <label>Select FAQ to Delete</label>
                    <select value={delId} onChange={(e) => setDelId(e.target.value)}>
                      {faqs.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.id} — {f.question.slice(0, 36)}
                        </option>
                      ))}
                    </select>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={delConfirm}
                        onChange={(e) => setDelConfirm(e.target.checked)}
                      />
                      Confirm deletion
                    </label>
                    <button className="btn" disabled={!delConfirm} onClick={handleDeleteFaq}>
                      🗑️ Delete FAQ
                    </button>
                  </div>
                )}
              </div>
            )}

            <button className="btn btn-left" onClick={() => setPanelUnknown((v) => !v)}>
              {panelUnknown ? "▾" : "▸"} 🔍 Unknown Questions
            </button>
            {panelUnknown && (
              <div className="card">
                {unknownRows.length === 0 ? (
                  <div className="muted-note">Nothing logged yet.</div>
                ) : (
                  <div style={{ maxHeight: 200, overflowY: "auto" }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Question</th>
                          <th>Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {unknownRows.map((r, i) => (
                          <tr key={i}>
                            <td>{r.question}</td>
                            <td>{r.best_score}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <button
                  className="btn"
                  onClick={() => fetch(apiUrl("/api/unknown"), { method: "DELETE" }).then(fetchUnknown)}
                >
                  🗑️ Clear Log
                </button>
              </div>
            )}

            <button className="btn btn-left" onClick={() => setPanelEval((v) => !v)}>
              {panelEval ? "▾" : "▸"} 📊 Evaluation & Report
            </button>
          </>
        ) : (
          <div className="muted-note">
            Sign in as <b>Staff / Admin</b> to manage FAQs, review unknown questions, or run model evaluation.
          </div>
        )}
      </aside>

      {/* Main Content */}
      <main className="main">
        <section className="hero">
          <h1>🎓 College Helpdesk Assistant</h1>
          <p>Instant answers on admissions, academics, placements, scholarships, exams &amp; campus life.</p>
          <div className="pills">
            <span className="pill">
              👤 {profile ? `${profile.name} (${profile.role})` : "Visitor (Guest)"}
            </span>
            <span className="pill">🧠 Mode: {status?.method || "loading..."}</span>
            <span className="pill">🗄️ DB: {status?.pinecone_active ? "Pinecone" : "Local"}</span>
            {status?.gemini_active && <span className="pill">✨ RAG: Gemini</span>}
            <span className="pill">📚 {status?.faq_count ?? "..."} FAQs</span>
          </div>
        </section>

        {!profile ? (
          <div className="alert alert-info">
            Sign in from the <b>Helpdesk Portal</b> sidebar (or click <b>Continue as Guest Student</b>) to start
            chatting.
          </div>
        ) : (
          <>
            {isAdmin && panelEval && (
              <section className="card" style={{ marginBottom: 20 }}>
                <h3 style={{ marginTop: 0, color: "#0c4a6e" }}>
                  📊 Staff Evaluation &amp; Error Analysis (Isolated Test Dataset)
                </h3>
                <p className="muted-note">
                  Runs strictly on the separate 60-query <code>evaluation/test_set.csv</code> (paraphrases, spelling
                  errors, ambiguous &amp; out-of-scope queries) — never mixed with <code>data/faqs.csv</code> or
                  student logs.
                </p>
                <button className="btn btn-primary" disabled={evalLoading} onClick={handleRunEval}>
                  {evalLoading ? "Running Evaluation..." : "▶️ Run Evaluation on Separate Test Set"}
                </button>

                {evalReport && (
                  <div style={{ marginTop: 14 }}>
                    <div className="metrics-grid">
                      <div className="metric-card">
                        <div className="metric-label">Overall Accuracy</div>
                        <div className="metric-val">
                          {Math.round((100 * evalReport.metrics.decisions_ok) / evalReport.metrics.n)}%
                        </div>
                        <div className="metric-sub">
                          {evalReport.metrics.decisions_ok}/{evalReport.metrics.n}
                        </div>
                      </div>
                      <div className="metric-card">
                        <div className="metric-label">Top-1 Retrieval</div>
                        <div className="metric-val">
                          {Math.round((100 * evalReport.metrics.top1) / evalReport.metrics.ins)}%
                        </div>
                        <div className="metric-sub">
                          {evalReport.metrics.top1}/{evalReport.metrics.ins}
                        </div>
                      </div>
                      <div className="metric-card">
                        <div className="metric-label">Top-3 Retrieval</div>
                        <div className="metric-val">
                          {Math.round((100 * evalReport.metrics.top3) / evalReport.metrics.ins)}%
                        </div>
                        <div className="metric-sub">
                          {evalReport.metrics.top3}/{evalReport.metrics.ins}
                        </div>
                      </div>
                      <div className="metric-card">
                        <div className="metric-label">OOS Refused</div>
                        <div className="metric-val">
                          {Math.round((100 * evalReport.metrics.oos_ok) / evalReport.metrics.oos)}%
                        </div>
                        <div className="metric-sub">
                          {evalReport.metrics.oos_ok}/{evalReport.metrics.oos}
                        </div>
                      </div>
                    </div>

                    <strong>Breakdown by Query Type</strong>
                    <table>
                      <thead>
                        <tr>
                          <th>Query Type</th>
                          <th>Total</th>
                          <th>Correct Decisions</th>
                          <th>Accuracy</th>
                        </tr>
                      </thead>
                      <tbody>
                        {evalReport.breakdown.map((b) => (
                          <tr key={b.type}>
                            <td>{b.type}</td>
                            <td>{b.total}</td>
                            <td>{b.correct}</td>
                            <td>{b.total ? `${Math.round((100 * b.correct) / b.total)}%` : "n/a"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>

                    <strong>
                      Incorrect Responses Analysis ({evalReport.errors.length} of {evalReport.detailed.length})
                    </strong>
                    {evalReport.errors.length === 0 ? (
                      <div className="alert alert-ok">Zero errors on the test set at this threshold!</div>
                    ) : (
                      <table>
                        <thead>
                          <tr>
                            <th>Query</th>
                            <th>Type</th>
                            <th>Expected</th>
                            <th>Best Match</th>
                            <th>Score</th>
                            <th>Outcome</th>
                          </tr>
                        </thead>
                        <tbody>
                          {evalReport.errors.map((err, idx) => (
                            <tr key={idx}>
                              <td>{err.query}</td>
                              <td>{err.type}</td>
                              <td>{err.expected}</td>
                              <td>{err.best_match}</td>
                              <td>{err.score}</td>
                              <td>{err.outcome}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}

                    <button className="btn" onClick={exportEvalCsv}>
                      ⬇️ Download Full Evaluation Report (CSV)
                    </button>
                  </div>
                )}
              </section>
            )}

            {messages.length === 0 && (
              <div>
                <p style={{ fontWeight: 700, marginBottom: 8 }}>Popular questions to get started:</p>
                <div className="samples-grid">
                  {SAMPLE_QUESTIONS.map((q) => (
                    <button key={q} className="btn" onClick={() => submitQuestion(q)}>
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="chat-list">
              {messages.map((m, idx) =>
                m.role === "user" ? (
                  <div key={idx} className="msg-card user">
                    <div className="msg-header">🧑‍🎓 {profile.name}</div>
                    <div className="msg-body">{m.content}</div>
                  </div>
                ) : (
                  <div key={idx} className="msg-card bot">
                    <div className="msg-header">🎓 Helpdesk Assistant</div>
                    <div className="msg-body">{m.result.answer}</div>
                    <div className="badges">
                      {m.result.confident ? (
                        <>
                          <span className="badge badge-ok">{m.result.category}</span>
                          <span className="badge badge-score">
                            Similarity {Number(m.result.score).toFixed(2)}
                          </span>
                          {m.result.rag_used && <span className="badge badge-muted">✨ Gemini RAG</span>}
                          {m.result.method === "hybrid" && m.result.semantic_score != null && (
                            <span className="badge badge-muted">
                              Semantic {Number(m.result.semantic_score).toFixed(2)} · TF-IDF{" "}
                              {Number(m.result.tfidf_score).toFixed(2)}
                            </span>
                          )}
                          {m.result.ambiguous && (
                            <span className="badge badge-warn">Ambiguous - see related questions</span>
                          )}
                        </>
                      ) : (
                        <>
                          <span className="badge badge-warn">Fallback</span>
                          <span className="badge badge-warn">
                            Best score {Number(m.result.score).toFixed(2)}
                          </span>
                        </>
                      )}
                    </div>

                    {m.result.corrections && Object.keys(m.result.corrections).length > 0 && (
                      <div className="muted-note" style={{ marginTop: 8 }}>
                        ✏️ Spelling corrected:{" "}
                        {Object.entries(m.result.corrections)
                          .map(([a, b]) => `${a} → ${b}`)
                          .join(", ")}
                      </div>
                    )}

                    {(() => {
                      const related = m.result.confident
                        ? (m.result.top_matches || []).slice(1, 4)
                        : (m.result.top_matches || []).slice(0, 3);
                      if (!related.length) return null;
                      return (
                        <div className="related-box">
                          <div className="related-label">
                            {m.result.confident ? "Related questions:" : "Did you mean:"}
                          </div>
                          {related.map((rel, rIdx) => (
                            <button
                              key={rIdx}
                              className="btn btn-left"
                              onClick={() => submitQuestion(rel.question)}
                            >
                              {rel.question} ({rel.category}, {Number(rel.score).toFixed(2)})
                            </button>
                          ))}
                        </div>
                      );
                    })()}
                  </div>
                )
              )}
            </div>

            {messages.length > 0 && (
              <div className="actions-row">
                <button className="btn" onClick={exportCsv}>
                  ⬇️ Export Chat (CSV)
                </button>
                <button className="btn" onClick={() => setMessages([])}>
                  🧹 Clear Chat
                </button>
              </div>
            )}
          </>
        )}
      </main>

      {profile && (
        <div className="chat-input-bar">
          <form
            className="chat-input-form"
            onSubmit={(e) => {
              e.preventDefault();
              submitQuestion(input);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              style={{ display: "none" }}
              onChange={handlePdfUpload}
            />
            <button
              className="btn attach-btn"
              type="button"
              title="Attach a PDF document"
              disabled={uploadingPdf || loadingAsk}
              onClick={() => fileInputRef.current?.click()}
            >
              {uploadingPdf ? "⏳" : "📎"}
            </button>
            <input
              type="text"
              placeholder="Ask a college question or attach a PDF (📎)..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
            />
            <button className="btn btn-primary" type="submit" disabled={loadingAsk || uploadingPdf}>
              {loadingAsk ? "Thinking..." : uploadingPdf ? "Uploading..." : "Send"}
            </button>
          </form>
        </div>
      )}
    </div>
  );
}

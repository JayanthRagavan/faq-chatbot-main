import React, { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const DOMAIN_COLORS = {
  Admissions: "#0284c7",
  Academics: "#2563eb",
  Placements: "#eab308",
  Scholarships: "#16a34a",
  Examinations: "#f97316",
  "Campus Facilities": "#0d9488",
  "Fees and Payments": "#9333ea",
  "Other / Unsupported Queries": "#64748b",
};

export default function UserHistoryPanel({ apiUrl, token, userName, syncTick = 0, onCommunicated }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [filterMode, setFilterMode] = useState("all");
  const [replyDrafts, setReplyDrafts] = useState({});
  const [sendingId, setSendingId] = useState("");
  const [commFeedback, setCommFeedback] = useState("");

  async function loadUserAnalytics() {
    if (!token) return;
    setLoading(true);
    try {
      const res = await fetch(apiUrl("/api/user/analytics"), {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.ok) setData(await res.json());
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadUserAnalytics();
  }, [token, syncTick]);

  async function sendMessageToAdmin(queryId) {
    const text = (replyDrafts[queryId] || "").trim();
    if (!text) return;
    setSendingId(queryId);
    setCommFeedback("");
    try {
      const res = await fetch(apiUrl("/api/query/communicate"), {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ query_id: queryId, message: text }),
      });
      if (res.ok) {
        setReplyDrafts((prev) => ({ ...prev, [queryId]: "" }));
        setCommFeedback("Message sent to Admin Portal.");
        await loadUserAnalytics();
        if (onCommunicated) onCommunicated();
      }
    } finally {
      setSendingId("");
    }
  }

  function exportUserReportCsv() {
    if (!data?.history) return;
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [
      "Query ID,Timestamp,Domain,Question,Answer Status,Confidence,Relevance,Faithfulness,Latency (ms),Admin Rating,Admin Notes,KB Resolved,Communications",
    ];
    for (const q of data.history) {
      const comms = (q.communications || []).map((c) => `[${c.sender_role}] ${c.message}`).join(" | ");
      lines.push(
        [
          q.query_id,
          q.timestamp,
          q.domain,
          q.original_query,
          q.answer_status,
          q.confidence_score,
          q.answer_relevance ?? 0,
          q.faithfulness ?? 0,
          q.latency_ms,
          q.manual_eval || "Unrated",
          q.eval_notes || "",
          q.kb_resolved ? "Yes" : "No",
          comms,
        ]
          .map(esc)
          .join(",")
      );
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "my_query_analysis_evaluation_report.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  const filteredHistory = (data?.history || []).filter((item) => {
    if (filterMode === "answered") return item.answer_status === "Answered";
    if (filterMode === "needs_attention") return item.answer_status !== "Answered";
    if (filterMode === "with_comms") return (item.communications || []).length > 0 || Boolean(item.manual_eval);
    return true;
  });

  const nonZeroDomains = (data?.domain_breakdown || []).filter((d) => d.count > 0);

  return (
    <section className="card" style={{ marginBottom: 20 }}>
      <div className="analytics-header">
        <div>
          <h3 style={{ margin: 0, color: "#0c4a6e" }}>👤 User Portal Dashboard — Query Analysis &amp; Evaluation</h3>
          <p className="muted-note" style={{ margin: "4px 0 0" }}>
            Personal query analytics, RAG evaluation report, and linked Admin communication for <b>{userName}</b>.
          </p>
        </div>
        <div className="action-row" style={{ marginTop: 0 }}>
          <button
            className="btn btn-primary"
            style={{ width: "auto" }}
            onClick={exportUserReportCsv}
            disabled={!data?.history?.length}
          >
            ⬇️ Export My Report (CSV)
          </button>
          <button className="btn" style={{ width: "auto" }} onClick={loadUserAnalytics} disabled={loading}>
            {loading ? "Refreshing..." : "🔄 Refresh"}
          </button>
        </div>
      </div>

      {commFeedback && <div className="alert alert-ok">{commFeedback}</div>}

      {!data ? (
        <div className="muted-note" style={{ marginTop: 10 }}>
          Loading your User Portal analytics...
        </div>
      ) : (
        <>
          <div className="metrics-grid">
            <div className="metric-card">
              <div className="metric-label">My Total Queries</div>
              <div className="metric-val">{data.total_queries}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Answered Rate</div>
              <div className="metric-val">{data.answered_rate ?? 0}%</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Avg Confidence</div>
              <div className="metric-val">{Number(data.avg_confidence ?? 0).toFixed(3)}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Avg Latency</div>
              <div className="metric-val">{Number(data.avg_latency_ms ?? 0).toFixed(1)} ms</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Unanswered / Low Conf</div>
              <div className="metric-val">{data.unanswered_count}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Admin Updates</div>
              <div className="metric-val">{data.admin_replies_count ?? 0}</div>
            </div>
          </div>

          {nonZeroDomains.length > 0 && (
            <div className="card" style={{ marginBottom: 14 }}>
              <strong style={{ color: "#0c4a6e" }}>My Domain-Wise Query Breakdown</strong>
              <div style={{ width: "100%", height: 220, marginTop: 8 }}>
                <ResponsiveContainer>
                  <BarChart data={nonZeroDomains} margin={{ top: 8, right: 16, left: 0, bottom: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="domain" tick={{ fontSize: 11, fill: "#0f172a" }} interval={0} angle={-12} textAnchor="end" />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#0f172a" }} />
                    <Tooltip formatter={(v, _n, p) => [`${v} queries (${p.payload.percentage}%)`, p.payload.domain]} />
                    <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                      {nonZeroDomains.map((d) => (
                        <Cell key={d.domain} fill={DOMAIN_COLORS[d.domain] || "#0284c7"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {data.top_keywords?.length > 0 && (
            <div className="badges" style={{ marginBottom: 12 }}>
              {data.top_keywords.map((k) => (
                <span key={k.keyword} className="badge badge-muted">
                  {k.keyword} ({k.count})
                </span>
              ))}
            </div>
          )}

          <div className="tabs" style={{ marginBottom: 12 }}>
            <button className={`tab-btn ${filterMode === "all" ? "active" : ""}`} onClick={() => setFilterMode("all")}>
              All ({data.history.length})
            </button>
            <button
              className={`tab-btn ${filterMode === "answered" ? "active" : ""}`}
              onClick={() => setFilterMode("answered")}
            >
              Answered ({data.answered_count ?? 0})
            </button>
            <button
              className={`tab-btn ${filterMode === "needs_attention" ? "active" : ""}`}
              onClick={() => setFilterMode("needs_attention")}
            >
              Low Conf / Unanswered ({data.unanswered_count ?? 0})
            </button>
            <button
              className={`tab-btn ${filterMode === "with_comms" ? "active" : ""}`}
              onClick={() => setFilterMode("with_comms")}
            >
              Admin Updates &amp; Threads
            </button>
          </div>

          {filteredHistory.length === 0 ? (
            <div className="alert alert-info">No queries match this filter yet.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10, maxHeight: 460, overflowY: "auto" }}>
              {filteredHistory.map((item) => (
                <div key={item.query_id} className="query-item">
                  <div style={{ fontWeight: 700 }}>{item.original_query}</div>
                  {item.generated_answer && (
                    <div className="muted-note" style={{ marginTop: 4 }}>
                      <b>Assistant Answer:</b> {item.generated_answer}
                    </div>
                  )}
                  <div className="badges" style={{ marginTop: 6 }}>
                    <span className="badge badge-ok">{item.domain}</span>
                    <span className="badge badge-score">Conf: {Number(item.confidence_score).toFixed(2)}</span>
                    <span className="badge badge-muted">{item.answer_status}</span>
                    <span className="badge badge-muted">{Number(item.latency_ms).toFixed(1)} ms</span>
                    {item.manual_eval && <span className="badge badge-score">Admin Eval: {item.manual_eval}</span>}
                    {item.kb_resolved && <span className="badge badge-ok">KB Resolved ✓</span>}
                    <span className="badge badge-muted">{item.timestamp}</span>
                  </div>

                  {item.eval_notes && (
                    <div className="alert alert-info" style={{ marginTop: 8, padding: "6px 10px", fontSize: "0.84rem" }}>
                      <b>Admin Evaluation Note:</b> {item.eval_notes}
                    </div>
                  )}

                  {(item.communications || []).length > 0 && (
                    <div
                      style={{
                        marginTop: 8,
                        padding: "8px 10px",
                        background: "#f8fafc",
                        border: "1px solid #cbd5e1",
                        borderRadius: 8,
                        display: "flex",
                        flexDirection: "column",
                        gap: 6,
                      }}
                    >
                      <strong style={{ fontSize: "0.8rem", color: "#0c4a6e" }}>Linked User ↔ Admin Thread</strong>
                      {item.communications.map((c) => (
                        <div key={c.comm_id} style={{ fontSize: "0.84rem" }}>
                          <span
                            className={`badge ${c.sender_role === "Staff / Admin" ? "badge-ok" : "badge-score"}`}
                            style={{ marginRight: 6 }}
                          >
                            {c.sender_role === "Staff / Admin" ? `Admin (${c.sender_name})` : `You (${c.sender_name})`}
                          </span>
                          <span>{c.message}</span>
                          <span className="muted-note" style={{ marginLeft: 8, fontSize: "0.75rem" }}>
                            {c.timestamp}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
                    <input
                      type="text"
                      placeholder="Send feedback or ask Admin about this query..."
                      value={replyDrafts[item.query_id] || ""}
                      onChange={(e) => setReplyDrafts((prev) => ({ ...prev, [item.query_id]: e.target.value }))}
                      style={{ marginTop: 0 }}
                    />
                    <button
                      className="btn btn-primary"
                      style={{ width: "auto", whiteSpace: "nowrap" }}
                      disabled={sendingId === item.query_id || !(replyDrafts[item.query_id] || "").trim()}
                      onClick={() => sendMessageToAdmin(item.query_id)}
                    >
                      {sendingId === item.query_id ? "Sending..." : "Send to Admin"}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </section>
  );
}

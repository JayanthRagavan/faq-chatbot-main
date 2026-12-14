import React, { useEffect, useState } from "react";

export default function UserHistoryPanel({ apiUrl, token, userName }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);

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
  }, [token]);

  return (
    <section className="card" style={{ marginBottom: 20 }}>
      <div className="analytics-header">
        <div>
          <h3 style={{ margin: 0, color: "#0c4a6e" }}>📜 My Query History &amp; Personal Analytics</h3>
          <p className="muted-note" style={{ margin: "4px 0 0" }}>
            Showing private query history and domain insights for <b>{userName}</b>.
          </p>
        </div>
        <button className="btn" style={{ width: "auto" }} onClick={loadUserAnalytics} disabled={loading}>
          {loading ? "Loading..." : "🔄 Refresh"}
        </button>
      </div>

      {!data ? (
        <div className="muted-note" style={{ marginTop: 10 }}>
          Loading your query history...
        </div>
      ) : (
        <>
          <div className="metrics-grid">
            <div className="metric-card">
              <div className="metric-label">My Total Queries</div>
              <div className="metric-val">{data.total_queries}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Top Domain</div>
              <div className="metric-val" style={{ fontSize: "1rem" }}>
                {data.top_domains?.[0]?.domain || "N/A"}
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Top Keyword</div>
              <div className="metric-val" style={{ fontSize: "1rem" }}>
                {data.top_keywords?.[0]?.keyword || "N/A"}
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Unanswered / Low Conf</div>
              <div className="metric-val">{data.unanswered_count}</div>
            </div>
          </div>

          {data.top_keywords?.length > 0 && (
            <div className="badges" style={{ marginBottom: 10 }}>
              {data.top_keywords.map((k) => (
                <span key={k.keyword} className="badge badge-muted">
                  {k.keyword} ({k.count})
                </span>
              ))}
            </div>
          )}

          {data.history.length === 0 ? (
            <div className="alert alert-info">You haven&apos;t asked any questions yet in this account.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 340, overflowY: "auto" }}>
              {data.history.map((item) => (
                <div key={item.query_id} className="query-item">
                  <div style={{ fontWeight: 700 }}>{item.original_query}</div>
                  {item.generated_answer && (
                    <div className="muted-note" style={{ marginTop: 4 }}>
                      <b>Answer:</b> {item.generated_answer}
                    </div>
                  )}
                  <div className="badges" style={{ marginTop: 6 }}>
                    <span className="badge badge-ok">{item.domain}</span>
                    <span className="badge badge-score">Conf: {Number(item.confidence_score).toFixed(2)}</span>
                    <span className="badge badge-muted">{item.answer_status}</span>
                    <span className="badge badge-muted">{Number(item.latency_ms).toFixed(1)} ms</span>
                    <span className="badge badge-muted">{item.timestamp}</span>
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

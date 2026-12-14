import React, { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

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

const CATEGORIES = [
  "Admissions",
  "Academics",
  "Placements",
  "Scholarships",
  "Examinations",
  "Campus Facilities",
  "General",
];

function HighlightedText({ text, keywords }) {
  if (!keywords || !keywords.length) return <span>{text}</span>;
  const escaped = keywords
    .filter(Boolean)
    .sort((a, b) => b.length - a.length)
    .map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!escaped.length) return <span>{text}</span>;
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = String(text || "").split(regex);
  return (
    <span>
      {parts.map((part, idx) =>
        keywords.some((k) => k.toLowerCase() === part.toLowerCase()) ? (
          <mark key={idx} className="kw-highlight">
            {part}
          </mark>
        ) : (
          <React.Fragment key={idx}>{part}</React.Fragment>
        )
      )}
    </span>
  );
}

export default function AdminAnalytics({ apiUrl, token, onKbUpdated, syncTick = 0, onSynced }) {
  const [activeTab, setActiveTab] = useState("overview");
  const [dateRange, setDateRange] = useState("all");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [chartType, setChartType] = useState("bar");
  const [loading, setLoading] = useState(false);

  const [summary, setSummary] = useState(null);
  const [domains, setDomains] = useState([]);
  const [users, setUsers] = useState([]);
  const [trends, setTrends] = useState({ daily: [], top_keywords: [] });
  const [unanswered, setUnanswered] = useState([]);
  const [evalMetrics, setEvalMetrics] = useState(null);
  const [kbSuggestions, setKbSuggestions] = useState([]);
  const [commThreads, setCommThreads] = useState([]);
  const [adminReplyDrafts, setAdminReplyDrafts] = useState({});
  const [sendingReplyId, setSendingReplyId] = useState("");
  const [evalTestQuery, setEvalTestQuery] = useState("");
  const [evalTestLoading, setEvalTestLoading] = useState(false);
  const [evalTestMsg, setEvalTestMsg] = useState("");

  const [selectedDomain, setSelectedDomain] = useState(null);
  const [domainSort, setDomainSort] = useState("recent");
  const [domainQueries, setDomainQueries] = useState({ total: 0, queries: [] });

  const [kwDomainFilter, setKwDomainFilter] = useState("All");
  const [keywords, setKeywords] = useState([]);
  const [selectedKeyword, setSelectedKeyword] = useState(null);
  const [keywordQueries, setKeywordQueries] = useState({ total: 0, queries: [] });

  const [resolveTarget, setResolveTarget] = useState(null);
  const [resolveCat, setResolveCat] = useState("Admissions");
  const [resolveQ, setResolveQ] = useState("");
  const [resolveA, setResolveA] = useState("");
  const [resolveMsg, setResolveMsg] = useState("");

  const authHeaders = token ? { Authorization: `Bearer ${token}` } : {};

  function buildQueryParams(extra = {}) {
    const p = new URLSearchParams({ range: dateRange });
    if (dateRange === "custom" && startDate && endDate) {
      p.set("start", startDate);
      p.set("end", endDate);
    }
    for (const [k, v] of Object.entries(extra)) {
      if (v != null && v !== "") p.set(k, String(v));
    }
    return p.toString();
  }

  async function loadDashboard() {
    setLoading(true);
    try {
      const qs = buildQueryParams();
      const [sRes, dRes, uActRes, tRes, uRes, kRes, evRes, kbRes, cRes] = await Promise.all([
        fetch(apiUrl(`/api/admin/analytics/summary?${qs}`), { headers: authHeaders }),
        fetch(apiUrl(`/api/admin/analytics/domains?${qs}`), { headers: authHeaders }),
        fetch(apiUrl(`/api/admin/analytics/users?${qs}`), { headers: authHeaders }),
        fetch(apiUrl(`/api/admin/analytics/trends?${qs}`), { headers: authHeaders }),
        fetch(apiUrl(`/api/admin/analytics/unanswered?${qs}`), { headers: authHeaders }),
        fetch(apiUrl(`/api/admin/analytics/keywords?${buildQueryParams({ domain: kwDomainFilter, limit: 10 })}`), {
          headers: authHeaders,
        }),
        fetch(apiUrl(`/api/admin/evaluation/metrics?${qs}`), { headers: authHeaders }),
        fetch(apiUrl("/api/admin/kb/suggestions"), { headers: authHeaders }),
        fetch(apiUrl("/api/admin/communications"), { headers: authHeaders }),
      ]);
      if (sRes.ok) setSummary(await sRes.json());
      if (dRes.ok) setDomains((await dRes.json()).domains || []);
      if (uActRes.ok) setUsers((await uActRes.json()).users || []);
      if (tRes.ok) setTrends(await tRes.json());
      if (uRes.ok) setUnanswered((await uRes.json()).domains || []);
      if (kRes.ok) setKeywords((await kRes.json()).keywords || []);
      if (evRes.ok) setEvalMetrics(await evRes.json());
      if (kbRes.ok) setKbSuggestions((await kbRes.json()).suggestions || []);
      if (cRes.ok) setCommThreads((await cRes.json()).threads || []);
    } finally {
      setLoading(false);
    }
  }

  async function loadDomainDetails(dom, sort = domainSort) {
    setSelectedDomain(dom);
    const qs = buildQueryParams({ sort, page: 1, page_size: 50 });
    const res = await fetch(apiUrl(`/api/admin/analytics/domain/${encodeURIComponent(dom)}?${qs}`), {
      headers: authHeaders,
    });
    if (res.ok) setDomainQueries(await res.json());
  }

  async function loadKeywordDetails(kw) {
    setSelectedKeyword(kw);
    const qs = buildQueryParams();
    const res = await fetch(apiUrl(`/api/admin/analytics/keyword/${encodeURIComponent(kw)}?${qs}`), {
      headers: authHeaders,
    });
    if (res.ok) setKeywordQueries(await res.json());
  }

  async function handleEvalTestQuery(e) {
    e.preventDefault();
    const q = evalTestQuery.trim();
    if (!q) return;
    setEvalTestLoading(true);
    setEvalTestMsg("");
    try {
      const res = await fetch(apiUrl("/api/ask"), {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders },
        body: JSON.stringify({
          question: q,
          top_k: 4,
          request_id: `admin-eval-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setEvalTestMsg(`Evaluation failed: ${data.error || "Unknown error"}`);
      } else {
        setEvalTestQuery("");
        setEvalTestMsg(
          `Evaluated "${q}" — Category: ${data.category || "Fallback"}, Confidence: ${Number(data.score || 0).toFixed(2)}, Latency: ${Number(data.latency_ms || 0).toFixed(1)} ms`
        );
        await loadDashboard();
        if (onSynced) onSynced();
      }
    } catch (err) {
      setEvalTestMsg(`Evaluation error: ${err?.message || "Network error"}`);
    } finally {
      setEvalTestLoading(false);
    }
  }

  async function handleRate(queryId, rating) {
    const res = await fetch(apiUrl("/api/admin/evaluation/rate"), {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders },
      body: JSON.stringify({ query_id: queryId, rating }),
    });
    if (res.ok) {
      await loadDashboard();
      if (onSynced) onSynced();
    }
  }

  async function sendAdminReply(queryId) {
    const msg = (adminReplyDrafts[queryId] || "").trim();
    if (!msg) return;
    setSendingReplyId(queryId);
    try {
      const res = await fetch(apiUrl("/api/query/communicate"), {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders },
        body: JSON.stringify({ query_id: queryId, message: msg }),
      });
      if (res.ok) {
        setAdminReplyDrafts((prev) => ({ ...prev, [queryId]: "" }));
        await loadDashboard();
        if (onSynced) onSynced();
      }
    } finally {
      setSendingReplyId("");
    }
  }

  async function handleResolveKb(e) {
    e.preventDefault();
    setResolveMsg("");
    const res = await fetch(apiUrl("/api/admin/kb/resolve"), {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders },
      body: JSON.stringify({
        query_id: resolveTarget?.query_id || "",
        category: resolveCat,
        question: resolveQ,
        answer: resolveA,
      }),
    });
    const data = await res.json();
    if (res.ok) {
      setResolveMsg(`Added verified FAQ ${data.id} to Knowledge Base and notified student!`);
      setResolveTarget(null);
      setResolveQ("");
      setResolveA("");
      await loadDashboard();
      if (onKbUpdated) onKbUpdated();
      if (onSynced) onSynced();
    } else {
      setResolveMsg(`Error: ${data.error}`);
    }
  }

  function downloadEvalCsv() {
    if (!evalMetrics?.queries) return;
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [
      "Query,User,Domain,Confidence,Relevance,Faithfulness,Latency(ms),Status,Manual Eval,Timestamp",
      ...evalMetrics.queries.map((q) =>
        [
          q.original_query,
          q.user_id,
          q.domain,
          q.confidence_score,
          q.answer_relevance,
          q.faithfulness,
          q.latency_ms,
          q.answer_status,
          q.manual_eval || "Unrated",
          q.timestamp,
        ]
          .map(esc)
          .join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "rag_evaluation_report.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  async function downloadEvalPdf() {
    const qs = buildQueryParams();
    const res = await fetch(apiUrl(`/api/admin/evaluation/report.pdf?${qs}`), {
      headers: authHeaders,
    });
    if (!res.ok) return;
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "rag_evaluation_report.pdf";
    a.click();
    URL.revokeObjectURL(url);
  }

  useEffect(() => {
    loadDashboard();
  }, [dateRange, kwDomainFilter, token, syncTick]);

  useEffect(() => {
    if (selectedDomain) loadDomainDetails(selectedDomain, domainSort);
  }, [domainSort]);

  return (
    <section className="card" style={{ marginBottom: 20 }}>
      <div className="analytics-header">
        <div>
          <h3 style={{ margin: 0, color: "#0c4a6e" }}>📈 Admin Query Analytics &amp; RAG Evaluation</h3>
          <p className="muted-note" style={{ margin: "4px 0 0" }}>
            Domain analytics, per-user activity, manual RAG evaluation, downloadable CSV/PDF reports, and KB improvement.
          </p>
        </div>
        <button className="btn" style={{ width: "auto" }} onClick={loadDashboard} disabled={loading}>
          {loading ? "Refreshing..." : "🔄 Refresh"}
        </button>
      </div>

      {/* Sub-tabs */}
      <div className="tabs" style={{ marginTop: 12 }}>
        <button className={`tab-btn ${activeTab === "overview" ? "active" : ""}`} onClick={() => setActiveTab("overview")}>
          📊 Domain &amp; User Analytics
        </button>
        <button className={`tab-btn ${activeTab === "eval" ? "active" : ""}`} onClick={() => setActiveTab("eval")}>
          🧪 RAG Evaluation &amp; Reports
        </button>
        <button className={`tab-btn ${activeTab === "comms" ? "active" : ""}`} onClick={() => setActiveTab("comms")}>
          💬 User ↔ Admin Comms ({commThreads.filter((t) => t.needs_admin_reply).length} pending)
        </button>
        <button className={`tab-btn ${activeTab === "kb" ? "active" : ""}`} onClick={() => setActiveTab("kb")}>
          🛠️ KB Improvement ({kbSuggestions.length})
        </button>
      </div>

      {/* Date Filters */}
      <div className="analytics-filters">
        <select value={dateRange} onChange={(e) => setDateRange(e.target.value)} style={{ width: "auto" }}>
          <option value="all">All Time</option>
          <option value="today">Today</option>
          <option value="7d">Last 7 Days</option>
          <option value="30d">Last 30 Days</option>
          <option value="custom">Custom Date Range</option>
        </select>
        {dateRange === "custom" && (
          <>
            <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} style={{ width: "auto" }} />
            <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} style={{ width: "auto" }} />
            <button className="btn btn-primary" style={{ width: "auto" }} onClick={loadDashboard}>
              Apply
            </button>
          </>
        )}
      </div>

      {activeTab === "overview" && (
        <>
          {summary && (
            <div className="summary-grid-6">
              <div className="metric-card">
                <div className="metric-label">Total Student Queries</div>
                <div className="metric-val">{summary.total_queries}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Most Asked Domain</div>
                <div className="metric-val" style={{ fontSize: "1rem" }}>
                  {summary.most_asked_domain}
                </div>
                <div className="metric-sub">{summary.most_asked_domain_count} queries</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Top Keyword</div>
                <div className="metric-val" style={{ fontSize: "1rem" }}>
                  {summary.most_frequent_keyword}
                </div>
                <div className="metric-sub">{summary.most_frequent_keyword_count} occurrences</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Unanswered Queries</div>
                <div className="metric-val">{summary.unanswered_queries}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Low-Confidence Queries</div>
                <div className="metric-val">{summary.low_confidence_queries}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Queries Today</div>
                <div className="metric-val">{summary.queries_today}</div>
              </div>
            </div>
          )}

          {/* Domain-Wise Chart */}
          <div className="analytics-subcard">
            <div className="analytics-header">
              <strong>Domain-Wise Query Distribution (Click any domain to drill down)</strong>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  className={`tab-btn ${chartType === "bar" ? "active" : ""}`}
                  style={{ width: "auto", padding: "5px 12px" }}
                  onClick={() => setChartType("bar")}
                >
                  Bar Chart
                </button>
                <button
                  className={`tab-btn ${chartType === "doughnut" ? "active" : ""}`}
                  style={{ width: "auto", padding: "5px 12px" }}
                  onClick={() => setChartType("doughnut")}
                >
                  Doughnut Chart
                </button>
              </div>
            </div>

            {domains.every((d) => d.count === 0) ? (
              <div className="alert alert-info">No student queries recorded yet.</div>
            ) : (
              <div style={{ width: "100%", height: 280 }}>
                <ResponsiveContainer>
                  {chartType === "bar" ? (
                    <BarChart data={domains} margin={{ top: 10, right: 16, left: 0, bottom: 35 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                      <XAxis dataKey="domain" angle={-18} textAnchor="end" interval={0} tick={{ fontSize: 11, fill: "#0f172a" }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#0f172a" }} />
                      <Tooltip formatter={(val, _n, item) => [`${val} queries (${item.payload.percentage}%)`, item.payload.domain]} />
                      <Bar dataKey="count" cursor="pointer" onClick={(d) => d?.domain && loadDomainDetails(d.domain)}>
                        {domains.map((entry) => (
                          <Cell key={entry.domain} fill={DOMAIN_COLORS[entry.domain] || "#0284c7"} />
                        ))}
                      </Bar>
                    </BarChart>
                  ) : (
                    <PieChart>
                      <Pie
                        data={domains.filter((d) => d.count > 0)}
                        dataKey="count"
                        nameKey="domain"
                        cx="50%"
                        cy="50%"
                        innerRadius={55}
                        outerRadius={95}
                        paddingAngle={2}
                        cursor="pointer"
                        onClick={(d) => d?.domain && loadDomainDetails(d.domain)}
                      >
                        {domains
                          .filter((d) => d.count > 0)
                          .map((entry) => (
                            <Cell key={entry.domain} fill={DOMAIN_COLORS[entry.domain] || "#0284c7"} />
                          ))}
                      </Pie>
                      <Tooltip formatter={(val, name, item) => [`${val} queries (${item.payload.percentage}%)`, name]} />
                      <Legend />
                    </PieChart>
                  )}
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Clicked Domain Drill-Down */}
          {selectedDomain && (
            <div className="analytics-subcard" style={{ borderLeft: `5px solid ${DOMAIN_COLORS[selectedDomain] || "#0284c7"}` }}>
              <div className="analytics-header">
                <strong style={{ fontSize: "1rem", color: "#0c4a6e" }}>
                  {selectedDomain.toUpperCase()} — {domainQueries.total} Queries
                </strong>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <select value={domainSort} onChange={(e) => setDomainSort(e.target.value)} style={{ width: "auto" }}>
                    <option value="recent">Sort: Recent</option>
                    <option value="frequent">Sort: Most Frequent</option>
                    <option value="lowest_confidence">Sort: Lowest Confidence</option>
                  </select>
                  <button className="btn" style={{ width: "auto", padding: "5px 10px" }} onClick={() => setSelectedDomain(null)}>
                    ✕ Close
                  </button>
                </div>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 10 }}>
                {domainQueries.queries.map((q) => (
                  <div key={q.query_id} className="query-item">
                    <div style={{ fontWeight: 600 }}>
                      <HighlightedText text={q.original_query} keywords={q.keywords} />
                    </div>
                    <div className="badges" style={{ marginTop: 6 }}>
                      <span
                        className={`badge ${
                          q.answer_status === "Answered" ? "badge-ok" : q.answer_status === "Low Confidence" ? "badge-score" : "badge-warn"
                        }`}
                      >
                        {q.answer_status}
                      </span>
                      <span className="badge badge-muted">Confidence: {Number(q.confidence_score).toFixed(2)}</span>
                      <span className="badge badge-muted">Freq: {q.query_frequency}x</span>
                      <span className="badge badge-muted">{q.timestamp}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* User Activity Chart */}
          <div className="analytics-subcard">
            <strong>User Activity (Answered vs. Unanswered/Low-Confidence per User)</strong>
            {users.length === 0 ? (
              <div className="muted-note" style={{ marginTop: 8 }}>
                No user activity recorded yet.
              </div>
            ) : (
              <div style={{ width: "100%", height: 220 }}>
                <ResponsiveContainer>
                  <BarChart data={users}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                    <XAxis dataKey="display_name" tick={{ fontSize: 11, fill: "#0f172a" }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#0f172a" }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="answered" name="Answered" stackId="a" fill="#16a34a" />
                    <Bar dataKey="unanswered_or_low" name="Unanswered / Low Conf" stackId="a" fill="#eab308" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Keywords + Trends */}
          <div className="analytics-subcard">
            <div className="analytics-header">
              <strong>Top 10 Keywords by Domain (Click a keyword bar)</strong>
              <select value={kwDomainFilter} onChange={(e) => setKwDomainFilter(e.target.value)} style={{ width: "auto" }}>
                <option value="All">All Domains</option>
                {Object.keys(DOMAIN_COLORS).map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>
            {keywords.length > 0 && (
              <div style={{ width: "100%", height: 230 }}>
                <ResponsiveContainer>
                  <BarChart data={keywords} layout="vertical" margin={{ top: 5, right: 20, left: 40, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                    <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11, fill: "#0f172a" }} />
                    <YAxis type="category" dataKey="keyword" width={110} tick={{ fontSize: 11, fill: "#0f172a" }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#eab308" cursor="pointer" onClick={(d) => d?.keyword && loadKeywordDetails(d.keyword)} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
            {selectedKeyword && (
              <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid #bae6fd" }}>
                <div className="analytics-header">
                  <strong>
                    Questions matching "{selectedKeyword}" ({keywordQueries.total})
                  </strong>
                  <button className="btn" style={{ width: "auto", padding: "4px 10px" }} onClick={() => setSelectedKeyword(null)}>
                    ✕
                  </button>
                </div>
                {keywordQueries.queries.map((q) => (
                  <div key={q.query_id} className="query-item" style={{ marginTop: 6 }}>
                    <HighlightedText text={q.original_query} keywords={[selectedKeyword, ...(q.keywords || [])]} />
                    <div className="muted-note">
                      {q.domain} · {q.answer_status} ({Number(q.confidence_score).toFixed(2)}) · {q.timestamp}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="analytics-two-col">
            <div className="analytics-subcard">
              <strong>Daily Query Volume Trend</strong>
              {trends.daily.length > 0 && (
                <div style={{ width: "100%", height: 200 }}>
                  <ResponsiveContainer>
                    <AreaChart data={trends.daily}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                      <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#0f172a" }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: "#0f172a" }} />
                      <Tooltip />
                      <Area type="monotone" dataKey="total" name="Total" stroke="#0284c7" fill="#bae6fd" />
                      <Area type="monotone" dataKey="issues" name="Unanswered / Low" stroke="#eab308" fill="#fef08a" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
            <div className="analytics-subcard">
              <strong>Unanswered &amp; Low-Confidence by Domain</strong>
              {unanswered.length > 0 && (
                <div style={{ width: "100%", height: 200 }}>
                  <ResponsiveContainer>
                    <BarChart data={unanswered}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                      <XAxis dataKey="domain" tick={{ fontSize: 10, fill: "#0f172a" }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: "#0f172a" }} />
                      <Tooltip />
                      <Bar dataKey="unanswered" name="Unanswered" fill="#b45309" />
                      <Bar dataKey="low_confidence" name="Low Confidence" fill="#facc15" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>
        </>
      )}

      {activeTab === "eval" && evalMetrics && (
        <div>
          <div className="summary-grid-6">
            <div className="metric-card">
              <div className="metric-label">Answered Rate</div>
              <div className="metric-val">{evalMetrics.answered_rate}%</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Avg Confidence</div>
              <div className="metric-val">{evalMetrics.avg_confidence}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Avg Relevance</div>
              <div className="metric-val">{evalMetrics.avg_relevance}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Avg Faithfulness</div>
              <div className="metric-val">{(evalMetrics.avg_faithfulness * 100).toFixed(0)}%</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Avg Latency</div>
              <div className="metric-val">{evalMetrics.avg_latency_ms} ms</div>
              <div className="metric-sub">P95: {evalMetrics.p95_latency_ms} ms</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Manual Ratings</div>
              <div className="metric-sub">
                ✅ {evalMetrics.manual_counts.Correct} · ⚠️ {evalMetrics.manual_counts["Partially Correct"]} · ❌{" "}
                {evalMetrics.manual_counts.Incorrect}
              </div>
            </div>
          </div>

          <div className="actions-row" style={{ marginBottom: 14 }}>
            <button className="btn btn-primary" onClick={downloadEvalPdf}>
              ⬇️ Download PDF Evaluation Report
            </button>
            <button className="btn" onClick={downloadEvalCsv}>
              ⬇️ Download CSV Evaluation Report
            </button>
          </div>

          <form onSubmit={handleEvalTestQuery} className="analytics-subcard" style={{ marginBottom: 14 }}>
            <strong>Evaluate a Query (Live RAG Evaluation)</strong>
            <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
              <input
                type="text"
                placeholder="Enter any student query to run live RAG evaluation..."
                value={evalTestQuery}
                onChange={(e) => setEvalTestQuery(e.target.value)}
                style={{ marginTop: 0 }}
              />
              <button className="btn btn-primary" type="submit" style={{ width: "auto", whiteSpace: "nowrap" }} disabled={evalTestLoading}>
                {evalTestLoading ? "Evaluating..." : "▶️ Evaluate Query"}
              </button>
            </div>
            {evalTestMsg && <div className="alert alert-info" style={{ marginTop: 8 }}>{evalTestMsg}</div>}
          </form>

          <strong>Manual Answer Evaluation (Rate RAG Responses)</strong>
          {evalMetrics.queries.length === 0 ? (
            <div className="alert alert-info" style={{ marginTop: 8 }}>
              No query records available yet for this date filter. Submit a query above or in Chat Assistant to see live RAG evaluation metrics.
            </div>
          ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 8, maxHeight: 360, overflowY: "auto" }}>
            {evalMetrics.queries.map((q) => (
              <div key={q.query_id} className="query-item">
                <div style={{ fontWeight: 700 }}>{q.original_query}</div>
                <div className="muted-note" style={{ marginTop: 4 }}>
                  <b>Answer:</b> {q.generated_answer || "N/A"}
                </div>
                <div className="badges" style={{ marginTop: 6 }}>
                  <span className="badge badge-muted">{q.domain}</span>
                  <span className="badge badge-score">Conf: {Number(q.confidence_score).toFixed(2)}</span>
                  <span className="badge badge-muted">Rel: {Number(q.answer_relevance).toFixed(2)}</span>
                  <span className="badge badge-muted">{Number(q.latency_ms).toFixed(1)} ms</span>
                  {q.manual_eval && <span className="badge badge-ok">Rated: {q.manual_eval}</span>}
                </div>
                <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
                  {["Correct", "Partially Correct", "Incorrect"].map((label) => (
                    <button
                      key={label}
                      className={`tab-btn ${q.manual_eval === label ? "active" : ""}`}
                      onClick={() => handleRate(q.query_id, label)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
                  <input
                    type="text"
                    placeholder="Send linked reply to this user's portal..."
                    value={adminReplyDrafts[q.query_id] || ""}
                    onChange={(e) => setAdminReplyDrafts((prev) => ({ ...prev, [q.query_id]: e.target.value }))}
                    style={{ marginTop: 0 }}
                  />
                  <button
                    className="btn btn-primary"
                    style={{ width: "auto", whiteSpace: "nowrap" }}
                    disabled={sendingReplyId === q.query_id || !(adminReplyDrafts[q.query_id] || "").trim()}
                    onClick={() => sendAdminReply(q.query_id)}
                  >
                    {sendingReplyId === q.query_id ? "Sending..." : "Reply to User"}
                  </button>
                </div>
              </div>
            ))}
          </div>
          )}
        </div>
      )}

      {activeTab === "comms" && (
        <div>
          <p className="muted-note">
            Two-way linked communication threads between the <b>User Portal</b> and <b>Admin Portal</b>. Replies update both ends immediately.
          </p>
          {commThreads.length === 0 ? (
            <div className="alert alert-info">
              No User ↔ Admin communication threads yet. Students can message Admin from their User Portal Dashboard, or Admin can reply from RAG Evaluation.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {commThreads.map((t) => (
                <div key={t.query_id} className="query-item">
                  <div style={{ fontWeight: 700 }}>{t.original_query}</div>
                  <div className="badges" style={{ marginTop: 6 }}>
                    <span className="badge badge-ok">{t.domain}</span>
                    <span className="badge badge-muted">User: {t.display_name}</span>
                    <span className="badge badge-score">Conf: {Number(t.confidence_score).toFixed(2)}</span>
                    <span className="badge badge-muted">{t.answer_status}</span>
                    {t.needs_admin_reply && <span className="badge badge-warn">Needs Admin Reply</span>}
                    {t.kb_resolved && <span className="badge badge-ok">KB Resolved ✓</span>}
                  </div>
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
                    {t.messages.map((m) => (
                      <div key={m.comm_id} style={{ fontSize: "0.84rem" }}>
                        <span
                          className={`badge ${m.sender_role === "Staff / Admin" ? "badge-ok" : "badge-score"}`}
                          style={{ marginRight: 6 }}
                        >
                          {m.sender_role === "Staff / Admin" ? `Admin (${m.sender_name})` : `Student (${m.sender_name})`}
                        </span>
                        <span>{m.message}</span>
                        <span className="muted-note" style={{ marginLeft: 8, fontSize: "0.75rem" }}>
                          {m.timestamp}
                        </span>
                      </div>
                    ))}
                  </div>
                  <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
                    <input
                      type="text"
                      placeholder="Write a reply to update the User Portal..."
                      value={adminReplyDrafts[t.query_id] || ""}
                      onChange={(e) => setAdminReplyDrafts((prev) => ({ ...prev, [t.query_id]: e.target.value }))}
                      style={{ marginTop: 0 }}
                    />
                    <button
                      className="btn btn-primary"
                      style={{ width: "auto", whiteSpace: "nowrap" }}
                      disabled={sendingReplyId === t.query_id || !(adminReplyDrafts[t.query_id] || "").trim()}
                      onClick={() => sendAdminReply(t.query_id)}
                    >
                      {sendingReplyId === t.query_id ? "Sending..." : "Send Reply"}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {activeTab === "kb" && (
        <div>
          <p className="muted-note">
            Unanswered and incorrectly rated student queries waiting for verified answers in the knowledge base.
          </p>
          {resolveMsg && <div className="alert alert-info">{resolveMsg}</div>}

          {resolveTarget && (
            <form className="analytics-subcard" onSubmit={handleResolveKb} style={{ marginBottom: 12 }}>
              <strong>Add Verified FAQ Answer</strong>
              <label>Category</label>
              <select value={resolveCat} onChange={(e) => setResolveCat(e.target.value)}>
                {CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
              <label>Question</label>
              <input type="text" value={resolveQ} onChange={(e) => setResolveQ(e.target.value)} />
              <label>Verified Answer</label>
              <textarea rows={3} value={resolveA} onChange={(e) => setResolveA(e.target.value)} />
              <div className="actions-row" style={{ marginTop: 8 }}>
                <button className="btn btn-primary" type="submit">
                  Save to Knowledge Base
                </button>
                <button className="btn" type="button" onClick={() => setResolveTarget(null)}>
                  Cancel
                </button>
              </div>
            </form>
          )}

          {kbSuggestions.length === 0 ? (
            <div className="alert alert-ok">All unanswered and incorrect queries have been resolved!</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {kbSuggestions.map((s) => (
                <div key={s.query_id} className="query-item">
                  <div style={{ fontWeight: 700 }}>{s.original_query}</div>
                  <div className="badges" style={{ marginTop: 6 }}>
                    <span className="badge badge-warn">{s.answer_status}</span>
                    {s.manual_eval && <span className="badge badge-warn">Rated: {s.manual_eval}</span>}
                    <span className="badge badge-muted">Domain: {s.domain}</span>
                    <span className="badge badge-muted">Asked {s.frequency}x</span>
                  </div>
                  <button
                    className="btn btn-primary"
                    style={{ width: "auto", marginTop: 8 }}
                    onClick={() => {
                      setResolveTarget(s);
                      setResolveCat(CATEGORIES.includes(s.domain) ? s.domain : "General");
                      setResolveQ(s.original_query);
                      setResolveA("");
                    }}
                  >
                    ➕ Add Verified Answer
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}

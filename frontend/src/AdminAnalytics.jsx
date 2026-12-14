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

export default function AdminAnalytics({ apiUrl }) {
  const [dateRange, setDateRange] = useState("all");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [chartType, setChartType] = useState("bar");
  const [loading, setLoading] = useState(false);

  const [summary, setSummary] = useState(null);
  const [domains, setDomains] = useState([]);
  const [trends, setTrends] = useState({ daily: [], top_keywords: [] });
  const [unanswered, setUnanswered] = useState([]);

  const [selectedDomain, setSelectedDomain] = useState(null);
  const [domainSort, setDomainSort] = useState("recent");
  const [domainQueries, setDomainQueries] = useState({ total: 0, queries: [] });

  const [kwDomainFilter, setKwDomainFilter] = useState("All");
  const [keywords, setKeywords] = useState([]);
  const [selectedKeyword, setSelectedKeyword] = useState(null);
  const [keywordQueries, setKeywordQueries] = useState({ total: 0, queries: [] });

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
      const [sRes, dRes, tRes, uRes, kRes] = await Promise.all([
        fetch(apiUrl(`/api/admin/analytics/summary?${qs}`)),
        fetch(apiUrl(`/api/admin/analytics/domains?${qs}`)),
        fetch(apiUrl(`/api/admin/analytics/trends?${qs}`)),
        fetch(apiUrl(`/api/admin/analytics/unanswered?${qs}`)),
        fetch(apiUrl(`/api/admin/analytics/keywords?${buildQueryParams({ domain: kwDomainFilter, limit: 10 })}`)),
      ]);
      if (sRes.ok) setSummary(await sRes.json());
      if (dRes.ok) setDomains((await dRes.json()).domains || []);
      if (tRes.ok) setTrends(await tRes.json());
      if (uRes.ok) setUnanswered((await uRes.json()).domains || []);
      if (kRes.ok) setKeywords((await kRes.json()).keywords || []);
    } finally {
      setLoading(false);
    }
  }

  async function loadDomainDetails(dom, sort = domainSort) {
    setSelectedDomain(dom);
    const qs = buildQueryParams({ sort, page: 1, page_size: 50 });
    const res = await fetch(apiUrl(`/api/admin/analytics/domain/${encodeURIComponent(dom)}?${qs}`));
    if (res.ok) setDomainQueries(await res.json());
  }

  async function loadKeywordDetails(kw) {
    setSelectedKeyword(kw);
    const qs = buildQueryParams();
    const res = await fetch(apiUrl(`/api/admin/analytics/keyword/${encodeURIComponent(kw)}?${qs}`));
    if (res.ok) setKeywordQueries(await res.json());
  }

  useEffect(() => {
    loadDashboard();
  }, [dateRange, kwDomainFilter]);

  useEffect(() => {
    if (selectedDomain) loadDomainDetails(selectedDomain, domainSort);
  }, [domainSort]);

  return (
    <section className="card" style={{ marginBottom: 20 }}>
      <div className="analytics-header">
        <div>
          <h3 style={{ margin: 0, color: "#0c4a6e" }}>📈 Interactive Domain-Wise Query Analytics</h3>
          <p className="muted-note" style={{ margin: "4px 0 0" }}>
            Click any domain bar/slice to inspect student queries &amp; highlighted keywords, or click any keyword to
            filter matching questions.
          </p>
        </div>
        <button className="btn" style={{ width: "auto" }} onClick={loadDashboard} disabled={loading}>
          {loading ? "Refreshing..." : "🔄 Refresh"}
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
            <input
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              style={{ width: "auto" }}
            />
            <input
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              style={{ width: "auto" }}
            />
            <button className="btn btn-primary" style={{ width: "auto" }} onClick={loadDashboard}>
              Apply
            </button>
          </>
        )}
      </div>

      {/* 6 Summary Cards */}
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

      {/* Domain-Wise Chart + Switcher */}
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
          <div className="alert alert-info">No student queries recorded in this date range yet. Ask a question in chat to populate analytics!</div>
        ) : (
          <div style={{ width: "100%", height: 300 }}>
            <ResponsiveContainer>
              {chartType === "bar" ? (
                <BarChart data={domains} margin={{ top: 10, right: 16, left: 0, bottom: 35 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                  <XAxis dataKey="domain" angle={-18} textAnchor="end" interval={0} tick={{ fontSize: 11, fill: "#0f172a" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#0f172a" }} />
                  <Tooltip
                    formatter={(val, _name, item) => [`${val} queries (${item.payload.percentage}%)`, item.payload.domain]}
                  />
                  <Bar
                    dataKey="count"
                    cursor="pointer"
                    onClick={(data) => data?.domain && loadDomainDetails(data.domain)}
                  >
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
                    onClick={(data) => data?.domain && loadDomainDetails(data.domain)}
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

      {/* Clicked Domain Drill-Down Panel */}
      {selectedDomain && (
        <div className="analytics-subcard" style={{ borderLeft: `5px solid ${DOMAIN_COLORS[selectedDomain] || "#0284c7"}` }}>
          <div className="analytics-header">
            <div>
              <strong style={{ fontSize: "1rem", color: "#0c4a6e" }}>
                {selectedDomain.toUpperCase()} — {domainQueries.total} Queries
              </strong>
            </div>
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

          {domainQueries.queries.length === 0 ? (
            <div className="muted-note">No queries recorded for {selectedDomain} in this period.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 10 }}>
              {domainQueries.queries.map((q) => (
                <div key={q.query_id} className="query-item">
                  <div style={{ fontWeight: 600 }}>
                    <HighlightedText text={q.original_query} keywords={q.keywords} />
                  </div>
                  <div className="badges" style={{ marginTop: 6 }}>
                    <span
                      className={`badge ${
                        q.answer_status === "Answered"
                          ? "badge-ok"
                          : q.answer_status === "Low Confidence"
                          ? "badge-score"
                          : "badge-warn"
                      }`}
                    >
                      {q.answer_status}
                    </span>
                    <span className="badge badge-muted">Confidence: {Number(q.confidence_score).toFixed(2)}</span>
                    <span className="badge badge-muted">Freq: {q.query_frequency}x</span>
                    <span className="badge badge-muted">{q.timestamp}</span>
                  </div>
                  {q.keywords?.length > 0 && (
                    <div className="muted-note" style={{ marginTop: 4 }}>
                      Keywords: <b>{q.keywords.join(", ")}</b>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Domain-Wise Keyword Frequency Analysis */}
      <div className="analytics-subcard">
        <div className="analytics-header">
          <strong>Top 10 Keywords by Domain (Click a keyword bar to view matching queries)</strong>
          <select value={kwDomainFilter} onChange={(e) => setKwDomainFilter(e.target.value)} style={{ width: "auto" }}>
            <option value="All">All Domains</option>
            {Object.keys(DOMAIN_COLORS).map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </div>

        {keywords.length === 0 ? (
          <div className="muted-note">No keywords extracted yet.</div>
        ) : (
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer>
              <BarChart data={keywords} layout="vertical" margin={{ top: 5, right: 20, left: 40, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11, fill: "#0f172a" }} />
                <YAxis type="category" dataKey="keyword" width={110} tick={{ fontSize: 11, fill: "#0f172a" }} />
                <Tooltip />
                <Bar
                  dataKey="count"
                  fill="#eab308"
                  cursor="pointer"
                  onClick={(data) => data?.keyword && loadKeywordDetails(data.keyword)}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {selectedKeyword && (
          <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid #bae6fd" }}>
            <div className="analytics-header">
              <strong>
                Questions matching keyword: "{selectedKeyword}" ({keywordQueries.total})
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

      {/* Trends & Unanswered Analysis */}
      <div className="analytics-two-col">
        <div className="analytics-subcard">
          <strong>Daily Query Volume Trend</strong>
          {trends.daily.length === 0 ? (
            <div className="muted-note" style={{ marginTop: 8 }}>
              No trend data yet.
            </div>
          ) : (
            <div style={{ width: "100%", height: 210 }}>
              <ResponsiveContainer>
                <AreaChart data={trends.daily}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                  <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#0f172a" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: "#0f172a" }} />
                  <Tooltip />
                  <Area type="monotone" dataKey="total" name="Total Queries" stroke="#0284c7" fill="#bae6fd" />
                  <Area type="monotone" dataKey="issues" name="Low-Conf / Unanswered" stroke="#eab308" fill="#fef08a" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="analytics-subcard">
          <strong>Unanswered &amp; Low-Confidence by Domain</strong>
          {unanswered.length === 0 ? (
            <div className="muted-note" style={{ marginTop: 8 }}>
              No unanswered or low-confidence queries recorded.
            </div>
          ) : (
            <div style={{ width: "100%", height: 210 }}>
              <ResponsiveContainer>
                <BarChart data={unanswered}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#bae6fd" />
                  <XAxis dataKey="domain" tick={{ fontSize: 10, fill: "#0f172a" }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: "#0f172a" }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="unanswered" name="Unanswered" fill="#b45309" />
                  <Bar dataKey="low_confidence" name="Low Confidence" fill="#facc15" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

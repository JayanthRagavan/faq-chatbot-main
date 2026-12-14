"""
Persistent Domain-Wise Query Analytics & NLP Keyword Extraction store (SQLite).

Tracks every student query across the 8 required college helpdesk domains:
  1. Admissions
  2. Academics
  3. Placements
  4. Scholarships
  5. Examinations
  6. Campus Facilities
  7. Fees and Payments
  8. Other / Unsupported Queries
"""

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta
from typing import Any

from chatbot.preprocess import SYNONYMS, preprocess

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ANALYTICS_DB = os.path.join(_BASE_DIR, "logs", "query_analytics.db")

DOMAINS = [
    "Admissions",
    "Academics",
    "Placements",
    "Scholarships",
    "Examinations",
    "Campus Facilities",
    "Fees and Payments",
    "Other / Unsupported Queries",
]

_FEES_TERMS = {
    "fee", "fees", "tuition", "payment", "pay", "refund", "installment",
    "dues", "receipt", "upi", "challan", "cost", "charges",
}

_DOMAIN_FALLBACK_TERMS = {
    "Fees and Payments": _FEES_TERMS,
    "Admissions": {"admission", "apply", "application", "entrance", "eligibility", "document", "visa", "transfer", "quota", "seat"},
    "Academics": {"program", "course", "degree", "attendance", "credit", "curriculum", "syllabus", "semester", "branch", "project"},
    "Placements": {"placement", "company", "recruit", "internship", "salary", "package", "interview", "career", "job"},
    "Scholarships": {"scholarship", "bursary", "grant", "stipend", "merit", "financial", "aid"},
    "Examinations": {"examination", "exam", "hall", "ticket", "result", "revaluation", "mark", "gpa", "calculator", "supplementary"},
    "Campus Facilities": {"housing", "hostel", "library", "cafeteria", "wifi", "gym", "medical", "campus", "bus", "lab"},
}


def classify_domain(question: str, category: str | None, confident: bool) -> str:
    """Map a query + RAG result into one of the 8 canonical analytics domains."""
    tokens = set(preprocess(question).split())
    raw_words = set(re.findall(r"[a-z]+", (question or "").lower()))

    # Fees and Payments is tracked as its own domain even if matched to Admissions/Other
    if tokens & _FEES_TERMS or raw_words & _FEES_TERMS:
        return "Fees and Payments"

    if confident and category in DOMAINS:
        return category

    # Semantic/lexical fallback classification before marking Unsupported
    best_domain = None
    best_hits = 0
    for dom, terms in _DOMAIN_FALLBACK_TERMS.items():
        hits = len(tokens & terms) + len(raw_words & terms)
        if hits > best_hits:
            best_hits = hits
            best_domain = dom

    if not confident:
        return "Other / Unsupported Queries"
    return best_domain if best_hits > 0 else "Other / Unsupported Queries"


def extract_keywords(question: str, domain: str | None = None, max_keywords: int = 6) -> list[str]:
    """
    Extract normalized, human-readable domain keywords and meaningful bigrams
    from *question* using the NLP preprocessing pipeline.
    """
    raw_alpha = re.findall(r"[A-Za-z]+", question or "")
    norm_tokens = preprocess(question).split()
    if not norm_tokens:
        return []

    # Map canonical stems back to cleaner display forms when available in the original query
    keywords: list[str] = []
    seen: set[str] = set()

    # Check domain-specific 2-word phrases first (e.g., "campus placements", "average package")
    lowered = " ".join(w.lower() for w in raw_alpha)
    for phrase in (
        "campus placements", "campus recruitment", "average package", "salary package",
        "eligibility criteria", "tuition fees", "application fee", "hall ticket",
        "admit card", "student accommodation", "medical centre", "entrance exam",
    ):
        if phrase in lowered:
            title_phrase = phrase.title()
            keywords.append(title_phrase)
            seen.add(phrase)
            for part in phrase.split():
                seen.add(SYNONYMS.get(part, part))

    for tok in norm_tokens:
        if len(tok) < 3 or tok in seen:
            continue
        seen.add(tok)
        keywords.append(tok.title())
        if len(keywords) >= max_keywords:
            break

    return keywords[:max_keywords]


def determine_status(confident: bool, score: float, threshold: float) -> str:
    """Classify answer status as Answered, Low Confidence, or Unanswered."""
    if not confident:
        return "Unanswered"
    if score >= threshold + 0.10:
        return "Answered"
    return "Low Confidence"


class AnalyticsStore:
    """Thread-safe SQLite store for domain-wise query analytics."""

    def __init__(self, db_path: str = DEFAULT_ANALYTICS_DB):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS query_analytics (
                    query_id TEXT PRIMARY KEY,
                    original_query TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    answer_status TEXT NOT NULL,
                    session_id TEXT DEFAULT '',
                    request_id TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_qa_domain ON query_analytics(domain);
                CREATE INDEX IF NOT EXISTS idx_qa_timestamp ON query_analytics(timestamp);
                CREATE INDEX IF NOT EXISTS idx_qa_status ON query_analytics(answer_status);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_qa_req ON query_analytics(request_id) WHERE request_id != '';

                CREATE TABLE IF NOT EXISTS query_keywords (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    keyword TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(query_id) REFERENCES query_analytics(query_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_qk_domain_kw ON query_keywords(domain, keyword);
                CREATE INDEX IF NOT EXISTS idx_qk_kw ON query_keywords(keyword);
                CREATE INDEX IF NOT EXISTS idx_qk_ts ON query_keywords(timestamp);
                """
            )

    def record_query(
        self,
        question: str,
        result: dict[str, Any],
        threshold: float = 0.45,
        session_id: str = "",
        request_id: str = "",
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Persist one query record and its extracted keywords (deduplicated by request_id)."""
        question = (question or "").strip()
        if not question:
            return {}
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        score = float(result.get("score", 0.0) or 0.0)
        confident = bool(result.get("confident", False))
        domain = classify_domain(question, result.get("category"), confident)
        keywords = extract_keywords(question, domain)
        status = determine_status(confident, score, threshold)
        query_id = str(uuid.uuid4())
        norm_q = preprocess(question) or question.lower()

        with self._connect() as conn:
            if request_id:
                existing = conn.execute(
                    "SELECT query_id FROM query_analytics WHERE request_id = ?", (request_id,)
                ).fetchone()
                if existing:
                    return {"query_id": existing["query_id"], "duplicate": True}

            conn.execute(
                """
                INSERT INTO query_analytics
                (query_id, original_query, normalized_query, domain, keywords_json, timestamp, confidence_score, answer_status, session_id, request_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    question,
                    norm_q,
                    domain,
                    json.dumps(keywords),
                    ts,
                    round(score, 4),
                    status,
                    session_id or "",
                    request_id or "",
                ),
            )
            for kw in keywords:
                conn.execute(
                    "INSERT INTO query_keywords (query_id, domain, keyword, timestamp) VALUES (?, ?, ?, ?)",
                    (query_id, domain, kw, ts),
                )
        return {
            "query_id": query_id,
            "domain": domain,
            "keywords": keywords,
            "answer_status": status,
            "confidence_score": round(score, 4),
            "timestamp": ts,
        }

    @staticmethod
    def _date_clause(
        date_range: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        col: str = "timestamp",
    ) -> tuple[str, list[Any]]:
        now = datetime.now()
        dr = (date_range or "all").lower()
        if dr == "today":
            start = now.strftime("%Y-%m-%d 00:00:00")
            return f"{col} >= ?", [start]
        if dr in {"7d", "last_7_days"}:
            start = (now - timedelta(days=7)).strftime("%Y-%m-%d 00:00:00")
            return f"{col} >= ?", [start]
        if dr in {"30d", "last_30_days"}:
            start = (now - timedelta(days=30)).strftime("%Y-%m-%d 00:00:00")
            return f"{col} >= ?", [start]
        if dr == "custom" and start_date and end_date:
            return f"{col} >= ? AND {col} <= ?", [f"{start_date.strip()} 00:00:00", f"{end_date.strip()} 23:59:59"]
        return "1=1", []

    def get_summary(self, date_range: str = "all", start_date: str | None = None, end_date: str | None = None) -> dict[str, Any]:
        where, params = self._date_clause(date_range, start_date, end_date)
        today_prefix = datetime.now().strftime("%Y-%m-%d") + "%"
        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) AS c FROM query_analytics WHERE {where}", params).fetchone()["c"]
            today_count = conn.execute(
                "SELECT COUNT(*) AS c FROM query_analytics WHERE timestamp LIKE ?", (today_prefix,)
            ).fetchone()["c"]
            unanswered = conn.execute(
                f"SELECT COUNT(*) AS c FROM query_analytics WHERE {where} AND answer_status = 'Unanswered'", params
            ).fetchone()["c"]
            low_conf = conn.execute(
                f"SELECT COUNT(*) AS c FROM query_analytics WHERE {where} AND answer_status = 'Low Confidence'", params
            ).fetchone()["c"]
            top_dom = conn.execute(
                f"SELECT domain, COUNT(*) AS c FROM query_analytics WHERE {where} GROUP BY domain ORDER BY c DESC LIMIT 1",
                params,
            ).fetchone()
            top_kw = conn.execute(
                f"SELECT keyword, COUNT(*) AS c FROM query_keywords WHERE {where} GROUP BY keyword ORDER BY c DESC LIMIT 1",
                params,
            ).fetchone()

        return {
            "total_queries": int(total),
            "most_asked_domain": top_dom["domain"] if top_dom else "N/A",
            "most_asked_domain_count": int(top_dom["c"]) if top_dom else 0,
            "most_frequent_keyword": top_kw["keyword"] if top_kw else "N/A",
            "most_frequent_keyword_count": int(top_kw["c"]) if top_kw else 0,
            "unanswered_queries": int(unanswered),
            "low_confidence_queries": int(low_conf),
            "queries_today": int(today_count),
        }

    def get_domains(self, date_range: str = "all", start_date: str | None = None, end_date: str | None = None) -> list[dict[str, Any]]:
        where, params = self._date_clause(date_range, start_date, end_date)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT domain, COUNT(*) AS count FROM query_analytics WHERE {where} GROUP BY domain",
                params,
            ).fetchall()
        counts = {r["domain"]: int(r["count"]) for r in rows}
        total = sum(counts.values()) or 1
        return [
            {
                "domain": d,
                "count": counts.get(d, 0),
                "percentage": round(100.0 * counts.get(d, 0) / total, 1) if sum(counts.values()) > 0 else 0.0,
            }
            for d in DOMAINS
        ]

    def get_domain_queries(
        self,
        domain: str,
        sort_by: str = "recent",
        page: int = 1,
        page_size: int = 25,
        date_range: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        where, params = self._date_clause(date_range, start_date, end_date)
        order = "qa.timestamp DESC"
        if sort_by == "lowest_confidence":
            order = "qa.confidence_score ASC, qa.timestamp DESC"
        elif sort_by == "frequent":
            order = "query_frequency DESC, qa.timestamp DESC"

        offset = max(0, (page - 1) * page_size)
        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) AS c FROM query_analytics WHERE {where} AND domain = ?",
                [*params, domain],
            ).fetchone()["c"]
            rows = conn.execute(
                f"""
                SELECT qa.*,
                       (SELECT COUNT(*) FROM query_analytics q2 WHERE q2.normalized_query = qa.normalized_query) AS query_frequency
                FROM query_analytics qa
                WHERE {where.replace('timestamp', 'qa.timestamp')} AND qa.domain = ?
                ORDER BY {order}
                LIMIT ? OFFSET ?
                """,
                [*params, domain, page_size, offset],
            ).fetchall()

        items = [
            {
                "query_id": r["query_id"],
                "original_query": r["original_query"],
                "domain": r["domain"],
                "keywords": json.loads(r["keywords_json"]),
                "timestamp": r["timestamp"],
                "confidence_score": r["confidence_score"],
                "answer_status": r["answer_status"],
                "query_frequency": int(r["query_frequency"]),
            }
            for r in rows
        ]
        return {"domain": domain, "total": int(total), "page": page, "page_size": page_size, "queries": items}

    def get_keywords(
        self,
        domain: str | None = None,
        date_range: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        where, params = self._date_clause(date_range, start_date, end_date)
        if domain and domain != "All":
            where += " AND domain = ?"
            params.append(domain)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT keyword, COUNT(*) AS count FROM query_keywords WHERE {where} GROUP BY keyword ORDER BY count DESC LIMIT ?",
                [*params, limit],
            ).fetchall()
        return [{"keyword": r["keyword"], "count": int(r["count"])} for r in rows]

    def get_keyword_queries(
        self,
        keyword: str,
        date_range: str = "all",
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        where, params = self._date_clause(date_range, start_date, end_date, col="qa.timestamp")
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT qa.*
                FROM query_analytics qa
                JOIN query_keywords qk ON qa.query_id = qk.query_id
                WHERE {where} AND LOWER(qk.keyword) = LOWER(?)
                ORDER BY qa.timestamp DESC
                LIMIT ?
                """,
                [*params, keyword, limit],
            ).fetchall()
        return {
            "keyword": keyword,
            "total": len(rows),
            "queries": [
                {
                    "query_id": r["query_id"],
                    "original_query": r["original_query"],
                    "domain": r["domain"],
                    "keywords": json.loads(r["keywords_json"]),
                    "timestamp": r["timestamp"],
                    "confidence_score": r["confidence_score"],
                    "answer_status": r["answer_status"],
                }
                for r in rows
            ],
        }

    def get_trends(self, date_range: str = "all", start_date: str | None = None, end_date: str | None = None) -> dict[str, Any]:
        where, params = self._date_clause(date_range, start_date, end_date)
        with self._connect() as conn:
            daily_rows = conn.execute(
                f"""
                SELECT substr(timestamp, 1, 10) AS day, COUNT(*) AS total,
                       SUM(CASE WHEN answer_status != 'Answered' THEN 1 ELSE 0 END) AS issues
                FROM query_analytics
                WHERE {where}
                GROUP BY day
                ORDER BY day ASC
                """,
                params,
            ).fetchall()
            kw_rows = conn.execute(
                f"""
                SELECT keyword, COUNT(*) AS count
                FROM query_keywords
                WHERE {where}
                GROUP BY keyword
                ORDER BY count DESC
                LIMIT 8
                """,
                params,
            ).fetchall()
        return {
            "daily": [{"date": r["day"], "total": int(r["total"]), "issues": int(r["issues"])} for r in daily_rows],
            "top_keywords": [{"keyword": r["keyword"], "count": int(r["count"])} for r in kw_rows],
        }

    def get_unanswered_by_domain(self, date_range: str = "all", start_date: str | None = None, end_date: str | None = None) -> list[dict[str, Any]]:
        where, params = self._date_clause(date_range, start_date, end_date)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT domain,
                       SUM(CASE WHEN answer_status = 'Unanswered' THEN 1 ELSE 0 END) AS unanswered,
                       SUM(CASE WHEN answer_status = 'Low Confidence' THEN 1 ELSE 0 END) AS low_confidence
                FROM query_analytics
                WHERE {where}
                GROUP BY domain
                ORDER BY (unanswered + low_confidence) DESC
                """,
                params,
            ).fetchall()
        return [
            {"domain": r["domain"], "unanswered": int(r["unanswered"]), "low_confidence": int(r["low_confidence"])}
            for r in rows
            if (r["unanswered"] + r["low_confidence"]) > 0
        ]

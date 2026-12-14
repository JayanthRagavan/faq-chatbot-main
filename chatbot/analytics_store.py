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

import hashlib
import json
import os
import re
import secrets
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
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );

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
                    request_id TEXT DEFAULT '',
                    user_id TEXT DEFAULT 'guest',
                    generated_answer TEXT DEFAULT '',
                    latency_ms REAL DEFAULT 0.0,
                    answer_relevance REAL DEFAULT 0.0,
                    faithfulness REAL DEFAULT 1.0,
                    manual_eval TEXT DEFAULT '',
                    eval_notes TEXT DEFAULT '',
                    kb_resolved INTEGER DEFAULT 0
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

                CREATE TABLE IF NOT EXISTS query_communications (
                    comm_id TEXT PRIMARY KEY,
                    query_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    sender_role TEXT NOT NULL,
                    sender_name TEXT NOT NULL,
                    message TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(query_id) REFERENCES query_analytics(query_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_qc_query ON query_communications(query_id);
                CREATE INDEX IF NOT EXISTS idx_qc_user ON query_communications(user_id);
                """
            )
            # Safe migrations for pre-existing DBs
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(query_analytics)").fetchall()}
            migrations = {
                "user_id": "TEXT DEFAULT 'guest'",
                "generated_answer": "TEXT DEFAULT ''",
                "latency_ms": "REAL DEFAULT 0.0",
                "answer_relevance": "REAL DEFAULT 0.0",
                "faithfulness": "REAL DEFAULT 1.0",
                "manual_eval": "TEXT DEFAULT ''",
                "eval_notes": "TEXT DEFAULT ''",
                "kb_resolved": "INTEGER DEFAULT 0",
            }
            for col, ddl in migrations.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE query_analytics ADD COLUMN {col} {ddl}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_qa_user ON query_analytics(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_qa_eval ON query_analytics(manual_eval)")

            # Ensure default Staff / Admin account exists
            if not conn.execute("SELECT 1 FROM users WHERE username = 'admin'").fetchone():
                self._create_user_conn(conn, "admin", "Administrator", "Staff / Admin", "admin123")

    @staticmethod
    def _hash_password(password: str, salt: str | None = None) -> str:
        salt = salt or secrets.token_hex(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
        return f"{salt}${digest}"

    @classmethod
    def _verify_password(cls, password: str, stored_hash: str) -> bool:
        if "$" not in stored_hash:
            return False
        salt, _ = stored_hash.split("$", 1)
        return secrets.compare_digest(cls._hash_password(password, salt), stored_hash)

    def _create_user_conn(self, conn: sqlite3.Connection, username: str, display_name: str, role: str, password: str) -> dict[str, str]:
        uid = f"usr-{uuid.uuid4().hex[:10]}"
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "INSERT INTO users (user_id, username, display_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (uid, username.strip().lower(), display_name.strip(), role, self._hash_password(password), now),
        )
        return {"user_id": uid, "username": username.strip().lower(), "display_name": display_name.strip(), "role": role}

    def register_user(self, username: str, password: str, display_name: str = "", role: str = "Student") -> dict[str, Any]:
        username = (username or "").strip().lower()
        display_name = (display_name or username).strip()
        if not username or not password:
            raise ValueError("Username and password are required.")
        if role not in {"Student", "Staff / Admin"}:
            raise ValueError("Invalid role.")
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                raise ValueError("Username already exists. Please sign in.")
            user = self._create_user_conn(conn, username, display_name, role, password)
            token = secrets.token_urlsafe(32)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("INSERT INTO sessions (token, user_id, role, created_at) VALUES (?, ?, ?, ?)", (token, user["user_id"], role, now))
            return {**user, "token": token}

    def login_user(self, username: str, password: str) -> dict[str, Any]:
        username = (username or "").strip().lower()
        if not username or not password:
            raise ValueError("Username and password are required.")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if not row or not self._verify_password(password, row["password_hash"]):
                raise ValueError("Invalid username or password.")
            token = secrets.token_urlsafe(32)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("INSERT INTO sessions (token, user_id, role, created_at) VALUES (?, ?, ?, ?)", (token, row["user_id"], row["role"], now))
            return {
                "user_id": row["user_id"],
                "username": row["username"],
                "display_name": row["display_name"],
                "role": row["role"],
                "token": token,
            }

    def create_guest_session(self, display_name: str = "Guest Student") -> dict[str, Any]:
        uid = f"guest-{uuid.uuid4().hex[:8]}"
        token = secrets.token_urlsafe(32)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO users (user_id, username, display_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (uid, uid, display_name, "Student", "", now),
            )
            conn.execute("INSERT INTO sessions (token, user_id, role, created_at) VALUES (?, ?, ?, ?)", (token, uid, "Student", now))
        return {"user_id": uid, "username": uid, "display_name": display_name, "role": "Student", "token": token}

    def get_session(self, token: str) -> dict[str, Any] | None:
        token = (token or "").strip()
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.token, s.user_id, s.role, u.username, u.display_name
                FROM sessions s JOIN users u ON s.user_id = u.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
        return dict(row) if row else None

    def record_query(
        self,
        question: str,
        result: dict[str, Any],
        threshold: float = 0.45,
        session_id: str = "",
        request_id: str = "",
        timestamp: str | None = None,
        user_id: str = "guest",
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
        gen_answer = str(result.get("answer") or "")
        latency_ms = float(result.get("timings_ms", {}).get("total", result.get("latency_ms", 0.0)) or 0.0)
        q_toks = set(preprocess(question).split())
        a_toks = set(preprocess(gen_answer).split())
        relevance = round(len(q_toks & a_toks) / max(len(q_toks), 1), 4) if confident else 0.0
        faithfulness = 1.0 if confident else 0.0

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
                (query_id, original_query, normalized_query, domain, keywords_json, timestamp, confidence_score,
                 answer_status, session_id, request_id, user_id, generated_answer, latency_ms, answer_relevance, faithfulness)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    user_id or "guest",
                    gen_answer,
                    round(latency_ms, 2),
                    relevance,
                    faithfulness,
                ),
            )
            for kw in keywords:
                conn.execute(
                    "INSERT INTO query_keywords (query_id, domain, keyword, timestamp) VALUES (?, ?, ?, ?)",
                    (query_id, domain, kw, ts),
                )
        return {
            "query_id": query_id,
            "user_id": user_id or "guest",
            "domain": domain,
            "keywords": keywords,
            "answer_status": status,
            "confidence_score": round(score, 4),
            "latency_ms": round(latency_ms, 2),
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

    # -- User-Wise Analytics (Student Portal) --------------------------------

    def get_user_analytics(self, user_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_analytics WHERE user_id = ? ORDER BY timestamp DESC",
                (user_id,),
            ).fetchall()
            kw_rows = conn.execute(
                """
                SELECT qk.keyword, COUNT(*) AS count
                FROM query_keywords qk
                JOIN query_analytics qa ON qk.query_id = qa.query_id
                WHERE qa.user_id = ?
                GROUP BY qk.keyword
                ORDER BY count DESC
                LIMIT 10
                """,
                (user_id,),
            ).fetchall()
            comm_rows = conn.execute(
                """
                SELECT comm_id, query_id, user_id, sender_role, sender_name, message, timestamp
                FROM query_communications
                WHERE user_id = ?
                ORDER BY timestamp ASC
                """,
                (user_id,),
            ).fetchall()

        comms_by_qid: dict[str, list[dict[str, Any]]] = {}
        admin_replies_count = 0
        for c in comm_rows:
            entry = {
                "comm_id": c["comm_id"],
                "query_id": c["query_id"],
                "sender_role": c["sender_role"],
                "sender_name": c["sender_name"],
                "message": c["message"],
                "timestamp": c["timestamp"],
            }
            comms_by_qid.setdefault(c["query_id"], []).append(entry)
            if c["sender_role"] == "Staff / Admin":
                admin_replies_count += 1

        dom_counts: dict[str, int] = {}
        unanswered = []
        history = []
        answered_count = 0
        low_conf_count = 0
        for r in rows:
            dom_counts[r["domain"]] = dom_counts.get(r["domain"], 0) + 1
            if r["answer_status"] == "Answered":
                answered_count += 1
            elif r["answer_status"] == "Low Confidence":
                low_conf_count += 1
            item = {
                "query_id": r["query_id"],
                "original_query": r["original_query"],
                "generated_answer": r["generated_answer"],
                "domain": r["domain"],
                "keywords": json.loads(r["keywords_json"]),
                "timestamp": r["timestamp"],
                "confidence_score": r["confidence_score"],
                "answer_status": r["answer_status"],
                "latency_ms": r["latency_ms"],
                "answer_relevance": r["answer_relevance"],
                "faithfulness": r["faithfulness"],
                "manual_eval": r["manual_eval"] or "",
                "eval_notes": r["eval_notes"] or "",
                "kb_resolved": bool(r["kb_resolved"]),
                "communications": comms_by_qid.get(r["query_id"], []),
            }
            history.append(item)
            if r["answer_status"] != "Answered":
                unanswered.append(item)

        total = len(history)
        top_domains = [
            {"domain": d, "count": c}
            for d, c in sorted(dom_counts.items(), key=lambda x: x[1], reverse=True)
        ]
        domain_breakdown = [
            {
                "domain": d,
                "count": dom_counts.get(d, 0),
                "percentage": round(100.0 * dom_counts.get(d, 0) / total, 1) if total > 0 else 0.0,
            }
            for d in DOMAINS
        ]
        return {
            "user_id": user_id,
            "total_queries": total,
            "answered_count": answered_count,
            "low_confidence_count": low_conf_count,
            "unanswered_count": len(unanswered),
            "answered_rate": round(100.0 * answered_count / total, 1) if total > 0 else 0.0,
            "avg_confidence": round(sum(float(r["confidence_score"] or 0.0) for r in rows) / total, 3) if total else 0.0,
            "avg_relevance": round(sum(float(r["answer_relevance"] or 0.0) for r in rows) / total, 3) if total else 0.0,
            "avg_faithfulness": round(sum(float(r["faithfulness"] or 0.0) for r in rows) / total, 3) if total else 0.0,
            "avg_latency_ms": round(sum(float(r["latency_ms"] or 0.0) for r in rows) / total, 2) if total else 0.0,
            "admin_replies_count": admin_replies_count,
            "top_domains": top_domains,
            "domain_breakdown": domain_breakdown,
            "top_keywords": [{"keyword": r["keyword"], "count": int(r["count"])} for r in kw_rows],
            "unanswered_queries": unanswered,
            "history": history[:100],
        }

    # -- Admin User Activity & RAG Evaluation --------------------------------

    def get_user_activity(self, date_range: str = "all", start_date: str | None = None, end_date: str | None = None) -> list[dict[str, Any]]:
        where, params = self._date_clause(date_range, start_date, end_date, col="qa.timestamp")
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT qa.user_id,
                       COALESCE(u.display_name, qa.user_id) AS display_name,
                       COALESCE(u.role, 'Student') AS role,
                       COUNT(*) AS total_queries,
                       SUM(CASE WHEN qa.answer_status = 'Answered' THEN 1 ELSE 0 END) AS answered,
                       SUM(CASE WHEN qa.answer_status != 'Answered' THEN 1 ELSE 0 END) AS unanswered_or_low,
                       AVG(qa.confidence_score) AS avg_confidence,
                       AVG(qa.latency_ms) AS avg_latency_ms,
                       MAX(qa.timestamp) AS last_active
                FROM query_analytics qa
                LEFT JOIN users u ON qa.user_id = u.user_id
                WHERE {where}
                GROUP BY qa.user_id
                ORDER BY total_queries DESC
                """,
                params,
            ).fetchall()
        return [
            {
                "user_id": r["user_id"],
                "display_name": r["display_name"],
                "role": r["role"],
                "total_queries": int(r["total_queries"]),
                "answered": int(r["answered"]),
                "unanswered_or_low": int(r["unanswered_or_low"]),
                "avg_confidence": round(float(r["avg_confidence"] or 0.0), 3),
                "avg_latency_ms": round(float(r["avg_latency_ms"] or 0.0), 2),
                "last_active": r["last_active"],
            }
            for r in rows
        ]

    def get_rag_evaluation_metrics(self, date_range: str = "all", start_date: str | None = None, end_date: str | None = None) -> dict[str, Any]:
        where, params = self._date_clause(date_range, start_date, end_date)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM query_analytics WHERE {where} ORDER BY timestamp DESC",
                params,
            ).fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_queries": 0,
                "answered_rate": 0.0,
                "avg_confidence": 0.0,
                "avg_relevance": 0.0,
                "avg_faithfulness": 0.0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "manual_counts": {"Correct": 0, "Partially Correct": 0, "Incorrect": 0, "Unrated": 0},
                "queries": [],
            }
        latencies = sorted(float(r["latency_ms"] or 0.0) for r in rows)
        p95_idx = min(total - 1, int(0.95 * (total - 1)))
        manual_counts = {"Correct": 0, "Partially Correct": 0, "Incorrect": 0, "Unrated": 0}
        answered = 0
        queries = []
        for r in rows:
            if r["answer_status"] == "Answered":
                answered += 1
            ev_label = r["manual_eval"] or "Unrated"
            manual_counts[ev_label] = manual_counts.get(ev_label, 0) + 1
            queries.append(
                {
                    "query_id": r["query_id"],
                    "user_id": r["user_id"],
                    "original_query": r["original_query"],
                    "generated_answer": r["generated_answer"],
                    "domain": r["domain"],
                    "confidence_score": r["confidence_score"],
                    "answer_relevance": r["answer_relevance"],
                    "faithfulness": r["faithfulness"],
                    "latency_ms": r["latency_ms"],
                    "answer_status": r["answer_status"],
                    "manual_eval": r["manual_eval"] or "",
                    "eval_notes": r["eval_notes"] or "",
                    "kb_resolved": bool(r["kb_resolved"]),
                    "timestamp": r["timestamp"],
                }
            )
        return {
            "total_queries": total,
            "answered_rate": round(100.0 * answered / total, 1),
            "avg_confidence": round(sum(float(r["confidence_score"] or 0.0) for r in rows) / total, 3),
            "avg_relevance": round(sum(float(r["answer_relevance"] or 0.0) for r in rows) / total, 3),
            "avg_faithfulness": round(sum(float(r["faithfulness"] or 0.0) for r in rows) / total, 3),
            "avg_latency_ms": round(sum(latencies) / total, 2),
            "p95_latency_ms": round(latencies[p95_idx], 2),
            "manual_counts": manual_counts,
            "queries": queries[:100],
        }

    def rate_query(self, query_id: str, rating: str, notes: str = "") -> bool:
        if rating not in {"Correct", "Partially Correct", "Incorrect", ""}:
            raise ValueError("rating must be Correct, Partially Correct, or Incorrect.")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE query_analytics SET manual_eval = ?, eval_notes = ? WHERE query_id = ?",
                (rating, (notes or "").strip(), query_id),
            )
            return cur.rowcount > 0

    def get_kb_improvement_suggestions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT query_id, original_query, normalized_query, domain, confidence_score,
                       answer_status, manual_eval, timestamp,
                       (SELECT COUNT(*) FROM query_analytics q2 WHERE q2.normalized_query = query_analytics.normalized_query) AS freq
                FROM query_analytics
                WHERE kb_resolved = 0
                  AND (answer_status != 'Answered' OR manual_eval IN ('Incorrect', 'Partially Correct'))
                GROUP BY normalized_query
                ORDER BY freq DESC, timestamp DESC
                LIMIT 50
                """
            ).fetchall()
        return [
            {
                "query_id": r["query_id"],
                "original_query": r["original_query"],
                "domain": r["domain"],
                "confidence_score": r["confidence_score"],
                "answer_status": r["answer_status"],
                "manual_eval": r["manual_eval"] or "",
                "frequency": int(r["freq"]),
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]

    def mark_kb_resolved(self, query_id: str, admin_name: str = "Administrator") -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT query_id, user_id, normalized_query FROM query_analytics WHERE query_id = ?",
                (query_id,),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE query_analytics SET kb_resolved = 1 WHERE normalized_query = ?",
                    (row["normalized_query"],),
                )
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    """
                    INSERT INTO query_communications (comm_id, query_id, user_id, sender_role, sender_name, message, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        row["query_id"],
                        row["user_id"],
                        "Staff / Admin",
                        admin_name,
                        "Verified answer added to the Knowledge Base by Admin.",
                        now,
                    ),
                )

    def add_communication(
        self,
        query_id: str,
        sender_user_id: str,
        sender_role: str,
        sender_name: str,
        message: str,
    ) -> dict[str, Any]:
        msg = (message or "").strip()
        if not query_id or not msg:
            raise ValueError("query_id and message are required.")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT query_id, user_id FROM query_analytics WHERE query_id = ?",
                (query_id,),
            ).fetchone()
            if not row:
                raise ValueError("Query record not found.")
            if sender_role != "Staff / Admin" and row["user_id"] != sender_user_id:
                raise PermissionError("You can only communicate on your own queries.")
            comm_id = str(uuid.uuid4())
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                """
                INSERT INTO query_communications (comm_id, query_id, user_id, sender_role, sender_name, message, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (comm_id, query_id, row["user_id"], sender_role, sender_name, msg, ts),
            )
        return {
            "comm_id": comm_id,
            "query_id": query_id,
            "user_id": row["user_id"],
            "sender_role": sender_role,
            "sender_name": sender_name,
            "message": msg,
            "timestamp": ts,
        }

    def get_communications(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if user_id:
                comm_rows = conn.execute(
                    """
                    SELECT qc.*, qa.original_query, qa.domain, qa.answer_status, qa.confidence_score,
                           qa.manual_eval, qa.kb_resolved, COALESCE(u.display_name, qa.user_id) AS display_name
                    FROM query_communications qc
                    JOIN query_analytics qa ON qc.query_id = qa.query_id
                    LEFT JOIN users u ON qa.user_id = u.user_id
                    WHERE qc.user_id = ?
                    ORDER BY qc.timestamp ASC
                    """,
                    (user_id,),
                ).fetchall()
            else:
                comm_rows = conn.execute(
                    """
                    SELECT qc.*, qa.original_query, qa.domain, qa.answer_status, qa.confidence_score,
                           qa.manual_eval, qa.kb_resolved, COALESCE(u.display_name, qa.user_id) AS display_name
                    FROM query_communications qc
                    JOIN query_analytics qa ON qc.query_id = qa.query_id
                    LEFT JOIN users u ON qa.user_id = u.user_id
                    ORDER BY qc.timestamp ASC
                    """
                ).fetchall()

        threads: dict[str, dict[str, Any]] = {}
        for r in comm_rows:
            qid = r["query_id"]
            if qid not in threads:
                threads[qid] = {
                    "query_id": qid,
                    "user_id": r["user_id"],
                    "display_name": r["display_name"],
                    "original_query": r["original_query"],
                    "domain": r["domain"],
                    "answer_status": r["answer_status"],
                    "confidence_score": r["confidence_score"],
                    "manual_eval": r["manual_eval"] or "",
                    "kb_resolved": bool(r["kb_resolved"]),
                    "messages": [],
                    "needs_admin_reply": False,
                }
            threads[qid]["messages"].append(
                {
                    "comm_id": r["comm_id"],
                    "sender_role": r["sender_role"],
                    "sender_name": r["sender_name"],
                    "message": r["message"],
                    "timestamp": r["timestamp"],
                }
            )
            threads[qid]["needs_admin_reply"] = r["sender_role"] == "Student" and not bool(r["kb_resolved"])

        return sorted(
            threads.values(),
            key=lambda t: t["messages"][-1]["timestamp"] if t["messages"] else "",
            reverse=True,
        )

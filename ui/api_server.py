"""
HTTP API + static server bridging the React UI with the existing Python backend.

Run:
    python ui/api_server.py
"""

import csv
import json
import mimetypes
import os
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chatbot.faq_engine as faq_engine
from chatbot.analytics_store import AnalyticsStore
from chatbot.faq_engine import DEFAULT_CSV, DEFAULT_THRESHOLDS, SMU_CSV, UNKNOWN_LOG, FAQEngine
from chatbot.gemini_rag import is_gemini_configured
from chatbot.knowledge_base import add_faq, delete_faq, load_faqs, update_faq
from chatbot.pdf_report import build_evaluation_pdf
from chatbot.pinecone_store import DEFAULT_INDEX_NAME, is_pinecone_configured
from evaluation.evaluate import load as load_eval_set, metrics as eval_metrics, outcome as eval_outcome, run as run_eval

FRONTEND_DIST = os.path.join(ROOT, "frontend", "dist")

_LOCK = threading.Lock()
_ANALYTICS = AnalyticsStore()
_STATE = {
    "method": "auto",
    "include_smu": os.path.exists(SMU_CSV),
    "use_pinecone": is_pinecone_configured(),
    "pinecone_api_key": os.environ.get("PINECONE_API_KEY", ""),
    "pinecone_index": os.environ.get("PINECONE_INDEX_NAME", DEFAULT_INDEX_NAME),
    "use_gemini": is_gemini_configured(),
    "gemini_api_key": os.environ.get("GEMINI_API_KEY", ""),
    "engine": None,
}


def _get_engine(force_reload: bool = False) -> FAQEngine:
    with _LOCK:
        if _STATE["engine"] is None or force_reload:
            csv_paths = [DEFAULT_CSV, SMU_CSV] if (_STATE["include_smu"] and os.path.exists(SMU_CSV)) else DEFAULT_CSV
            try:
                _STATE["engine"] = FAQEngine(
                    csv_path=csv_paths,
                    method=_STATE["method"],
                    use_pinecone=_STATE["use_pinecone"],
                    pinecone_api_key=_STATE["pinecone_api_key"] or None,
                    pinecone_index=_STATE["pinecone_index"] or None,
                    use_gemini=_STATE["use_gemini"],
                    gemini_api_key=_STATE["gemini_api_key"] or None,
                )
            except Exception as exc:
                eng = FAQEngine(csv_path=csv_paths, method="tfidf")
                eng.fallback_reason = f"Requested '{_STATE['method']}' unavailable ({type(exc).__name__}); using TF-IDF."
                _STATE["engine"] = eng
        return _STATE["engine"]


def _status_payload(engine: FAQEngine) -> dict:
    return {
        "method": engine.method,
        "requested_method": _STATE["method"],
        "threshold": engine.threshold,
        "default_thresholds": DEFAULT_THRESHOLDS,
        "faq_count": len(engine.questions),
        "categories": engine.categories_list,
        "include_smu": _STATE["include_smu"],
        "smu_available": os.path.exists(SMU_CSV),
        "use_pinecone": _STATE["use_pinecone"],
        "pinecone_active": engine.pinecone_active,
        "pinecone_index": _STATE["pinecone_index"],
        "use_gemini": _STATE["use_gemini"],
        "gemini_active": bool(_STATE["use_gemini"] and is_gemini_configured(_STATE["gemini_api_key"])),
        "fallback_reason": engine.fallback_reason,
    }


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _cors_origin(self) -> str:
        raw = os.environ.get("ALLOWED_ORIGINS", "*").strip()
        if not raw or raw == "*":
            return "*"
        allowed = {o.strip().rstrip("/") for o in raw.split(",") if o.strip()}
        req_origin = (self.headers.get("Origin") or "").strip().rstrip("/")
        if req_origin in allowed:
            return req_origin
        return next(iter(allowed), "*")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", self._cors_origin())
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Session-Token")
        self.send_header("Vary", "Origin")

    def _current_session(self) -> dict | None:
        auth = self.headers.get("Authorization") or ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else (self.headers.get("X-Session-Token") or "").strip()
        return _ANALYTICS.get_session(token) if token else None

    def _require_auth(self, admin_only: bool = False) -> dict | None:
        sess = self._current_session()
        if not sess:
            self._send_json(401, {"error": "Authentication required."})
            return None
        if admin_only and sess.get("role") != "Staff / Admin":
            self._send_json(403, {"error": "Administrator access required."})
            return None
        return sess

    def _send_json(self, status: int, payload: dict | list) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def _send_pdf(self, pdf_bytes: bytes, filename: str = "rag_evaluation_report.pdf") -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(pdf_bytes)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(pdf_bytes)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in {"/health", "/api/health"}:
            return self._send_json(200, {"status": "ok"})

        if path == "/api/auth/me":
            sess = self._current_session()
            if not sess:
                return self._send_json(401, {"error": "Not signed in."})
            return self._send_json(200, sess)

        if path == "/api/user/analytics":
            sess = self._require_auth(admin_only=False)
            if not sess:
                return
            return self._send_json(200, _ANALYTICS.get_user_analytics(sess["user_id"]))

        if path == "/api/query/communications":
            sess = self._require_auth(admin_only=False)
            if not sess:
                return
            uid = None if sess.get("role") == "Staff / Admin" else sess["user_id"]
            return self._send_json(200, {"threads": _ANALYTICS.get_communications(user_id=uid)})

        if path == "/api/status":
            try:
                return self._send_json(200, _status_payload(_get_engine()))
            except Exception as exc:
                return self._send_json(500, {"error": str(exc)})

        if path == "/api/faqs":
            try:
                return self._send_json(200, {"faqs": load_faqs(DEFAULT_CSV)})
            except Exception as exc:
                return self._send_json(500, {"error": str(exc)})

        if path == "/api/unknown":
            rows = []
            if os.path.exists(UNKNOWN_LOG) and os.path.getsize(UNKNOWN_LOG) > 0:
                with open(UNKNOWN_LOG, newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
            return self._send_json(200, {"rows": rows})

        if path.startswith("/api/admin/"):
            if not self._require_auth(admin_only=True):
                return
            qs = parse_qs(parsed.query)
            date_range = (qs.get("range") or ["all"])[0]
            start_date = (qs.get("start") or [None])[0]
            end_date = (qs.get("end") or [None])[0]

            if path == "/api/admin/analytics/summary":
                return self._send_json(200, _ANALYTICS.get_summary(date_range, start_date, end_date))
            if path == "/api/admin/analytics/domains":
                return self._send_json(200, {"domains": _ANALYTICS.get_domains(date_range, start_date, end_date)})
            if path == "/api/admin/analytics/users":
                return self._send_json(200, {"users": _ANALYTICS.get_user_activity(date_range, start_date, end_date)})
            if path.startswith("/api/admin/analytics/domain/"):
                domain = unquote(path[len("/api/admin/analytics/domain/"):])
                sort_by = (qs.get("sort") or ["recent"])[0]
                page = int((qs.get("page") or ["1"])[0])
                page_size = int((qs.get("page_size") or ["25"])[0])
                return self._send_json(
                    200,
                    _ANALYTICS.get_domain_queries(domain, sort_by, page, page_size, date_range, start_date, end_date),
                )
            if path == "/api/admin/analytics/keywords":
                domain = (qs.get("domain") or ["All"])[0]
                limit = int((qs.get("limit") or ["10"])[0])
                return self._send_json(
                    200,
                    {"keywords": _ANALYTICS.get_keywords(domain, date_range, start_date, end_date, limit)},
                )
            if path.startswith("/api/admin/analytics/keyword/"):
                keyword = unquote(path[len("/api/admin/analytics/keyword/"):])
                return self._send_json(
                    200,
                    _ANALYTICS.get_keyword_queries(keyword, date_range, start_date, end_date),
                )
            if path == "/api/admin/analytics/trends":
                return self._send_json(200, _ANALYTICS.get_trends(date_range, start_date, end_date))
            if path == "/api/admin/analytics/unanswered":
                return self._send_json(
                    200,
                    {"domains": _ANALYTICS.get_unanswered_by_domain(date_range, start_date, end_date)},
                )
            if path == "/api/admin/evaluation/metrics":
                return self._send_json(200, _ANALYTICS.get_rag_evaluation_metrics(date_range, start_date, end_date))
            if path == "/api/admin/evaluation/report.pdf":
                summary = _ANALYTICS.get_summary(date_range, start_date, end_date)
                domains = _ANALYTICS.get_domains(date_range, start_date, end_date)
                eval_m = _ANALYTICS.get_rag_evaluation_metrics(date_range, start_date, end_date)
                sugg = _ANALYTICS.get_kb_improvement_suggestions()
                return self._send_pdf(build_evaluation_pdf(summary, domains, eval_m, sugg))
            if path == "/api/admin/kb/suggestions":
                return self._send_json(200, {"suggestions": _ANALYTICS.get_kb_improvement_suggestions()})
            if path == "/api/admin/communications":
                return self._send_json(200, {"threads": _ANALYTICS.get_communications()})

        # Serve built React app from frontend/dist
        if os.path.isdir(FRONTEND_DIST):
            rel = path.lstrip("/") or "index.html"
            target = os.path.normpath(os.path.join(FRONTEND_DIST, rel))
            if not target.startswith(FRONTEND_DIST) or not os.path.isfile(target):
                target = os.path.join(FRONTEND_DIST, "index.html")
            if os.path.isfile(target):
                ctype, _ = mimetypes.guess_type(target)
                with open(target, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self._send_json(404, {"error": "Not found. Build frontend with 'npm run build' inside frontend/."})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            data = self._read_json()
        except Exception:
            return self._send_json(400, {"error": "Invalid JSON body."})

        if path == "/api/auth/register":
            try:
                user = _ANALYTICS.register_user(
                    data.get("username", ""),
                    data.get("password", ""),
                    data.get("display_name", ""),
                    data.get("role", "Student"),
                )
                return self._send_json(201, user)
            except ValueError as exc:
                return self._send_json(400, {"error": str(exc)})

        if path == "/api/auth/login":
            try:
                user = _ANALYTICS.login_user(data.get("username", ""), data.get("password", ""))
                return self._send_json(200, user)
            except ValueError as exc:
                return self._send_json(401, {"error": str(exc)})

        if path == "/api/auth/guest":
            return self._send_json(200, _ANALYTICS.create_guest_session(data.get("display_name", "Guest Student")))

        if path == "/api/admin/evaluation/rate":
            if not self._require_auth(admin_only=True):
                return
            try:
                ok = _ANALYTICS.rate_query(data.get("query_id", ""), data.get("rating", ""), data.get("notes", ""))
                return self._send_json(200 if ok else 404, {"ok": ok})
            except ValueError as exc:
                return self._send_json(400, {"error": str(exc)})

        if path == "/api/query/communicate":
            sess = self._require_auth(admin_only=False)
            if not sess:
                return
            try:
                comm = _ANALYTICS.add_communication(
                    str(data.get("query_id", "")),
                    sess["user_id"],
                    sess.get("role", "Student"),
                    sess.get("display_name") or sess.get("username") or "User",
                    str(data.get("message", "")),
                )
                return self._send_json(201, comm)
            except PermissionError as exc:
                return self._send_json(403, {"error": str(exc)})
            except ValueError as exc:
                return self._send_json(400, {"error": str(exc)})

        if path == "/api/admin/kb/resolve":
            if not self._require_auth(admin_only=True):
                return
            sess = self._current_session() or {}
            try:
                new_id = add_faq(DEFAULT_CSV, data.get("category", ""), data.get("question", ""), data.get("answer", ""))
                if data.get("query_id"):
                    _ANALYTICS.mark_kb_resolved(str(data["query_id"]), admin_name=sess.get("display_name", "Administrator"))
                _get_engine(force_reload=True)
                return self._send_json(201, {"id": new_id})
            except (ValueError, FileNotFoundError) as exc:
                return self._send_json(400, {"error": str(exc)})

        if path == "/api/ask":
            question = (data.get("question") or "").strip()
            if not question:
                return self._send_json(400, {"error": "Question is required."})
            threshold = data.get("threshold")
            top_k = int(data.get("top_k", 4))
            history = data.get("history")
            sess = self._current_session()
            session_id = str(data.get("session_id") or (sess["token"][:12] if sess else ""))
            user_id = sess["user_id"] if sess else str(data.get("user_id") or "guest")
            request_id = str(data.get("request_id") or "")
            try:
                engine = _get_engine()
                thr = float(threshold) if threshold is not None else engine.threshold
                res = engine.ask(question, threshold=thr, top_k=top_k, history=history)
                _ANALYTICS.record_query(
                    question,
                    res,
                    threshold=thr,
                    session_id=session_id,
                    request_id=request_id,
                    user_id=user_id,
                )
                return self._send_json(200, res)
            except ValueError as exc:
                return self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                return self._send_json(500, {"error": str(exc)})

        if path == "/api/settings":
            with _LOCK:
                if "method" in data:
                    _STATE["method"] = data["method"]
                if "include_smu" in data:
                    _STATE["include_smu"] = bool(data["include_smu"])
                if "use_pinecone" in data:
                    _STATE["use_pinecone"] = bool(data["use_pinecone"])
                if "pinecone_api_key" in data:
                    _STATE["pinecone_api_key"] = str(data["pinecone_api_key"] or "")
                if "pinecone_index" in data:
                    _STATE["pinecone_index"] = str(data["pinecone_index"] or DEFAULT_INDEX_NAME)
                if "use_gemini" in data:
                    _STATE["use_gemini"] = bool(data["use_gemini"])
                if "gemini_api_key" in data:
                    _STATE["gemini_api_key"] = str(data["gemini_api_key"] or "")
            try:
                engine = _get_engine(force_reload=True)
                return self._send_json(200, _status_payload(engine))
            except Exception as exc:
                return self._send_json(400, {"error": str(exc)})

        if path == "/api/reload":
            engine = _get_engine(force_reload=True)
            return self._send_json(200, _status_payload(engine))

        if path == "/api/faqs":
            try:
                new_id = add_faq(DEFAULT_CSV, data.get("category", ""), data.get("question", ""), data.get("answer", ""))
                _get_engine(force_reload=True)
                return self._send_json(201, {"id": new_id})
            except (ValueError, FileNotFoundError) as exc:
                return self._send_json(400, {"error": str(exc)})

        if path == "/api/pinecone/sync":
            try:
                engine = _get_engine()
                if data.get("pinecone_api_key") is not None:
                    engine.pinecone_api_key = str(data["pinecone_api_key"] or "") or None
                if data.get("pinecone_index") is not None:
                    engine.pinecone_index = str(data["pinecone_index"] or "") or None
                count = engine.sync_pinecone()
                return self._send_json(200, {"synced": count, "index": engine.pinecone_index or DEFAULT_INDEX_NAME})
            except Exception as exc:
                return self._send_json(400, {"error": str(exc)})

        if path == "/api/evaluate":
            engine = _get_engine()
            thr = float(data.get("threshold", engine.threshold))
            orig_log = faq_engine.UNKNOWN_LOG
            try:
                faq_engine.UNKNOWN_LOG = os.path.join(os.path.dirname(UNKNOWN_LOG), ".staff_eval_unknown.csv")
                eval_rows = load_eval_set("test_set.csv")
                results = run_eval(engine, eval_rows)
                m = eval_metrics(results, thr)
                breakdown = []
                for qtype in ["paraphrase", "spelling", "ambiguous", "out_of_scope"]:
                    sub = [r for r in results if r["type"] == qtype]
                    ok = sum(eval_outcome(r, thr) in ("correct", "refused (correct)") for r in sub)
                    breakdown.append({"type": qtype, "total": len(sub), "correct": ok})
                detailed = []
                errors = []
                for r in results:
                    o = eval_outcome(r, thr)
                    t1 = r["top"][0] if r["top"] else {"id": "-", "question": "-"}
                    row = {
                        "query": r["query"],
                        "type": r["type"],
                        "expected": "/".join(sorted(r["expected"])),
                        "best_match": f"{t1['id']} - {t1['question']}",
                        "score": round(r["score"], 2),
                        "outcome": o,
                    }
                    detailed.append(row)
                    if o not in ("correct", "refused (correct)"):
                        errors.append(row)
                return self._send_json(
                    200,
                    {
                        "method": engine.method,
                        "threshold": thr,
                        "metrics": dict(m),
                        "breakdown": breakdown,
                        "errors": errors,
                        "detailed": detailed,
                    },
                )
            except Exception as exc:
                return self._send_json(500, {"error": str(exc)})
            finally:
                faq_engine.UNKNOWN_LOG = orig_log

        return self._send_json(404, {"error": "Unknown endpoint."})

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/faqs":
            return self._send_json(404, {"error": "Unknown endpoint."})
        try:
            data = self._read_json()
            update_faq(
                DEFAULT_CSV,
                data.get("id", ""),
                data.get("category", ""),
                data.get("question", ""),
                data.get("answer", ""),
            )
            _get_engine(force_reload=True)
            return self._send_json(200, {"ok": True})
        except (ValueError, KeyError, FileNotFoundError) as exc:
            return self._send_json(400, {"error": str(exc)})

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/faqs":
            qs = parse_qs(parsed.query)
            faq_id = (qs.get("id") or [""])[0]
            try:
                delete_faq(DEFAULT_CSV, faq_id)
                engine = _get_engine()
                if engine.pinecone_active and engine.pinecone_store is not None:
                    engine.pinecone_store.delete_one(faq_id)
                _get_engine(force_reload=True)
                return self._send_json(200, {"ok": True})
            except (ValueError, KeyError, FileNotFoundError) as exc:
                return self._send_json(400, {"error": str(exc)})
        if parsed.path == "/api/unknown":
            with open(UNKNOWN_LOG, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["timestamp", "question", "best_score"])
            return self._send_json(200, {"ok": True})
        return self._send_json(404, {"error": "Unknown endpoint."})


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), AppHandler)
    print(f"College Helpdesk API & React UI running at http://localhost:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()

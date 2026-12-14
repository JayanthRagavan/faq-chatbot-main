import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chatbot.faq_engine as faq_engine  # noqa: E402
from chatbot.faq_engine import FAQEngine  # noqa: E402
from chatbot.preprocess import preprocess  # noqa: E402
from chatbot.spellcheck import SpellCorrector  # noqa: E402

REQUIRED_CATEGORIES = {"Admissions", "Academics", "Placements", "Scholarships", "Examinations", "Campus Facilities"}


@pytest.fixture(autouse=True)
def _isolated_log(tmp_path, monkeypatch):
    monkeypatch.setattr(faq_engine, "UNKNOWN_LOG", str(tmp_path / "unknown.csv"))


@pytest.fixture(scope="module")
def engine():
    return FAQEngine(method="tfidf")


# ---- knowledge base -------------------------------------------------------

def test_knowledge_base_meets_brief(engine):
    assert len(engine.questions) >= 50
    assert REQUIRED_CATEGORIES <= set(engine.categories)
    assert len(set(engine.ids)) == len(engine.ids)          # ids are unique


def test_new_row_is_picked_up_without_code_change(tmp_path):
    path = tmp_path / "kb.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer"])                   # category / id optional
        w.writerow(["Is there a swimming pool?", "Yes, an Olympic size pool."])
        w.writerow(["Where is the hostel mess?", "Behind block C."])
    r = FAQEngine(str(path), method="tfidf", threshold=0.3).ask("swimming pool available?")
    assert r["confident"] and r["category"] == "General" and "pool" in r["answer"]


# ---- NLP ------------------------------------------------------------------

def test_preprocess_lowercases_removes_stopwords_lemmatizes_and_maps_synonyms():
    assert preprocess("Where is the Dorm?") == "housing"
    assert "fee" in preprocess("How much is tuition?").split()
    assert "the" not in preprocess("the library").split()
    assert preprocess("Wi-Fi and internet") == "wifi wifi"
    assert preprocess("Are there bursaries?") == "scholarship"


def test_spelling_correction_fixes_typos_but_not_valid_words():
    sc = SpellCorrector(["scholarship application admission placement gym"])
    fixed, changes = sc.correct("scholarsip and placment")
    assert fixed == "scholarship and placement" and len(changes) == 2
    assert sc.correct("gim")[0] == "gym"
    assert sc.correct("flight")[0] == "flight"               # unrelated word untouched


def test_engine_handles_misspelled_query(engine):
    r = engine.ask("Are scholarsips availble?")
    assert r["confident"] and r["matched_question"] == "Are scholarships available?"
    assert r["corrections"]


# ---- retrieval / threshold / fallback ----------------------------------------

def test_exact_faq_returns_answer_category_and_score(engine):
    r = engine.ask("Is there a campus library?")
    assert r["confident"] and r["category"] == "Campus Facilities" and r["score"] > 0.9


def test_top_three_are_returned_sorted(engine):
    r = engine.ask("scholarship", threshold=0.0)
    scores = [m["score"] for m in r["top_matches"]]
    assert len(scores) == 3 and scores == sorted(scores, reverse=True)


def test_out_of_scope_gets_fallback_and_is_logged(engine):
    r = engine.ask("Can you book a flight ticket for me?")
    assert not r["confident"] and r["category"] is None
    assert r["answer"] == faq_engine.FALLBACK_MESSAGE
    assert os.path.getsize(faq_engine.UNKNOWN_LOG) > 0


def test_threshold_is_configurable(engine):
    q = "Which degrees can I pursue at this college?"
    assert engine.ask(q, threshold=0.3)["confident"]
    assert not engine.ask(q, threshold=0.9)["confident"]


def test_empty_question_is_safe(engine):
    r = engine.ask("   ")
    assert not r["confident"] and r["top_matches"] == []


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        FAQEngine(method="magic")


def test_auto_method_never_crashes():
    e = FAQEngine(method="auto")                              # falls back to TF-IDF when offline
    assert e.method in {"tfidf", "hybrid", "embeddings"}
    assert e.ask("Are scholarships available?")["confident"]


def test_invalid_threshold_and_alpha_rejected(engine):
    with pytest.raises(ValueError):
        engine.ask("library?", threshold=1.5)
    with pytest.raises(ValueError):
        FAQEngine(method="tfidf", hybrid_alpha=-0.1)


# ---- embeddings & hybrid (skipped when the model cannot be loaded) ---------

def _semantic_engine(method="embeddings"):
    try:
        return FAQEngine(method=method)
    except Exception:
        return None


def test_embeddings_match_by_meaning():
    e = _semantic_engine("embeddings")
    if e is None:
        pytest.skip("sentence-transformers model not available")
    r = e.ask("Are there places for students to stay?")
    assert r["confident"] and r["category"] == "Campus Facilities"
    assert not e.ask("Who won the World Cup?")["confident"]


def test_hybrid_combines_semantic_and_tfidf():
    e = _semantic_engine("hybrid")
    if e is None:
        pytest.skip("sentence-transformers model not available")
    r = e.ask("Are there places for students to stay?")
    assert r["confident"] and r["method"] == "hybrid"
    assert r["semantic_score"] is not None and r["tfidf_score"] is not None
    assert not e.ask("Can you book a flight ticket for me?")["confident"]


def test_add_faq_helper_creates_unique_id_and_rejects_duplicate(tmp_path):
    from chatbot.knowledge_base import add_faq
    path = tmp_path / "faqs.csv"
    path.write_text("id,category,question,answer\nPLC-01,Placements,Existing question,Existing answer\n", encoding="utf-8")
    assert add_faq(str(path), "Placements", "New question?", "New answer.") == "PLC-02"
    with pytest.raises(ValueError, match="already exists"):
        add_faq(str(path), "Placements", "new question?", "Another answer")


def test_add_faq_helper_rejects_empty_fields(tmp_path):
    from chatbot.knowledge_base import add_faq
    path = tmp_path / "faqs.csv"
    path.write_text("id,category,question,answer\n", encoding="utf-8")
    with pytest.raises(ValueError, match="required"):
        add_faq(str(path), "Placements", "", "Answer")


def test_update_and_delete_faq_helpers(tmp_path):
    from chatbot.knowledge_base import add_faq, delete_faq, load_faqs, update_faq

    path = tmp_path / "faqs.csv"
    path.write_text("id,category,question,answer\n", encoding="utf-8")
    id1 = add_faq(str(path), "Placements", "First question?", "First answer.")
    id2 = add_faq(str(path), "Placements", "Second question?", "Second answer.")

    update_faq(str(path), id1, "Academics", "Updated question?", "Updated answer.")
    rows = load_faqs(str(path))
    assert rows[0] == {"id": id1, "category": "Academics", "question": "Updated question?", "answer": "Updated answer."}

    with pytest.raises(ValueError, match="already exists"):
        update_faq(str(path), id1, "Academics", "second question?", "Dup")
    with pytest.raises(KeyError):
        update_faq(str(path), "PLC-99", "Placements", "Missing", "Missing")

    delete_faq(str(path), id1)
    assert [r["id"] for r in load_faqs(str(path))] == [id2]
    with pytest.raises(KeyError):
        delete_faq(str(path), id1)


def test_smu_preprocessed_dataset_and_multi_csv_engine():
    assert os.path.exists(faq_engine.SMU_CSV)
    e = FAQEngine(csv_path=[faq_engine.DEFAULT_CSV, faq_engine.SMU_CSV], method="tfidf")
    assert len(e.questions) > 300
    assert REQUIRED_CATEGORIES <= set(e.categories)
    r = e.ask("What is the SMU Academic Calendar?")
    assert r["confident"] and "calendar" in r["answer"].lower()


def test_pinecone_store_requires_api_key_and_gracefully_falls_back(monkeypatch):
    from chatbot.pinecone_store import PineconeFAQStore, is_pinecone_configured

    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    assert not is_pinecone_configured()
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        PineconeFAQStore()
    # FAQEngine with use_pinecone=True falls back cleanly to local index when unconfigured
    e = FAQEngine(method="tfidf", use_pinecone=True)
    assert not e.pinecone_active
    assert e.ask("Is there a campus library?")["confident"]


def test_gemini_rag_requires_key_and_gracefully_falls_back(monkeypatch):
    from chatbot.gemini_rag import generate_rag_answer, is_gemini_configured

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert not is_gemini_configured()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        generate_rag_answer("Library?", [{"question": "Q", "answer": "A", "category": "Campus Facilities"}])
    e = FAQEngine(method="tfidf", use_gemini=True)
    r = e.ask("Is there a campus library?")
    assert r["confident"] and not r["rag_used"]


def test_response_caching_and_contextual_followup():
    e = FAQEngine(method="tfidf")
    r1 = e.ask("Is there a campus library?")
    r2 = e.ask("Is there a campus library?")
    assert not r1["cache_hit"] and r2["cache_hit"]
    assert "timings_ms" in r2 and r2["timings_ms"]["total"] <= r1["timings_ms"]["total"] + 5.0

    # Follow-up question using prior conversation context
    history = [{"role": "user", "content": "Is there a campus library?"}, {"role": "bot", "result": r1}]
    follow = e.ask("where is it?", history=history, threshold=0.2)
    assert follow["confident"] and "library" in follow["matched_question"].lower()


def test_analytics_store_end_to_end(tmp_path):
    from chatbot.analytics_store import AnalyticsStore

    db_file = str(tmp_path / "analytics.db")
    store = AnalyticsStore(db_path=db_file)
    e = FAQEngine(method="tfidf")

    q_plc = "What companies usually recruit students from this college?"
    q_adm = "How can I apply for admission?"
    q_fee = "How much are the tuition fees?"
    q_oos = "Can you book a flight ticket for me?"

    store.record_query(q_plc, e.ask(q_plc), threshold=0.5, session_id="s1", request_id="req-1")
    store.record_query(q_plc, e.ask(q_plc), threshold=0.5, session_id="s1", request_id="req-1")  # duplicate blocked
    store.record_query(q_adm, e.ask(q_adm), threshold=0.5, session_id="s1", request_id="req-2")
    store.record_query(q_fee, e.ask(q_fee), threshold=0.5, session_id="s1", request_id="req-3")
    store.record_query(q_oos, e.ask(q_oos), threshold=0.5, session_id="s1", request_id="req-4")

    # Reload from disk to verify persistence
    reloaded = AnalyticsStore(db_path=db_file)
    summary = reloaded.get_summary("today")
    assert summary["total_queries"] == 4
    assert summary["unanswered_queries"] == 1

    domains = {d["domain"]: d["count"] for d in reloaded.get_domains("today")}
    assert domains["Placements"] == 1
    assert domains["Admissions"] == 1
    assert domains["Fees and Payments"] == 1
    assert domains["Other / Unsupported Queries"] == 1

    plc_drill = reloaded.get_domain_queries("Placements", sort_by="recent")
    assert plc_drill["total"] == 1 and plc_drill["queries"][0]["original_query"] == q_plc
    assert len(plc_drill["queries"][0]["keywords"]) >= 1

    kw_top = reloaded.get_keywords("Placements")
    assert len(kw_top) >= 1
    kw_match = reloaded.get_keyword_queries(kw_top[0]["keyword"])
    assert kw_match["total"] >= 1


def test_user_auth_isolation_manual_eval_and_pdf_report(tmp_path):
    from chatbot.analytics_store import AnalyticsStore
    from chatbot.pdf_report import build_evaluation_pdf

    store = AnalyticsStore(db_path=str(tmp_path / "auth_eval.db"))
    e = FAQEngine(method="tfidf")

    # Default admin login + student registration
    admin = store.login_user("admin", "admin123")
    assert admin["role"] == "Staff / Admin" and store.get_session(admin["token"])["user_id"] == admin["user_id"]

    stu1 = store.register_user("aarav", "pass123", display_name="Aarav", role="Student")
    stu2 = store.register_user("riya", "pass456", display_name="Riya", role="Student")

    r1 = store.record_query("What companies recruit students?", e.ask("What companies recruit students?"), user_id=stu1["user_id"])
    r2 = store.record_query("Can you book a flight ticket for me?", e.ask("Can you book a flight ticket for me?"), user_id=stu2["user_id"])

    # Student 1 only sees their own query, never Student 2's
    u1_data = store.get_user_analytics(stu1["user_id"])
    assert u1_data["total_queries"] == 1
    assert u1_data["history"][0]["original_query"] == "What companies recruit students?"

    # Admin user activity & manual evaluation
    activity = store.get_user_activity()
    assert len(activity) == 2
    assert store.rate_query(r1["query_id"], "Correct", "Verified")
    assert store.rate_query(r2["query_id"], "Incorrect", "OOS")

    eval_m = store.get_rag_evaluation_metrics()
    assert eval_m["manual_counts"]["Correct"] == 1
    assert eval_m["manual_counts"]["Incorrect"] == 1

    sugg = store.get_kb_improvement_suggestions()
    assert len(sugg) == 1
    store.mark_kb_resolved(r2["query_id"])
    assert len(store.get_kb_improvement_suggestions()) == 0

    pdf_bytes = build_evaluation_pdf(store.get_summary(), store.get_domains(), eval_m, sugg)
    assert pdf_bytes.startswith(b"%PDF-1.4") and b"%%EOF" in pdf_bytes

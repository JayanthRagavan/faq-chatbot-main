from chatbot.analytics_store import AnalyticsStore


def test_zero_to_four_queries_sync_and_linked_communication(tmp_path):
    db_file = tmp_path / "test_portal_sync.db"
    store = AnalyticsStore(str(db_file))

    # 1. Verify initial 0 count in Admin summary and domains
    assert store.get_summary()["total_queries"] == 0
    initial_domains = {d["domain"]: d["count"] for d in store.get_domains()}
    assert all(c == 0 for c in initial_domains.values())

    student = store.register_user("student1", "pass123", "Student One", "Student")
    uid = student["user_id"]

    # 2. Simulate 4 student queries (2 Placements, 1 Admissions, 1 Examinations)
    sample_queries = [
        ("What companies recruit on campus?", "Placements", True, 0.88),
        ("What is the average placement package?", "Placements", True, 0.82),
        ("How do I apply for admission?", "Admissions", True, 0.79),
        ("When are semester exams held?", "Examinations", False, 0.25),
    ]
    recorded_ids = []
    for i, (q, cat, conf, score) in enumerate(sample_queries):
        rec = store.record_query(
            q,
            {"category": cat, "confident": conf, "score": score, "answer": "Sample answer", "latency_ms": 18.5},
            threshold=0.45,
            session_id="sess-1",
            request_id=f"req-{i}",
            user_id=uid,
        )
        recorded_ids.append(rec["query_id"])

    # 3. Admin Portal total and respective domains must reflect +4
    summary = store.get_summary()
    assert summary["total_queries"] == 4
    doms = {d["domain"]: d["count"] for d in store.get_domains()}
    assert doms["Placements"] == 2
    assert doms["Admissions"] == 1
    assert doms["Examinations"] + doms["Other / Unsupported Queries"] == 1

    # 4. User Portal analytics reflects the same 4 queries
    user_report = store.get_user_analytics(uid)
    assert user_report["total_queries"] == 4
    assert user_report["answered_count"] == 3
    assert user_report["unanswered_count"] == 1

    # 5. Linked two-way communication between User Portal and Admin Portal
    qid = recorded_ids[-1]
    store.add_communication(qid, uid, "Student", "Student One", "Please add the exam schedule to FAQ.")
    admin_threads = store.get_communications()
    assert len(admin_threads) == 1
    assert admin_threads[0]["needs_admin_reply"] is True

    store.add_communication(qid, "admin", "Staff / Admin", "Administrator", "We are adding the exam dates now.")
    store.mark_kb_resolved(qid, admin_name="Administrator")

    # Both ends see updated linked messages and KB resolution
    user_after = store.get_user_analytics(uid)
    target_item = next(x for x in user_after["history"] if x["query_id"] == qid)
    assert target_item["kb_resolved"] is True
    assert len(target_item["communications"]) == 3
    assert user_after["admin_replies_count"] == 2

    admin_threads_after = store.get_communications()
    assert admin_threads_after[0]["kb_resolved"] is True
    assert admin_threads_after[0]["needs_admin_reply"] is False

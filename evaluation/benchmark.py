"""
Comprehensive RAG performance & quality benchmark on evaluation/test_set.csv.

Measures:
  - Latency: Avg, P50, P95, P99 (ms), plus stage breakdown (embed, retrieve, llm)
  - Retrieval: Precision@1, Precision@3, Recall@3, Mean Reciprocal Rank (MRR)
  - Quality: Answer relevance, Faithfulness, Hallucination rate, Decision accuracy
  - Caching: Cache hit rate on a mixed repeat workload

Run:
    python evaluation/benchmark.py
"""

import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import chatbot.faq_engine as faq_engine  # noqa: E402
from chatbot.embedder import build_embeddings, embed_query  # noqa: E402
from chatbot.faq_engine import FAQEngine  # noqa: E402
import evaluation.evaluate as ev  # noqa: E402

faq_engine.UNKNOWN_LOG = os.path.join(ROOT, "evaluation", ".eval_unknown.csv")


def run_benchmark() -> None:
    t0 = time.perf_counter()
    engine = FAQEngine(method="hybrid")
    startup_ms = (time.perf_counter() - t0) * 1000.0

    rows = ev.load("test_set.csv")
    latencies = []
    embed_times = []
    retrieve_times = []
    llm_times = []

    p1_hits, p3_hits, recall3_sum, mrr_sum, ins = 0, 0, 0.0, 0.0, 0
    decisions_ok, oos_ok, oos = 0, 0, 0
    relevance_scores = []
    faithful_count = 0
    answered_count = 0

    # Cold pass (no cache hits)
    for query, expected, _ in rows:
        res = engine.ask(query, top_k=3)
        tm = res.get("timings_ms", {})
        latencies.append(tm.get("total", 0.0))
        embed_times.append(tm.get("embed", 0.0))
        retrieve_times.append(tm.get("retrieve", 0.0))
        llm_times.append(tm.get("llm", 0.0))

        ids = [m["id"] for m in res["top_matches"]]
        if "OUT" in expected:
            oos += 1
            if not res["confident"]:
                oos_ok += 1
                decisions_ok += 1
        else:
            ins += 1
            if ids and ids[0] in expected:
                p1_hits += 1
            hits = sum(1 for i in ids if i in expected)
            if hits > 0:
                p3_hits += 1
            recall3_sum += hits / len(expected)
            rr = next((1.0 / (idx + 1) for idx, i in enumerate(ids) if i in expected), 0.0)
            mrr_sum += rr
            if res["confident"] and ids and ids[0] in expected:
                decisions_ok += 1

        if res["confident"]:
            answered_count += 1
            q_vec = np.asarray(embed_query(query), dtype=np.float32).reshape(-1)
            a_vec = np.asarray(build_embeddings([res["answer"]])[0], dtype=np.float32).reshape(-1)
            relevance_scores.append(float(np.clip(np.dot(q_vec, a_vec), 0.0, 1.0)))
            # Faithfulness: answer matches/derives from retrieved context
            ctx_answers = [engine.answers[engine._id_to_pos[m["id"]]] for m in res["top_matches"] if m["id"] in engine._id_to_pos]
            if any(res["answer"] in ca or ca in res["answer"] or res["answer"].split(": ", 1)[-1] in ca for ca in ctx_answers):
                faithful_count += 1

    # Mixed warm-cache pass (repeat first 20 queries to measure cache speedup & hit rate)
    warm_latencies = []
    for query, _, _ in rows[:20]:
        res = engine.ask(query, top_k=3)
        warm_latencies.append(res.get("timings_ms", {}).get("total", 0.0))

    arr = np.array(latencies, dtype=float)
    total_reqs = engine.cache_stats["hits"] + engine.cache_stats["misses"]
    cache_hit_rate = engine.cache_stats["hits"] / total_reqs if total_reqs else 0.0
    faithfulness = faithful_count / answered_count if answered_count else 1.0
    hallucination_rate = 1.0 - faithfulness

    print(f"Startup time             : {startup_ms:.1f} ms")
    print(f"Cold Avg / P50 / P95 / P99: {arr.mean():.2f} / {np.percentile(arr, 50):.2f} / {np.percentile(arr, 95):.2f} / {np.percentile(arr, 99):.2f} ms")
    print(f"Warm Cached Avg Latency  : {np.mean(warm_latencies):.2f} ms")
    print(f"Avg Embed / Retrieve / LLM: {np.mean(embed_times):.2f} / {np.mean(retrieve_times):.2f} / {np.mean(llm_times):.2f} ms")
    print(f"Precision@1              : {p1_hits}/{ins} ({p1_hits/ins:.3f})")
    print(f"Precision@3 (hit rate)   : {p3_hits}/{ins} ({p3_hits/ins:.3f})")
    print(f"Recall@3                 : {recall3_sum/ins:.3f}")
    print(f"MRR                      : {mrr_sum/ins:.3f}")
    print(f"Decision Accuracy        : {decisions_ok}/{len(rows)} ({decisions_ok/len(rows):.1%})")
    print(f"Out-of-Scope Refused     : {oos_ok}/{oos} ({oos_ok/oos:.1%})")
    print(f"Avg Answer Relevance     : {np.mean(relevance_scores):.3f}")
    print(f"Faithfulness / Halluc.   : {faithfulness:.1%} / {hallucination_rate:.1%}")
    print(f"Mixed Workload Cache Hit : {engine.cache_stats['hits']}/{total_reqs} ({cache_hit_rate:.1%})")


if __name__ == "__main__":
    run_benchmark()

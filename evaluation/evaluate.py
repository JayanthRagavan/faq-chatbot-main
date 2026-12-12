"""
Evaluate the chatbot on a labelled query set.

  python evaluation/evaluate.py                          # report on the TEST set (tfidf)
  python evaluation/evaluate.py --method embeddings      # report with sentence embeddings
  python evaluation/evaluate.py --method both            # compare both
  python evaluation/evaluate.py --calibrate              # choose threshold on the VALIDATION set

Sets (columns: query, expected, type):
  expected = FAQ id (e.g. ADM-01), several acceptable ids separated by "|"
             (ambiguous queries), or OUT for an out-of-scope query that must be refused
  type     = paraphrase | spelling | ambiguous | out_of_scope
  validation_set.csv -> used ONLY to choose the threshold
  test_set.csv       -> used ONLY to report results (never for tuning)

Metrics (in-scope = every query whose expected is not OUT)
  top-1 accuracy     : best-ranked FAQ is an acceptable answer (ignores the threshold)
  top-3 accuracy     : an acceptable FAQ is among the three suggestions
  answer accuracy    : bot answered AND the answer is acceptable
  false fallback     : in-scope query the bot refused to answer
  wrong answer       : in-scope query answered with the wrong FAQ
  out-of-scope refusal : OUT query correctly refused
  overall accuracy   : correct decisions / all queries
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import chatbot.faq_engine as faq_engine  # noqa: E402
from chatbot.faq_engine import FAQEngine  # noqa: E402

HERE = os.path.join(ROOT, "evaluation")


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return [(r["query"], set(r["expected"].split("|")), r["type"]) for r in csv.DictReader(f)]


def run(engine, rows):
    """Ask every query with a threshold of 0 so the raw ranking is kept."""
    out = []
    for query, expected, qtype in rows:
        r = engine.ask(query, threshold=0.0, top_k=3)
        out.append({"query": query, "expected": expected, "type": qtype,
                    "corrected": r["corrected_query"], "top": r["top_matches"], "score": r["score"],
                    "cov_ok": r["coverage"] >= engine.min_coverage})
    return out


def outcome(rec, threshold):
    """Classify one result at a given threshold."""
    answered = rec["score"] >= threshold and rec["score"] > 0 and rec["cov_ok"]
    if "OUT" in rec["expected"]:
        return "refused (correct)" if not answered else "answered out-of-scope (wrong)"
    if not answered:
        return "false fallback"
    if not rec["top"]:
        return "false fallback"
    return "correct" if rec["top"][0]["id"] in rec["expected"] else "wrong answer"


def metrics(results, threshold):
    c = defaultdict(int)
    for rec in results:
        o = outcome(rec, threshold)
        if "OUT" in rec["expected"]:
            c["oos"] += 1
            c["oos_ok"] += o.startswith("refused")
        else:
            c["ins"] += 1
            c["top1"] += bool(rec["top"]) and rec["top"][0]["id"] in rec["expected"]
            c["top3"] += any(m["id"] in rec["expected"] for m in rec["top"])
            c["correct"] += o == "correct"
            c["false_fb"] += o == "false fallback"
            c["wrong"] += o == "wrong answer"
    c["decisions_ok"] = c["correct"] + c["oos_ok"]
    c["n"] = c["ins"] + c["oos"]
    return c


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "n/a"


def calibrate(method):
    engine = FAQEngine(method=method, threshold=0.0)
    results = run(engine, load("validation_set.csv"))
    best = None
    print(f"Calibration on validation_set.csv  (method = {method})")
    print("A confidently wrong answer (or answering an out-of-scope question) costs 2x a refusal:")
    print("utility = correct answers + correct refusals - 2 * (wrong answers + out-of-scope leaks)\n")
    print("threshold  correct  wrong  false_fallback  oos_refused  utility")
    for t in [x / 100 for x in range(10, 81, 5)]:
        m = metrics(results, t)
        leaks = m["oos"] - m["oos_ok"]
        utility = m["correct"] + m["oos_ok"] - 2 * (m["wrong"] + leaks)
        print(f"   {t:.2f}     {m['correct']:>4}   {m['wrong']:>4}   {m['false_fb']:>8}        {m['oos_ok']:>5}/{m['oos']}     {utility:>5}")
        if best is None or utility > best[0]:  # on a tie keep the lower threshold (answers more)
            best = (utility, t)
    print(f"\nChosen threshold for '{method}': {best[1]:.2f}  -> set DEFAULT_THRESHOLDS in chatbot/faq_engine.py")


def report(methods):
    rows = load("test_set.csv")
    by_type = defaultdict(int)
    for _, _, t in rows:
        by_type[t] += 1
    print("Test set:", ", ".join(f"{n} {t}" for t, n in by_type.items()), f"= {len(rows)} queries\n")
    summary = []
    for method in methods:
        engine = FAQEngine(method=method)
        thr = engine.threshold
        results = run(engine, rows)
        m = metrics(results, thr)
        print(f"=== {method}  (threshold {thr:.2f}) ===")
        print(f"  top-1 retrieval accuracy : {pct(m['top1'], m['ins'])}")
        print(f"  top-3 retrieval accuracy : {pct(m['top3'], m['ins'])}")
        print(f"  answered correctly       : {pct(m['correct'], m['ins'])}")
        print(f"  wrong answer             : {pct(m['wrong'], m['ins'])}")
        print(f"  false fallback           : {pct(m['false_fb'], m['ins'])}")
        print(f"  out-of-scope refused     : {pct(m['oos_ok'], m['oos'])}")
        print(f"  overall decision accuracy: {pct(m['decisions_ok'], m['n'])}")
        print("  by query type (correct decision):")
        for t in by_type:
            sub = [r for r in results if r["type"] == t]
            ok = sum(outcome(r, thr) in ("correct", "refused (correct)") for r in sub)
            print(f"    {t:<13} {pct(ok, len(sub))}")
        print()
        summary.append((method, m, results, thr))

        with open(os.path.join(HERE, f"results_{method}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["query", "type", "expected", "spell_corrected", "best_match_id", "best_match_question", "score", "top3_ids", "outcome"])
            for r in results:
                t1 = r["top"][0] if r["top"] else {"id": "-", "question": "-"}
                w.writerow([r["query"], r["type"], "|".join(sorted(r["expected"])), r["corrected"], t1["id"], t1["question"],
                            r["score"], " ".join(m_["id"] for m_ in r["top"]), outcome(r, thr)])

    # Error analysis (first method listed) -----------------------------------
    method, m, results, thr = summary[0]
    errors = [(r, outcome(r, thr)) for r in results if outcome(r, thr) not in ("correct", "refused (correct)")]
    with open(os.path.join(HERE, f"errors_{method}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Incorrect responses - {method} (threshold {thr:.2f})\n\n")
        f.write("| Query | Type | Expected | Best match (score) | Outcome |\n|---|---|---|---|---|\n")
        for r, o in errors:
            t1 = r["top"][0] if r["top"] else {"id": "-", "question": "-"}
            f.write(f"| {r['query']} | {r['type']} | {'/'.join(sorted(r['expected']))} | {t1['id']} {t1['question']} ({r['score']:.2f}) | {o} |\n")
    print(f"Wrote evaluation/results_<method>.csv and evaluation/errors_{method}.md ({len(errors)} incorrect)")


if __name__ == "__main__":
    # Keep CLI evaluation queries out of the real unknown-questions log.
    faq_engine.UNKNOWN_LOG = os.path.join(HERE, ".eval_unknown.csv")
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="tfidf", choices=["tfidf", "embeddings", "hybrid", "both", "all"])
    ap.add_argument("--calibrate", action="store_true", help="choose the threshold on the validation set")
    a = ap.parse_args()
    if a.calibrate:
        calibrate("tfidf" if a.method in {"both", "all"} else a.method)
    else:
        if a.method == "both":
            methods = ["tfidf", "embeddings"]
        elif a.method == "all":
            methods = ["tfidf", "embeddings", "hybrid"]
        else:
            methods = [a.method]
        report(methods)

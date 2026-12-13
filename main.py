"""
main.py - command-line interface for the College Helpdesk Chatbot

    python main.py                          # auto: embeddings if available, else TF-IDF
    python main.py --method tfidf           # force the TF-IDF pipeline
    python main.py --threshold 0.6          # stricter confidence threshold
    python main.py --csv path/to/faqs.csv   # use another knowledge base

Streamlit web interface:  streamlit run ui/streamlit_ui.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chatbot.faq_engine import DEFAULT_CSV, SMU_CSV, FAQEngine


def main() -> None:
    ap = argparse.ArgumentParser(description="College Helpdesk Chatbot (CLI)")
    ap.add_argument("--method", default="auto", choices=["auto", "hybrid", "tfidf", "embeddings"])
    ap.add_argument("--threshold", type=float, default=None, help="confidence threshold (0-1)")
    ap.add_argument("--csv", default=DEFAULT_CSV, help="knowledge-base CSV")
    ap.add_argument("--include-smu", action="store_true", help="also load preprocessed SMU_FAQDataset")
    ap.add_argument("--pinecone", action="store_true", help="store/query embeddings in Pinecone (requires PINECONE_API_KEY)")
    args = ap.parse_args()

    try:
        if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0.")
        csv_paths = [args.csv, SMU_CSV] if (args.include_smu and os.path.exists(SMU_CSV)) else args.csv
        engine = FAQEngine(csv_paths, threshold=args.threshold, method=args.method, use_pinecone=args.pinecone)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print("=" * 64)
    print("  College Helpdesk Chatbot")
    print(f"  {len(engine.questions)} FAQs | method: {engine.method} | threshold: {engine.threshold:.2f}")
    if engine.fallback_reason:
        print(f"  note: {engine.fallback_reason}")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 64)

    while True:
        try:
            question = input("\nStudent: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "bye"}:
            print("Assistant: Goodbye! Have a great day.")
            break

        r = engine.ask(question, top_k=4)
        if r["corrections"]:
            fixes = ", ".join(f"{a} -> {b}" for a, b in r["corrections"].items())
            print(f"  (spelling corrected: {fixes})")
        print(f"\nAssistant: {r['answer']}")
        if r["confident"]:
            score_info = f"Similarity: {r['score']:.2f}"
            if r.get("method") == "hybrid" and r.get("semantic_score") is not None and r.get("tfidf_score") is not None:
                score_info += f" (Semantic: {r['semantic_score']:.2f}, TF-IDF: {r['tfidf_score']:.2f})"
            print(f"Category: {r['category']} | {score_info}")
            if r["ambiguous"]:
                print("  (several FAQs match about equally - see the related questions)")
            related = r["top_matches"][1:4]
            if related:
                print("Related questions:")
                for m in related:
                    print(f"  - {m['question']}  [{m['category']}, {m['score']:.2f}]")
        else:
            print(f"Best match was only {r['score']:.2f} (threshold {engine.threshold:.2f}); the question was logged for review.")
            if r["top_matches"]:
                print("Did you mean:")
                for m in r["top_matches"][:3]:
                    print(f"  - {m['question']}  [{m['category']}, {m['score']:.2f}]")


if __name__ == "__main__":
    main()

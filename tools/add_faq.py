"""
Add a question-answer pair to the knowledge base without touching the code.

    python tools/add_faq.py --category Placements \
        --question "Is there a dress code for interviews?" \
        --answer "Formal attire is expected during placement drives."

or just open data/faqs.csv in Excel / a text editor and append a row.
The id (e.g. PLC-12) is generated from the category. Restart the app (or press
"Reload knowledge base" in the Streamlit sidebar) to pick the new row up.
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chatbot.knowledge_base import add_faq, load_faqs  # noqa: E402

CSV_PATH = os.path.join(ROOT, "data", "faqs.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--answer", required=True)
    ap.add_argument("--csv", default=CSV_PATH)
    a = ap.parse_args()

    try:
        new_id = add_faq(a.csv, a.category, a.question, a.answer)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    total = len(load_faqs(a.csv))
    print(f"Added {new_id} ({a.category}). Total FAQs: {total}")


if __name__ == "__main__":
    main()

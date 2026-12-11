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
import csv
import os

CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "faqs.csv")
PREFIX = {"Admissions": "ADM", "Academics": "ACA", "Placements": "PLC",
          "Scholarships": "SCH", "Examinations": "EXM", "Campus Facilities": "CMP"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--answer", required=True)
    ap.add_argument("--csv", default=CSV_PATH)
    a = ap.parse_args()

    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(r["question"].strip().lower() == a.question.strip().lower() for r in rows):
        raise SystemExit("That question already exists in the knowledge base.")
    prefix = PREFIX.get(a.category, a.category[:3].upper())
    n = 1 + max([int(r["id"].split("-")[1]) for r in rows if r["id"].startswith(prefix + "-")] or [0])
    new_id = f"{prefix}-{n:02d}"
    with open(a.csv, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([new_id, a.category, a.question.strip(), a.answer.strip()])
    print(f"Added {new_id} ({a.category}). Total FAQs: {len(rows) + 1}")


if __name__ == "__main__":
    main()

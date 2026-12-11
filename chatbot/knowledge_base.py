"""Safe helpers for maintaining the CSV FAQ knowledge base."""
import csv
import os

CATEGORY_PREFIX = {
    "Admissions": "ADM", "Academics": "ACA", "Placements": "PLC",
    "Scholarships": "SCH", "Examinations": "EXM",
    "Campus Facilities": "CMP",
}

def add_faq(csv_path: str, category: str, question: str, answer: str) -> str:
    """Append a FAQ and return its generated ID; reject incomplete/duplicate rows."""
    category, question, answer = category.strip(), question.strip(), answer.strip()
    if not category or not question or not answer:
        raise ValueError("Category, question and answer are all required.")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not {"id", "category", "question", "answer"}.issubset(fields):
        raise ValueError("FAQ CSV must contain id, category, question and answer columns.")
    if any((r.get("question") or "").strip().casefold() == question.casefold() for r in rows):
        raise ValueError("That question already exists in the knowledge base.")
    prefix = CATEGORY_PREFIX.get(category, "GEN")
    numbers = []
    for row in rows:
        ident = (row.get("id") or "").strip()
        if ident.startswith(prefix + "-"):
            try:
                numbers.append(int(ident.rsplit("-", 1)[1]))
            except ValueError:
                pass
    new_id = f"{prefix}-{max(numbers, default=0) + 1:02d}"
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([new_id, category, question, answer])
    return new_id

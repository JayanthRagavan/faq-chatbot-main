"""Safe helpers for maintaining the CSV FAQ knowledge base (add, edit, delete)."""
import csv
import os

REQUIRED_COLUMNS = ("id", "category", "question", "answer")

CATEGORY_PREFIX = {
    "Admissions": "ADM", "Academics": "ACA", "Placements": "PLC",
    "Scholarships": "SCH", "Examinations": "EXM",
    "Campus Facilities": "CMP",
}


def _validate_fields(category: str, question: str, answer: str) -> tuple[str, str, str]:
    category, question, answer = (category or "").strip(), (question or "").strip(), (answer or "").strip()
    if not category or not question or not answer:
        raise ValueError("Category, question and answer are all required.")
    return category, question, answer


def _read_rows(csv_path: str) -> list[dict[str, str]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not set(REQUIRED_COLUMNS).issubset(fields):
        raise ValueError("FAQ CSV must contain id, category, question and answer columns.")
    return rows


def _write_rows(csv_path: str, rows: list[dict[str, str]]) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_COLUMNS)
        for r in rows:
            writer.writerow([r.get("id", ""), r.get("category", ""), r.get("question", ""), r.get("answer", "")])


def load_faqs(csv_path: str) -> list[dict[str, str]]:
    """Return all FAQ rows from *csv_path* after validating its schema."""
    return _read_rows(csv_path)


def add_faq(csv_path: str, category: str, question: str, answer: str) -> str:
    """Append a FAQ and return its generated ID; reject incomplete/duplicate rows."""
    category, question, answer = _validate_fields(category, question, answer)
    rows = _read_rows(csv_path)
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


def update_faq(csv_path: str, faq_id: str, category: str, question: str, answer: str) -> None:
    """Update an existing FAQ identified by *faq_id*; reject missing IDs or duplicates."""
    faq_id = (faq_id or "").strip()
    if not faq_id:
        raise ValueError("FAQ ID is required.")
    category, question, answer = _validate_fields(category, question, answer)
    rows = _read_rows(csv_path)
    target_idx = next((i for i, r in enumerate(rows) if (r.get("id") or "").strip() == faq_id), None)
    if target_idx is None:
        raise KeyError(f"FAQ ID '{faq_id}' not found.")
    if any(
        i != target_idx and (r.get("question") or "").strip().casefold() == question.casefold()
        for i, r in enumerate(rows)
    ):
        raise ValueError("Another FAQ with that question already exists.")
    rows[target_idx] = {"id": faq_id, "category": category, "question": question, "answer": answer}
    _write_rows(csv_path, rows)


def delete_faq(csv_path: str, faq_id: str) -> None:
    """Delete an existing FAQ identified by *faq_id*."""
    faq_id = (faq_id or "").strip()
    if not faq_id:
        raise ValueError("FAQ ID is required.")
    rows = _read_rows(csv_path)
    new_rows = [r for r in rows if (r.get("id") or "").strip() != faq_id]
    if len(new_rows) == len(rows):
        raise KeyError(f"FAQ ID '{faq_id}' not found.")
    _write_rows(csv_path, new_rows)

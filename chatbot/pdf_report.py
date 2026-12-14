"""
Pure-Python PDF 1.4 generator for Admin RAG Evaluation Reports (zero external deps).
"""

from datetime import datetime
from typing import Any


def _escape_pdf_text(text: str) -> str:
    safe = str(text or "").encode("latin-1", "replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_evaluation_pdf(
    summary: dict[str, Any],
    domains: list[dict[str, Any]],
    eval_metrics: dict[str, Any],
    suggestions: list[dict[str, Any]],
) -> bytes:
    """Build a valid multi-line PDF report summarizing RAG analytics & evaluation."""
    lines: list[str] = [
        "Vidhya AI - College Helpdesk RAG Evaluation Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "-" * 74,
        "1. OVERALL ANALYTICS & RAG METRICS",
        f"Total Queries: {eval_metrics.get('total_queries', 0)}   |   Queries Today: {summary.get('queries_today', 0)}",
        f"Answered Rate: {eval_metrics.get('answered_rate', 0)}%   |   Unanswered: {summary.get('unanswered_queries', 0)}   |   Low Confidence: {summary.get('low_confidence_queries', 0)}",
        f"Avg Confidence: {eval_metrics.get('avg_confidence', 0)}   |   Avg Relevance: {eval_metrics.get('avg_relevance', 0)}   |   Avg Faithfulness: {eval_metrics.get('avg_faithfulness', 0)}",
        f"Avg Latency: {eval_metrics.get('avg_latency_ms', 0)} ms   |   P95 Latency: {eval_metrics.get('p95_latency_ms', 0)} ms",
        f"Manual Eval -> Correct: {eval_metrics.get('manual_counts', {}).get('Correct', 0)}, "
        f"Partially Correct: {eval_metrics.get('manual_counts', {}).get('Partially Correct', 0)}, "
        f"Incorrect: {eval_metrics.get('manual_counts', {}).get('Incorrect', 0)}",
        "",
        "2. DOMAIN-WISE QUERY DISTRIBUTION",
    ]
    for d in domains:
        lines.append(f"  - {d['domain']}: {d['count']} queries ({d['percentage']}%)")

    lines.append("")
    lines.append("3. INCORRECT / UNANSWERED QUERIES & RECOMMENDATIONS")
    if not suggestions:
        lines.append("  No unresolved unanswered or incorrect queries.")
    else:
        for idx, s in enumerate(suggestions[:18], start=1):
            q = str(s.get("original_query", ""))[:65]
            lines.append(
                f"  {idx}. [{s.get('domain', 'General')}] {q} (freq={s.get('frequency', 1)}, status={s.get('answer_status', '')})"
            )
    lines.append("")
    lines.append("Recommendation: Add verified FAQs for the top unanswered/incorrect queries above.")

    # Paginate (~45 lines per page)
    pages_lines = [lines[i : i + 45] for i in range(0, len(lines), 45)] or [["Empty Report"]]
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    page_obj_nums = []
    next_id = 4
    page_entries = []

    for plines in pages_lines:
        content_cmds = ["BT", "/F1 10 Tf", "50 755 Td", "14 TL"]
        for i, ln in enumerate(plines):
            escaped = _escape_pdf_text(ln)
            content_cmds.append(f"({escaped}) Tj" if i == 0 else f"T* ({escaped}) Tj")
        content_cmds.append("ET")
        stream_bytes = "\n".join(content_cmds).encode("latin-1")
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_obj_nums.append(page_id)
        page_entries.append((content_id, page_id, stream_bytes))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_nums)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_nums)} >>\nendobj\n".encode("latin-1"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for cid, pid, stream_bytes in page_entries:
        objects.append(
            f"{cid} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\nendobj\n".encode("latin-1")
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)

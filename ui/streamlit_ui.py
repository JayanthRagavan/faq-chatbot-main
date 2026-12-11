"""
Streamlit chat interface

    streamlit run ui/streamlit_ui.py

Modern chat UI with:
  - Hybrid (Sentence Transformers + TF-IDF), Embeddings, or TF-IDF retrieval
  - Confidence threshold slider and score/category/method badges
  - Spelling correction notices and clickable "Related questions" / "Did you mean"
  - Conversation history, quick-start prompts, clear chat, and CSV transcript export
  - Full FAQ management (Add, Edit, Delete) with validation and instant reload
  - Unknown-question log viewer
"""

import csv
import html
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from chatbot.faq_engine import DEFAULT_CSV, DEFAULT_THRESHOLDS, UNKNOWN_LOG, FAQEngine
from chatbot.knowledge_base import add_faq, delete_faq, load_faqs, update_faq

CATEGORIES = [
    "Admissions",
    "Academics",
    "Placements",
    "Scholarships",
    "Examinations",
    "Campus Facilities",
    "General",
]

SAMPLE_QUESTIONS = [
    "How can I apply for admission?",
    "Are scholarships available?",
    "Can I live in a hostel on campus?",
    "What companies recruit students?",
]

st.set_page_config(page_title="College Helpdesk Chatbot", page_icon="🎓", layout="centered")

st.markdown(
    """
<style>
.badge{display:inline-block;background:#1f4e79;color:#fff;border-radius:12px;padding:2px 10px;font-size:.78em;margin-right:6px;margin-top:4px}
.badge.ok{background:#166534}
.badge.warn{background:#b45309}
.badge.muted{background:#475569}
.meta-line{font-size:.84em;color:#64748b;margin-top:6px}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the knowledge base and model...")
def load_engine(method: str) -> FAQEngine:
    return FAQEngine(method=method)


def submit_question(question: str, engine: FAQEngine, threshold: float) -> None:
    question = (question or "").strip()
    if not question:
        return
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.messages.append({"role": "user", "content": question, "timestamp": now})
    result = engine.ask(question, threshold=threshold)
    st.session_state.messages.append({"role": "bot", "result": result, "timestamp": now})


if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Retrieval Settings")
    method_choice = st.radio(
        "Retrieval method",
        ["auto", "hybrid", "embeddings", "tfidf"],
        help="auto = hybrid (Sentence Transformers + TF-IDF) if available, else TF-IDF",
    )
    engine = load_engine(method_choice)
    if engine.fallback_reason:
        st.warning(engine.fallback_reason)
    threshold = st.slider(
        "Confidence threshold",
        0.0,
        1.0,
        float(DEFAULT_THRESHOLDS[engine.method]),
        0.05,
        help="Answers with a similarity below this are refused.",
    )
    st.caption(
        f"Active: **{engine.method}** · FAQs: **{len(engine.questions)}** · "
        f"Categories: {', '.join(engine.categories_list)}"
    )
    if st.button("🔄 Reload knowledge base", use_container_width=True):
        load_engine.clear()
        st.rerun()

    st.divider()
    st.header("📚 Manage FAQs")
    tab_add, tab_edit, tab_del = st.tabs(["Add", "Edit", "Delete"])

    with tab_add:
        with st.form("add_faq_form", clear_on_submit=True):
            new_category = st.selectbox("Category", CATEGORIES, key="add_cat")
            new_question = st.text_input("Student question", key="add_q")
            new_answer = st.text_area("Answer", key="add_a")
            add_submitted = st.form_submit_button("Add FAQ", use_container_width=True)
        if add_submitted:
            try:
                new_id = add_faq(DEFAULT_CSV, new_category, new_question, new_answer)
                load_engine.clear()
                st.success(f"Added {new_id}.")
                st.rerun()
            except (ValueError, FileNotFoundError) as exc:
                st.error(str(exc))

    try:
        faq_rows = load_faqs(DEFAULT_CSV)
    except (ValueError, FileNotFoundError) as exc:
        faq_rows = []
        st.error(f"Could not read FAQs: {exc}")

    with tab_edit:
        if not faq_rows:
            st.info("No FAQs available to edit.")
        else:
            options = {f"{r['id']} — {r['question'][:45]}": r for r in faq_rows}
            selected_label = st.selectbox("Select FAQ", list(options.keys()), key="edit_select")
            selected_row = options[selected_label]
            cat_idx = CATEGORIES.index(selected_row["category"]) if selected_row["category"] in CATEGORIES else 0
            with st.form("edit_faq_form"):
                edit_cat = st.selectbox("Category", CATEGORIES, index=cat_idx, key="edit_cat")
                edit_q = st.text_input("Question", value=selected_row["question"], key="edit_q")
                edit_a = st.text_area("Answer", value=selected_row["answer"], key="edit_a")
                edit_submitted = st.form_submit_button("Save changes", use_container_width=True)
            if edit_submitted:
                try:
                    update_faq(DEFAULT_CSV, selected_row["id"], edit_cat, edit_q, edit_a)
                    load_engine.clear()
                    st.success(f"Updated {selected_row['id']}.")
                    st.rerun()
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    st.error(str(exc))

    with tab_del:
        if not faq_rows:
            st.info("No FAQs available to delete.")
        else:
            del_options = {f"{r['id']} — {r['question'][:45]}": r["id"] for r in faq_rows}
            del_label = st.selectbox("Select FAQ to delete", list(del_options.keys()), key="del_select")
            confirm_del = st.checkbox("Confirm deletion", key="confirm_del")
            if st.button("🗑️ Delete FAQ", use_container_width=True, disabled=not confirm_del):
                try:
                    target_id = del_options[del_label]
                    delete_faq(DEFAULT_CSV, target_id)
                    load_engine.clear()
                    st.success(f"Deleted {target_id}.")
                    st.rerun()
                except (ValueError, KeyError, FileNotFoundError) as exc:
                    st.error(str(exc))

    st.divider()
    st.header("🔍 Unknown Questions")
    st.caption("Questions below the confidence threshold — candidates for new FAQs.")
    if os.path.exists(UNKNOWN_LOG) and os.path.getsize(UNKNOWN_LOG) > 0:
        log_df = pd.read_csv(UNKNOWN_LOG)
        if log_df.empty:
            st.info("Nothing logged yet.")
        else:
            st.dataframe(log_df, use_container_width=True, hide_index=True)
    else:
        st.info("Nothing logged yet.")
    if st.button("🗑️ Clear log", use_container_width=True):
        with open(UNKNOWN_LOG, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestamp", "question", "best_score"])
        st.rerun()

# ---------------------------------------------------------------- main area
st.title("🎓 College Helpdesk Assistant")
st.caption("Ask about admissions, academics, placements, scholarships, examinations or campus facilities.")

if not st.session_state.messages:
    st.info("Try one of the sample questions below, or type your own question at the bottom.")
    cols = st.columns(2)
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        if cols[idx % 2].button(sample, key=f"sample_{idx}", use_container_width=True):
            submit_question(sample, engine, threshold)
            st.rerun()

for msg_idx, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    else:
        result = msg["result"]
        e = html.escape
        with st.chat_message("assistant"):
            st.write(result["answer"])
            if result["confident"]:
                badges = (
                    f'<span class="badge ok">{e(result["category"])}</span>'
                    f'<span class="badge">Similarity {result["score"]:.2f}</span>'
                    f'<span class="badge muted">{e(result.get("method", engine.method))}</span>'
                )
                if result.get("method") == "hybrid" and result.get("semantic_score") is not None:
                    badges += (
                        f'<span class="badge muted">'
                        f'Semantic {result["semantic_score"]:.2f} · TF-IDF {result["tfidf_score"]:.2f}'
                        f"</span>"
                    )
                if result["ambiguous"]:
                    badges += '<span class="badge warn">Ambiguous - see related questions</span>'
            else:
                badges = (
                    f'<span class="badge warn">Fallback</span>'
                    f'<span class="badge warn">Best score {result["score"]:.2f}</span>'
                    f'<span class="badge muted">{e(result.get("method", engine.method))}</span>'
                )
            st.markdown(badges, unsafe_allow_html=True)

            if result["corrections"]:
                fixes = ", ".join(f"{e(a)} → {e(b)}" for a, b in result["corrections"].items())
                st.markdown(f'<div class="meta-line">✏️ Spelling corrected: {fixes}</div>', unsafe_allow_html=True)

            related = result["top_matches"] if not result["confident"] else result["top_matches"][1:]
            if related:
                label = "Related questions:" if result["confident"] else "Did you mean:"
                st.caption(label)
                for rel_idx, m in enumerate(related):
                    btn_label = f"{m['question']} ({m['category']}, {m['score']:.2f})"
                    if st.button(btn_label, key=f"rel_{msg_idx}_{rel_idx}", use_container_width=True):
                        submit_question(m["question"], engine, threshold)
                        st.rerun()

if st.session_state.messages:
    st.divider()
    transcript = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            transcript.append(
                {
                    "timestamp": msg.get("timestamp", ""),
                    "role": "Student",
                    "message": msg["content"],
                    "category": "",
                    "similarity": "",
                    "method": "",
                }
            )
        else:
            r = msg["result"]
            transcript.append(
                {
                    "timestamp": msg.get("timestamp", ""),
                    "role": "Assistant",
                    "message": r["answer"],
                    "category": r["category"] or "",
                    "similarity": r["score"],
                    "method": r.get("method", ""),
                }
            )
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download chat transcript (CSV)",
            pd.DataFrame(transcript).to_csv(index=False).encode("utf-8"),
            "chat_transcript.csv",
            "text/csv",
            use_container_width=True,
        )
    with c2:
        if st.button("🧹 Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

if user_input := st.chat_input("Type your question here..."):
    submit_question(user_input, engine, threshold)
    st.rerun()

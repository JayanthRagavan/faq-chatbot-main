"""
Streamlit chat interface

    streamlit run ui/streamlit_ui.py

Shows, for every reply: the answer, the category, the similarity score, the
spelling corrections applied and the top-3 related questions. The sidebar lets
you change the retrieval method and confidence threshold live, reload the
knowledge base after editing data/faqs.csv, and inspect the unknown-question log.
"""

import csv
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from chatbot.faq_engine import DEFAULT_THRESHOLDS, UNKNOWN_LOG, FAQEngine, DEFAULT_CSV
from chatbot.knowledge_base import add_faq

st.set_page_config(page_title="College Helpdesk Chatbot", page_icon="🎓", layout="centered")

st.markdown("""
<style>
.user-bubble{background:#DCF8C6;border-radius:12px 12px 2px 12px;padding:10px 14px;margin:6px 0 6px 20%;text-align:right;color:#000}
.bot-bubble{background:#F1F0F0;border-radius:12px 12px 12px 2px;padding:10px 14px;margin:6px 20% 6px 0;color:#000}
.meta{font-size:.8em;color:#555;margin-top:6px}
.badge{display:inline-block;background:#1f4e79;color:#fff;border-radius:10px;padding:1px 9px;font-size:.78em;margin-right:6px}
.badge.warn{background:#b45309}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the knowledge base and model...")
def load_engine(method: str) -> FAQEngine:
    return FAQEngine(method=method)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    method_choice = st.radio("Retrieval method", ["auto", "tfidf", "embeddings"],
                             help="auto = sentence embeddings if available, otherwise TF-IDF")
    engine = load_engine(method_choice)
    if engine.fallback_reason:
        st.warning(engine.fallback_reason)
    threshold = st.slider("Confidence threshold", 0.0, 1.0, float(DEFAULT_THRESHOLDS[engine.method]), 0.05,
                          help="Answers with a similarity below this are refused.")
    st.caption(f"Method in use: **{engine.method}** · FAQs: **{len(engine.questions)}** · "
               f"Categories: {', '.join(engine.categories_list)}")
    if st.button("🔄 Reload knowledge base"):
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.header("➕ Manage FAQs")
    with st.form("add_faq_form", clear_on_submit=True):
        new_category = st.selectbox("Category", ["Admissions", "Academics", "Placements", "Scholarships", "Examinations", "Campus Facilities", "General"])
        new_question = st.text_input("Student question")
        new_answer = st.text_area("Answer")
        add_submitted = st.form_submit_button("Add FAQ")
    if add_submitted:
        try:
            new_id = add_faq(DEFAULT_CSV, new_category, new_question, new_answer)
            st.success(f"Added {new_id}. Reload the knowledge base to use it.")
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))

    st.divider()
    st.header("🔍 Unknown questions")
    st.caption("Questions the bot could not answer confidently - candidates for new FAQs.")
    if os.path.exists(UNKNOWN_LOG) and os.path.getsize(UNKNOWN_LOG) > 0:
        log_df = pd.read_csv(UNKNOWN_LOG)
        if log_df.empty:
            st.info("Nothing logged yet.")
        else:
            st.dataframe(log_df, use_container_width=True, hide_index=True)
    else:
        st.info("Nothing logged yet.")
    if st.button("🗑️ Clear log"):
        with open(UNKNOWN_LOG, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestamp", "question", "best_score"])
        st.rerun()

# ---------------------------------------------------------------- main area
st.title("🎓 College Helpdesk Assistant")
st.caption("Ask about admissions, academics, placements, scholarships, examinations or campus facilities.")
st.info("This demo uses the sample FAQ dataset. Replace it with verified information from your college before deployment.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def bot_html(result: dict) -> str:
    e = html.escape
    if result["confident"]:
        head = (f'<span class="badge">{e(result["category"])}</span>'
                f'<span class="badge">Similarity {result["score"]:.2f}</span>')
        if result["ambiguous"]:
            head += '<span class="badge warn">Ambiguous - see related questions</span>'
    else:
        head = f'<span class="badge warn">Fallback</span><span class="badge warn">Best score {result["score"]:.2f}</span>'
    extra = ""
    if result["corrections"]:
        extra += '<div class="meta">✏️ Spelling corrected: ' + ", ".join(f"{e(a)} → {e(b)}" for a, b in result["corrections"].items()) + "</div>"
    related = result["top_matches"] if not result["confident"] else result["top_matches"][1:]
    if related:
        label = "Related questions" if result["confident"] else "Did you mean"
        items = "".join(f"<li>{e(m['question'])} <i>({e(m['category'])}, {m['score']:.2f})</i></li>" for m in related)
        extra += f'<div class="meta">{label}:<ul style="margin:2px 0 0 18px">{items}</ul></div>'
    return f'<div class="bot-bubble">🤖 {e(result["answer"])}<div class="meta">{head}</div>{extra}</div>'


for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">🧑‍🎓 {html.escape(msg["content"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown(bot_html(msg["result"]), unsafe_allow_html=True)

if st.session_state.messages:
    transcript = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            transcript.append({"role": "Student", "message": msg["content"]})
        else:
            result = msg["result"]
            transcript.append({"role": "Assistant", "message": result["answer"], "category": result["category"] or "", "similarity": result["score"]})
    st.download_button("⬇️ Download chat transcript (CSV)", pd.DataFrame(transcript).to_csv(index=False).encode("utf-8"), "chat_transcript.csv", "text/csv")
    if st.button("🧹 Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if user_input := st.chat_input("Type your question here..."):
    user_input = user_input.strip()
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.messages.append({"role": "bot", "result": engine.ask(user_input, threshold=threshold)})
        st.rerun()

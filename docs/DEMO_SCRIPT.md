# 3-5 minute demo script (record your own screen)

The assignment requires a demo video; it must be recorded by you. Suggested flow:

1. **(0:00)** Problem in one sentence: automate college queries, detect unanswerable ones.
2. **(0:30)** Show `data/faqs.csv`: 70 FAQs, 6 categories, `id/category/question/answer`.
3. **(1:00)** `streamlit run ui/streamlit_ui.py`. Ask: *"What companys recruit students from this college?"* (spelling fix, category, score, related questions).
4. **(1:45)** Ask *"Can you book a flight ticket for me?"* (fallback, "did you mean", logged in sidebar). Ask *"hostel"* (ambiguous).
5. **(2:15)** Move the threshold slider; repeat a borderline question to show the effect.
6. **(2:45)** Add a FAQ with `tools/add_faq.py`, press *Reload knowledge base*, ask it.
7. **(3:15)** Architecture: spell correction -> preprocessing -> TF-IDF / embeddings -> cosine top-3 -> threshold + coverage guard.
8. **(4:00)** `python evaluation/evaluate.py --method both`: explain top-1/top-3, false fallbacks, error analysis and the limitations.

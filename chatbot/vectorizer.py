"""
TF-IDF Vectorization Module

What is TF-IDF?
  TF  (Term Frequency)     = how often a word appears in a document
  IDF (Inverse Doc Freq.)  = how rare the word is across all documents
  TF-IDF score = TF × IDF  → high score means the word is important *and* rare

We fit TfidfVectorizer on the preprocessed FAQ questions so every question
becomes a numeric vector. When the user asks something, we transform their
preprocessed input into the same vector space and compare with cosine similarity.

Public API:
  build_tfidf(preprocessed_questions: list[str])
      -> (TfidfVectorizer, scipy.sparse matrix)

  transform_query(vectorizer, query: str)
      -> scipy.sparse matrix  (1 × n_features)
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def build_tfidf(preprocessed_questions: list[str]):
    """
    Fit a hybrid word + character TF-IDF vectorizer on *preprocessed_questions*
    and return both the fitted vectorizer and the resulting document-term matrix.
    """
    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ],
        transformer_weights={"word": 0.75, "char": 0.25},
    )
    tfidf_matrix = vectorizer.fit_transform(preprocessed_questions)
    return vectorizer, tfidf_matrix


def transform_query(vectorizer, query: str):
    """
    Transform a single preprocessed *query* string into the same
    TF-IDF vector space as the FAQ matrix.
    """
    return vectorizer.transform([query])


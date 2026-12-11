"""
NLP preprocessing module

Pipeline (applied in order):
  1. Lowercase
  2. Punctuation removal    (keep only letters)
  3. Synonym normalization  (tuition->fees, course->program, college->university ...)
  4. Tokenization           (nltk word_tokenize)
  5. Stop-word removal      (English stop-words)
  6. Lemmatization          (WordNetLemmatizer)

Spelling correction is a separate step (chatbot/spellcheck.py) because it needs
the knowledge-base vocabulary; the engine runs it *before* this pipeline.

Robustness: if the NLTK data packages cannot be downloaded (offline machine,
locked-down network) every step falls back to a built-in equivalent
(regex tokenizer, scikit-learn stop-word list, rule-based lemmatizer), so the
chatbot still starts.

Public API:
  preprocess(text: str) -> str
  tokenize(text: str)   -> list[str]      (lower-case alphabetic tokens)
"""

import re

import nltk
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------------------------
# Synonym dictionary – extend as needed (maps variants to one canonical word)
# ---------------------------------------------------------------------------
SYNONYMS: dict[str, str] = {
    "tuition": "fee",
    "fees": "fee",
    "course": "program",
    "courses": "programs",
    "programme": "program",
    "programmes": "programs",
    "degree": "program",
    "degrees": "programs",
    "lecturer": "professor",
    "lecturers": "professors",
    "teacher": "professor",
    "teachers": "professors",
    "uni": "university",
    "college": "university",
    "campus": "campus",
    "enroll": "apply",
    "enrol": "apply",
    "enrollment": "admission",
    "enrolment": "admission",
    "register": "apply",
    "registration": "admission",
    "dorm": "housing",
    "dormitory": "housing",
    "hostel": "housing",
    "accommodation": "housing",
    "class": "program",
    "classes": "programs",
    "grade": "result",
    "grades": "results",
    "marks": "result",
    "exam": "examination",
    "exams": "examinations",
    "test": "examination",
    "job": "placement",
    "jobs": "placements",
    "recruit": "placement",
    "recruiters": "placement",
    "recruiter": "placement",
    "companies": "company",
    "hiring": "placement",
    "package": "salary",
    "ctc": "salary",
    "bursary": "scholarship",
    "financial": "scholarship",
    "aid": "scholarship",
    "wifi": "wifi",
    "canteen": "cafeteria",
    "mess": "cafeteria",
    "cgpa": "gpa",
    "cutoff": "minimum",
    # --- everyday wording -> the words the FAQs use ---
    "qualification": "requirement",
    "qualifications": "requirements",
    "eligibility": "requirement",
    "eligible": "requirement",
    "criteria": "requirement",
    "join": "admission",
    "admitted": "admission",
    "admit": "admission",
    "enter": "admission",
    "eat": "cafeteria",
    "food": "cafeteria",
    "lunch": "cafeteria",
    "stay": "housing",
    "live": "housing",
    "room": "housing",
    "rooms": "housing",
    "recheck": "revaluation",
    "rechecking": "revaluation",
    "recorrection": "revaluation",
    "retotaling": "revaluation",
    "internet": "wifi",
    "gymnasium": "gym",
    "workout": "gym",
    "fitness": "gym",
    "grant": "scholarship",
    "stipend": "scholarship",
    "firm": "company",
    "firms": "company",
    "coaching": "training",
    "preparation": "training",
    "doctor": "medical",
    "clinic": "medical",
    "hospital": "medical",
    "salary": "salary",
    "call": "contact",
    "phone": "contact",
    "email": "contact",
    "deadline": "date",
    "timing": "timings",
    "timetable": "calendar",
    "schedule": "calendar",
    "declared": "announced",
    "published": "announced",
    "bachelor": "undergraduate",
    "bachelors": "undergraduate",
    "btech": "undergraduate",
    "masters": "postgraduate",
    "mtech": "postgraduate",
    "admitcard": "hall",
    "marksheet": "mark",
    "duplicate": "copy",
    "cheating": "malpractice",
    "backlog": "supplementary",
    "backlogs": "supplementary",
    "arrear": "supplementary",
    "arrears": "supplementary",
    "loan": "loan",
    "interview": "interview",
}

# ---------------------------------------------------------------------------
# NLTK resources – try to download once; fall back silently if impossible
# ---------------------------------------------------------------------------
_NLTK_RESOURCES = {
    "tokenizers/punkt_tab": "punkt_tab",
    "corpora/stopwords": "stopwords",
    "corpora/wordnet": "wordnet",
}
_available = {}
import contextlib
import io

for _path, _name in _NLTK_RESOURCES.items():
    try:
        nltk.data.find(_path)
        _available[_name] = True
    except LookupError:
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                _available[_name] = bool(nltk.download(_name, quiet=True))
        except Exception:  # network blocked, proxy error, ...
            _available[_name] = False

# Stop-words ---------------------------------------------------------------
_stop_words = set(ENGLISH_STOP_WORDS)
if _available.get("stopwords"):
    try:
        from nltk.corpus import stopwords

        _stop_words = set(stopwords.words("english"))
    except Exception:
        _stop_words = set(ENGLISH_STOP_WORDS)

# Words that look like stop-words but carry meaning in this domain.
_stop_words -= {"fee", "fees", "back", "full", "system", "bill", "after", "before"}

# Lemmatizer ---------------------------------------------------------------
_wordnet_ok = False
if _available.get("wordnet"):
    try:
        from nltk.stem import WordNetLemmatizer

        _lemmatizer = WordNetLemmatizer()
        _lemmatizer.lemmatize("tests")  # forces the corpus to load
        _wordnet_ok = True
    except Exception:
        _wordnet_ok = False

_NO_STRIP = {"campus", "bus", "gas", "class", "process", "address", "pass", "business", "status"}


def _lemmatize(token: str) -> str:
    """WordNet lemma if available, otherwise a small rule-based singulariser."""
    if _wordnet_ok:
        return _lemmatizer.lemmatize(token)
    if token in _NO_STRIP or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case alphabetic tokens (used by the spell-checker and TF-IDF)."""
    return re.findall(r"[a-z]+", text.lower())


def _word_tokenize(text: str) -> list[str]:
    if _available.get("punkt_tab"):
        try:
            from nltk.tokenize import word_tokenize

            return word_tokenize(text)
        except Exception:
            pass
    return text.split()


def _normalize_synonyms(text: str) -> str:
    """Replace each synonym token with its canonical form."""
    return " ".join(SYNONYMS.get(w, w) for w in text.split())


def preprocess(text: str) -> str:
    """Return the cleaned, space-joined, lemmatized tokens of *text*."""
    text = text.lower()                           # 1. lowercase
    text = re.sub(r"\bwi-fi\b", "wifi", text)     # preserve hyphenated Wi-Fi
    text = re.sub(r"[^a-z\s]", " ", text)         # 2. punctuation / digits -> space
    text = _normalize_synonyms(text)              # 3. synonyms (surface form)
    tokens = _word_tokenize(text)                 # 4. tokenize
    tokens = [t for t in tokens if t.isalpha() and t not in _stop_words]  # 5. stop-words
    tokens = [SYNONYMS.get(_lemmatize(t), _lemmatize(t)) for t in tokens]  # 6. lemmatize + canonicalize
    return " ".join(tokens)

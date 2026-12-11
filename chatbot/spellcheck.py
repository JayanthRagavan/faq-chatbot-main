"""
Spelling correction against the knowledge-base vocabulary.

Students make typos ("scholarsip", "placment", "hostal"). Before retrieval each
word that is NOT known is replaced by the closest known word, if one is close
enough. "Known" means: it appears in the FAQ questions/answers, it is a
stop-word, or it is a synonym key. Everything else (e.g. "flight") is left
alone, so off-topic questions are not forced onto FAQ words.

"Known" also includes a general English dictionary (pyspellchecker) when it is
installed, so valid words that merely are not in the FAQs ("stay", "internet")
are never "corrected" into FAQ words.

Method: difflib similarity ratio (edit-distance style), restricted to words
that start with the same letter and to words of 4+ letters, because very short
words are too ambiguous to fix safely.

Public API:
  SpellCorrector(texts, extra_words=())
      .correct(text) -> (corrected_text, {original: replacement})
"""

import difflib
import re
from collections import Counter

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:  # optional: general English dictionary
    from spellchecker import SpellChecker

    _ENGLISH = set(SpellChecker().word_frequency.dictionary)
except Exception:  # not installed
    _ENGLISH = set()


class SpellCorrector:
    def __init__(self, texts, extra_words=(), cutoff: float = 0.75, min_length: int = 4):
        self.cutoff = cutoff
        self.min_length = min_length
        self.freq = Counter(w for t in texts for w in re.findall(r"[a-z]+", t.lower()))
        self.known = set(self.freq) | set(ENGLISH_STOP_WORDS) | set(extra_words) | _ENGLISH
        # Candidate words, grouped by first letter to keep the search small.
        self._by_letter: dict[str, list[str]] = {}
        self._short_by_letter: dict[str, list[str]] = {}
        self._all_long: list[str] = []
        for w in self.freq:
            if len(w) >= min_length:
                self._by_letter.setdefault(w[0], []).append(w)
                self._all_long.append(w)
            elif len(w) == 3:
                self._short_by_letter.setdefault(w[0], []).append(w)

    def _pick_best(self, word: str, candidates: list[str], cutoff: float) -> str | None:
        close = difflib.get_close_matches(word, candidates, n=3, cutoff=cutoff)
        if not close:
            return None
        return max(close, key=lambda c: (round(difflib.SequenceMatcher(None, word, c).ratio(), 2), self.freq[c]))

    def _fix_word(self, word: str) -> str:
        if word in self.known:
            return word
        if len(word) == 3:
            # Allow safe 1-char typo fixes for 3-letter domain words (e.g. "gim" -> "gym")
            return self._pick_best(word, self._short_by_letter.get(word[0], []), cutoff=0.66) or word
        if len(word) < self.min_length:
            return word
        best = self._pick_best(word, self._by_letter.get(word[0], []), cutoff=self.cutoff)
        if best:
            return best
        # Stricter fallback across all KB words in case the first letter was mistyped
        return self._pick_best(word, self._all_long, cutoff=max(self.cutoff + 0.08, 0.84)) or word

    def correct(self, text: str):
        changes: dict[str, str] = {}

        def repl(match):
            w = match.group(0)
            fixed = self._fix_word(w.lower())
            if fixed != w.lower():
                changes[w] = fixed
                return fixed
            return w

        return re.sub(r"[A-Za-z]+", repl, text), changes

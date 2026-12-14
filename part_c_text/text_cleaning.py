"""Deterministic SMS text cleaning shared by the notebook and the GUI.

The cleaning steps required by the project are applied here:
lowercasing, removing HTML tags, URLs, punctuation, numbers and English
stopwords.  Keeping this in a small module lets the saved scikit-learn
pipeline reference a real, importable function instead of a lambda, so the
GUI can load the model and feed raw text directly.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_EMAIL = re.compile(r"\S+@\S+")
_NON_LETTER = re.compile(r"[^a-z]+")


def clean_text(text):
    """Lowercase, strip HTML/URLs/emails, remove punctuation, numbers and stopwords."""
    text = "" if text is None else str(text)
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = text.lower()
    text = _NON_LETTER.sub(" ", text)
    tokens = [
        token
        for token in text.split()
        if len(token) > 1 and token not in ENGLISH_STOP_WORDS
    ]
    return " ".join(tokens)


def clean_texts(texts):
    """Vector-friendly wrapper so the cleaner can sit inside a sklearn pipeline."""
    return [clean_text(text) for text in texts]

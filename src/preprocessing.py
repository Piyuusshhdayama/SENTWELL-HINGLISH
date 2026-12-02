import re
import unicodedata

def clean_text(text):
    """Light cleaning: preserve words, negation, Hinglish and meaningful punctuation."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower().strip()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\s+", " ", text)
    # Keep letters, digits, apostrophes and common expressive punctuation.
    # \u0900-\u097F is the Devanagari block: Python's \w misses its vowel signs,
    # which would otherwise split Hindi words into single letters.
    text = re.sub(r"[^\w\s'!?.,\-\u0900-\u097F]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()

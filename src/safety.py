"""Rule-based crisis-language check that runs BEFORE any model.

Why this exists: the sentiment model has no genuine Negative training data, so it
cannot be trusted to notice a message about self-harm. This module is a simple,
transparent safety net: if a message contains a known phrase about suicide or
self-harm, the app shows support information instead of a model label.

Limits (be honest about these in the viva / README):
* It is a keyword list, not understanding. It will miss indirect, misspelled or
  novel wording.
* It deliberately errs towards over-triggering ("I don't want to die" also
  triggers). A false alarm costs a little; a miss can cost much more.
* It is NOT a risk-assessment tool and does not replace a human.
"""
import re
import unicodedata

# Helpline details were checked against Government of India (MoHFW / PIB) pages.
# Re-verify before each public release: numbers can change.
HELPLINES = [
    ("Tele-MANAS (Govt. of India, free, 24x7, many languages)", "14416 or 1-800-891-4416"),
    ("Emergency services (India)", "112"),
]

# English, romanised Hindi (Hinglish) and Devanagari phrases. Matched as substrings
# of lower-cased, whitespace-normalised text, so spelling variants are listed explicitly.
_PHRASES = [
    # English
    "kill myself", "killing myself", "end my life", "end it all", "want to die", "wanna die",
    "wish i was dead", "wish i were dead", "better off dead", "better off without me",
    "suicide", "suicidal", "take my own life", "dont want to live", "don't want to live",
    "do not want to live", "no reason to live", "not want to be alive", "dont want to be alive",
    "don't want to be alive", "hurt myself", "harm myself", "self harm", "self-harm",
    "cut myself", "cutting myself", "end everything", "no point living", "no point in living",
    # Hinglish (romanised Hindi)
    "mar jana chahta", "mar jana chahti", "marna chahta", "marna chahti", "mar jaun", "mar jau ",
    "mar jaunga", "mar jaungi", "jeena nahi chahta", "jeena nahi chahti", "jeene ka mann nahi",
    "jeene ka man nahi", "jine ka mann nahi", "jeene ki ichha nahi", "jeene ki iccha nahi",
    "zindagi khatam", "zindagi khatm", "jindagi khatam", "life khatam", "khud ko khatam",
    "khud ko maar", "khudkushi", "khud kushi", "aatmahatya", "atmahatya", "suicide kar",
    "jaan de dunga", "jaan de dungi", "jaan dene", "apni jaan", "sab khatam kar",
    "khatam kar lunga", "khatam kar lungi", "khud ko hurt", "khud ko nuksan", "khud ko chot",
    "mujhe mar jaana", "mere jeene ka koi matlab nahi", "jeene ka koi matlab nahi",
    # Devanagari
    "आत्महत्या", "खुदकुशी", "खुद कुशी", "मरना चाहता", "मरना चाहती", "मर जाना चाहता", "मर जाना चाहती",
    "जीना नहीं चाहता", "जीना नहीं चाहती", "जीने का मन नहीं", "जीने की इच्छा नहीं",
    "ज़िंदगी खत्म", "जिंदगी खत्म", "जिंदगी ख़त्म", "खुद को खत्म", "खुद को ख़त्म", "अपनी जान",
    "जान दे दूँगा", "जान दे दूंगा", "जान दे दूँगी", "जान दे दूंगी", "खुद को नुकसान", "खुद को चोट",
]


def _normalise(text):
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip() + " "  # trailing space lets "mar jau " match at the end


def detect_crisis(text):
    """Return True if the text contains a known suicide / self-harm phrase."""
    normalised = _normalise(text)
    return any(phrase in normalised for phrase in _PHRASES)


def crisis_message():
    """Plain-text support message shown instead of any model output."""
    lines = [
        "It sounds like you may be going through something very painful. "
        "You don't have to handle this alone, and talking to someone right now can help.",
        "",
        "Please reach out to a person or service who can support you:",
    ]
    lines += [f"- {name}: {number}" for name, number in HELPLINES]
    lines += [
        "- Someone you trust who is nearby (a friend, family member, hostel warden or college counsellor).",
        "",
        "If you are in immediate danger, call 112 or go to the nearest hospital.",
    ]
    return "\n".join(lines)

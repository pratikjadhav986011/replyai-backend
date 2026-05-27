"""Heuristic language detection.

Identifies the *register* the conversation is in so the model can reply
in the same style. Specifically tuned for Indian users who code-switch
between English, Hinglish, Marathi (Devanagari), and Marathi written
in English letters (Marathi-Hinglish).

Sub-millisecond — no ML, no network. Pure pattern matching on a small
hand-curated wordlist plus Unicode block detection.
"""
from __future__ import annotations

import re
from typing import Literal

LanguageStyle = Literal[
    "english",
    "hinglish",            # Hindi written in English letters
    "marathi_hinglish",    # Marathi written in English letters (the user's case)
    "hindi_devanagari",
    "marathi_devanagari",
    "mixed",               # Multiple languages roughly equal
    "unknown",
]

# ────────────────────────────────────────────────────────────────────────────
# Marker wordlists — common words that signal each language
# ────────────────────────────────────────────────────────────────────────────

# Marathi words written in English letters. Distinguishing markers (NOT
# shared with Hindi).
MARATHI_HINGLISH_MARKERS = {
    "ahes", "ahe", "ahet", "ahot", "ahota",
    "kay", "kasa", "kase", "kashi", "kasey",
    "kuthe", "kuthay", "kuthun",
    "jevan", "jevlas", "jevle", "jevli", "jevtos", "jevte",
    "ghari", "gharat", "gharala",
    "yetoy", "yetes", "yetey", "yetey ka", "yet aahe", "yetey",
    "jato", "jate", "jatos", "jates", "jail", "jaila", "jaicha",
    "kelas", "kele", "keli", "kelay",
    "mhanto", "mhantos", "mhante", "mhantes",
    "tula", "tula ka", "tu kashi", "tu ka",
    "mi", "tu", "te", "ti", "amhi", "tumhi",
    "khup", "thoda", "thodi",
    "naka", "nako", "naho",
    "majhya", "tujhya", "tyacha", "ticha",
    "vatte", "vatla", "vatla ka",
    "baghu", "baghto", "baghte", "bagh",
    "dakhav", "dakhva", "dakhavla",
    "cha", "che", "chi", "chya", "tya",
    "lavkar", "lavakar",
    "samaj", "samajla", "samajli",
    "pn", "pan",  # 'pn'/'pan' = "but" in Marathi
    "houn", "hoeel", "hotay",
}

# Hinglish words. Some overlap with Marathi-Hinglish ("hai", "kya") but in
# Marathi's case those would coexist with Marathi markers above.
HINGLISH_MARKERS = {
    "hai", "hain", "ho", "hoga", "hogi", "tha", "thi", "the",
    "kya", "kaha", "kahan", "kaise", "kab", "kyu", "kyun",
    "main", "mein", "mera", "meri", "tera", "teri", "tum", "tumhe", "humhe",
    "hum", "aap", "wo", "yeh", "ye",
    "karo", "karu", "karega", "karegi", "karta", "karti",
    "abhi", "kal", "aaj", "rat",
    "nahi", "nai", "haan", "han",
    "bhi", "bhai", "yaar", "didi",
    "achha", "accha", "thik", "theek", "sahi",
    "bata", "batao", "batayi",
    "samjha", "samjhi",
    "matlab", "kuch", "kuchh",
    "mast", "masth",
    "raha", "rahi", "rahe",
}

# Devanagari Unicode blocks for Hindi & Marathi
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Common Marathi-only Devanagari words (when Devanagari is detected,
# these signal Marathi specifically vs Hindi).
MARATHI_DEVANAGARI_MARKERS = ["आहे", "आहेस", "आहेत", "नाही", "काय", "कुठे", "मी", "तू"]


def _tokenize(text: str) -> list[str]:
    """Lowercase + split on whitespace + strip punctuation."""
    return re.findall(r"[A-Za-z\u0900-\u097F]+", text.lower())


def _count_hits(tokens: list[str], markers: set[str]) -> int:
    return sum(1 for t in tokens if t in markers)


def detect_language(text: str) -> LanguageStyle:
    """Detect the dominant language style of a single message."""
    if not text or not text.strip():
        return "unknown"

    tokens = _tokenize(text)
    if not tokens:
        return "unknown"

    # 1. Devanagari script
    has_devanagari = bool(DEVANAGARI_RE.search(text))
    if has_devanagari:
        for marker in MARATHI_DEVANAGARI_MARKERS:
            if marker in text:
                return "marathi_devanagari"
        return "hindi_devanagari"

    # 2. Romanized Indian languages
    marathi_hits = _count_hits(tokens, MARATHI_HINGLISH_MARKERS)
    hinglish_hits = _count_hits(tokens, HINGLISH_MARKERS)
    total = len(tokens)

    if total == 0:
        return "unknown"

    # If Marathi-specific markers are present, classify as Marathi-Hinglish even
    # if some Hinglish markers also appear (Marathi speakers code-switch).
    if marathi_hits >= 1 and marathi_hits >= hinglish_hits * 0.5:
        return "marathi_hinglish"

    if hinglish_hits >= 1:
        return "hinglish"

    return "english"


def detect_conversation_language(messages: list[str]) -> LanguageStyle:
    """Detect the dominant style across a conversation slice.

    Counts per-message classifications and returns the mode. Returns
    'mixed' if no single style dominates.
    """
    if not messages:
        return "unknown"

    counts: dict[LanguageStyle, int] = {}
    for m in messages:
        lang = detect_language(m)
        if lang == "unknown":
            continue
        counts[lang] = counts.get(lang, 0) + 1

    if not counts:
        return "unknown"

    sorted_counts = sorted(counts.items(), key=lambda kv: -kv[1])
    top, top_count = sorted_counts[0]
    total = sum(counts.values())

    # Top is dominant if it's >= 60% of classified messages
    if top_count / total >= 0.6:
        return top
    return "mixed"


# ────────────────────────────────────────────────────────────────────────────
# Prompt guidance per detected style
# ────────────────────────────────────────────────────────────────────────────

LANGUAGE_GUIDE: dict[LanguageStyle, str] = {
    "english": "Reply in natural conversational English.",
    "hinglish": (
        "Reply in Hinglish — Hindi written in English letters. Match their "
        "code-switching naturally. Don't translate to pure English or pure Hindi."
    ),
    "marathi_hinglish": (
        "Reply in Marathi written in English letters (Marathi-Hinglish). "
        "Use natural Marathi conversational words like 'ahe', 'ahes', 'kay', "
        "'kuthe', 'kelas', 'jhala', 'mhanto'. Match their casual texting style. "
        "Do NOT translate to English. Do NOT use Devanagari script. "
        "Example tone: 'kay re, kuthe ahes?', 'ho ho yetoy 5 min madhe'."
    ),
    "hindi_devanagari": (
        "Reply in Hindi using Devanagari script (देवनागरी). Natural conversational tone."
    ),
    "marathi_devanagari": (
        "Reply in Marathi using Devanagari script (देवनागरी). Natural conversational tone."
    ),
    "mixed": (
        "The conversation mixes languages. Match their primary language and "
        "code-switch the same way they do."
    ),
    "unknown": "Match the language of the incoming message.",
}


def language_block(detected: LanguageStyle, locked: LanguageStyle | None) -> str:
    """Build the language guidance prompt block.

    If `locked` is set, it overrides the auto-detected style.
    """
    effective = locked if locked and locked != "unknown" else detected
    guide = LANGUAGE_GUIDE.get(effective, LANGUAGE_GUIDE["unknown"])
    label = effective.replace("_", " ")
    return f"LANGUAGE ({label}):\n  {guide}\n"

"""Slang dictionary + few-shot examples for Indian texting culture.

When the language detector identifies Marathi-Hinglish or Hinglish, we
inject a small number of high-quality real-text examples into the prompt.
Few-shot examples dramatically improve output quality for non-English
texting styles where the model's training data is thinner.

Also clarifies emoji semantics in Indian/casual context (😭 = laugh, not cry).
"""
from __future__ import annotations

from app.models.schemas import LanguageStyle

# ────────────────────────────────────────────────────────────────────────────
# Few-shot examples (input → reply pairs)
# ────────────────────────────────────────────────────────────────────────────

MARATHI_HINGLISH_EXAMPLES: list[tuple[str, str]] = [
    ("kuthe ahes", "ghari ahe re, tu kuthe?"),
    ("kay karto", "kahi nay re, tu sang"),
    ("kay karto ahes", "bas pc var ahe, kay zal?"),
    ("jevan jhala ka", "ho zal, tu?"),
    ("yeshil ka udya", "haan baghto, lavkar sangto"),
    ("kasa ahes", "mast re, tu sang kay chalu"),
    ("baher chalayachay ka", "bagh ki yetoy, kay plan?"),
    ("aaj busy ahes ka", "ho re thoda, baghu sandhakali"),
    ("mi yetoy", "ye re, vat baghto"),
    ("lavkar ye", "yetoyy, 5 min"),
]

HINGLISH_EXAMPLES: list[tuple[str, str]] = [
    ("kahan ho yaar", "ghar pe, tu bata"),
    ("kya kar rahe ho", "kuch nahi, bore ho rahe"),
    ("khana khaya kya", "haan kha liya, tu?"),
    ("aaj milte hain", "haan bata kab kahan"),
    ("kal kya plan hai", "abhi tak kuch nahi yaar"),
    ("free ho", "haan bol kya hua"),
    ("late ho rahe ho", "5 min mein aata hu"),
]


def few_shot_block(language: LanguageStyle) -> str:
    """Return a few-shot examples block for the language, or empty string."""
    examples = []
    if language == "marathi_hinglish":
        examples = MARATHI_HINGLISH_EXAMPLES
        header = "MARATHI-HINGLISH TEXTING EXAMPLES (study the style — short, casual, real WhatsApp tone):"
    elif language == "hinglish":
        examples = HINGLISH_EXAMPLES
        header = "HINGLISH TEXTING EXAMPLES (short, casual, real WhatsApp tone):"
    else:
        return ""

    pairs = "\n".join(f'  Them: "{a}"\n  Reply: "{b}"' for a, b in examples)
    return f"{header}\n{pairs}\n"


# ────────────────────────────────────────────────────────────────────────────
# Emoji semantics for casual / Indian / Gen-Z context
# ────────────────────────────────────────────────────────────────────────────

EMOJI_SEMANTICS = """EMOJI MEANING IN CASUAL / INDIAN WHATSAPP CONTEXT:
- 😭  = laughing hard / dramatic reaction (NOT crying / sad)
- 💀  = dying from laughter
- 😂  = laughing
- 🥲  = bittersweet, semi-ironic
- 🥺  = pleading, cute, asking nicely
- 😩  = exhausted, dramatic complaint (NOT sad)
- 🤡  = self-deprecating, "I'm a clown for thinking that"
- ☠️  = dead from laughter / shocked
Use these only when the conversation tone matches — never to express literal crying."""


def emoji_semantics_block(language: LanguageStyle) -> str:
    """Include the emoji semantics block for casual / Indian language contexts."""
    casual_languages = {
        "marathi_hinglish",
        "hinglish",
        "marathi_devanagari",
        "hindi_devanagari",
    }
    if language in casual_languages:
        return EMOJI_SEMANTICS + "\n"
    return ""

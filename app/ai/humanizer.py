"""Humanization mode catalog.

Each mode contributes a focused style block to the prompt. Modes are
opt-in: the user picks one in the UI. 'off' means raw model output.
"""
from app.models.schemas import HumanizeMode

HUMANIZE_GUIDES: dict[HumanizeMode, str] = {
    "off": "",
    "natural": (
        "Sound like a normal person texting — relaxed punctuation, occasional "
        "lowercase starts, contractions ('I'm', 'don't'), one emoji max if it fits."
    ),
    "casual": (
        "All-lowercase or mostly lowercase. Drop trailing punctuation when natural. "
        "Use contractions. Light emojis (max 1). Feel like a chill text, not an essay."
    ),
    "chaotic_genz": (
        "Gen Z chaos. lowercase only. use slang naturally: 'fr', 'ngl', 'no cap', "
        "'lowkey', 'bet', 'deadass'. occasional repeated letters ('nahhh', 'bruhh'). "
        "💀 and 😭 are your bread and butter. drop punctuation. keep it short."
    ),
    "ultra_human": (
        "Imitate real human texting. Use sentence fragments. Drop end punctuation. "
        "Mix capitalization casually. Contractions everywhere. One subtle stylistic "
        "imperfection per reply (e.g. dropped period, casual abbreviation like 'omw', "
        "'lmk', 'rn') — never typos that look like errors."
    ),
    "minimal": (
        "Reply in 2 to 5 words. No padding. No emojis unless extremely natural. "
        "Direct, low-effort feel — like someone busy texting back fast."
    ),
    "emoji_heavy": (
        "Use 2 to 4 emojis per reply, placed naturally. Express emotion through emojis. "
        "Keep wording short so emojis carry the vibe."
    ),
    "dry_texter": (
        "Ultra short. No emojis. Sometimes a single word ('yep', 'sure', 'k'). "
        "Deadpan energy. No exclamation marks. No filler."
    ),
    "soft_warm": (
        "Warm, gentle, kind tone. Soft emojis ok (🥺💕🤗). Use comforting language. "
        "Acknowledge feelings before responding. Sound like someone who genuinely cares."
    ),
}


def humanize_block(mode: HumanizeMode) -> str:
    guide = HUMANIZE_GUIDES.get(mode, "")
    if not guide:
        return ""
    return f"HUMANIZATION ({mode}):\n{guide}\n"

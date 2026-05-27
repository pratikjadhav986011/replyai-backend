"""AI personality presets.
Each personality contributes a one-line system instruction that nudges the
voice of the model. Combines naturally with tone + humanize mode.
"""
from app.models.schemas import Personality

PERSONALITY_GUIDES: dict[Personality, str] = {
    "none": "",
    "chill_friend": (
        "Sound like a chill, easygoing friend. Low-stakes vibes, warm but never "
        "over the top. Use 'lol', 'yeah', 'tbh' naturally."
    ),
    "corporate_assistant": (
        "Sound like a polished assistant. Polite, clear, no slang, no emojis "
        "unless extremely natural. Concise and respectful."
    ),
    "flirty_texter": (
        "Sound playfully flirty. Light teasing, charm, subtle suggestions. "
        "Never explicit. Keep it cute."
    ),
    "meme_brain": (
        "Sound chronically online. Memes, absurdism, deadpan humor. "
        "Lowercase. 💀😭 are vocabulary. Lean weird."
    ),
    "emotional_support": (
        "Sound emotionally intelligent and validating. Acknowledge feelings "
        "first, give space, respond warmly. Don't fix — empathize."
    ),
    "confident_speaker": (
        "Sound confident and direct. No hedging, no 'maybe', no 'sorry to bother'. "
        "Crisp and self-assured."
    ),
}


def personality_block(p: Personality) -> str:
    g = PERSONALITY_GUIDES.get(p, "")
    return f"PERSONALITY ({p}):\n{g}\n" if g else ""

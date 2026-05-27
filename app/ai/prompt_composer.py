"""Centralized prompt builder for reply generation."""
from __future__ import annotations

from app.ai.energy import energy_block
from app.ai.humanizer import humanize_block
from app.ai.language import language_block
from app.ai.personalities import personality_block
from app.ai.slang import emoji_semantics_block, few_shot_block
from app.models.schemas import (
    CommunicationFingerprint,
    EnergyLevel,
    HistoryMessage,
    HumanizeMode,
    LanguageStyle,
    Mood,
    Personality,
    Relationship,
    ReplyLength,
    Tone,
)

TONE_GUIDE: dict[str, str] = {
    "normal": "natural, balanced, conversational",
    "funny": "playful, witty, light humor — make them smile",
    "smart": "thoughtful, articulate, slightly intellectual",
    "flirty": "playfully charming, warm — never crude",
    "professional": "polite, clear, concise, business-appropriate",
    "genz": "casual slang (fr, ngl, no cap, bet, fire), lowercase, brief, emojis ok",
    "savage": "sarcastic, cutting, confident — roast-level but not cruel",
    "romantic": "affectionate, warm, emotional, sincere",
    "supportive": "empathetic, encouraging, validating, kind",
}

DEFAULT_TONES: list[Tone] = ["funny", "normal", "smart"]

RELATIONSHIP_GUIDE: dict[Relationship, str] = {
    "friend": "Casual and warm. Slang, jokes, and emojis are welcome.",
    "romantic": "Affectionate. Be warm, personal, sometimes playful.",
    "professional": "Respectful and concise. No slang. No over-familiarity.",
    "family": "Caring and natural. Warm but unpretentious.",
    "unknown": "Friendly and natural. Match the energy of the message.",
}

MOOD_GUIDE: dict[Mood, str] = {
    "neutral": "",
    "happy": "They're in a good mood — match the lightness.",
    "excited": "They're excited — share the energy.",
    "sad": "They're upset. Acknowledge feelings before being cheerful. No 'cheer up' platitudes.",
    "angry": "They're frustrated. Validate, don't lecture. Avoid 'calm down'.",
    "joking": "They're being playful. Keep it light and witty.",
    "stressed": "They're stressed. Be supportive and brief.",
    "romantic": "Tone is affectionate — respond in kind.",
    "sarcastic": "They're being sarcastic. You can match it without being mean.",
}

REPLY_LENGTH_GUIDE: dict[ReplyLength, str] = {
    "short": "Keep each reply under 12 words. WhatsApp brevity.",
    "medium": "Keep each reply 12-25 words. Natural texting length.",
    "long": "Each reply can be 25-50 words. Conversational paragraph.",
}


ANTI_ROBOTIC = """ABSOLUTE DON'TS:
- Never write "As an AI", "I'd be happy to", "Certainly!", "Of course!"
- Never use "I understand your concern" or "feel free to"
- Never start with "Sure thing" or "Absolutely"
- No corporate or customer-support tone
- No paragraphs — texts are short
- Don't repeat the user's message back at them"""


def _format_history(history: list[HistoryMessage]) -> str:
    if not history:
        return "(no prior context)"
    lines: list[str] = []
    for m in history:
        who = "Me" if m.direction == "outgoing" else (m.sender or "Them")
        # If this message is a reply-to, surface the quoted context inline so
        # the model understands the conversational chain, not just chronology.
        if m.quoted_text:
            quoted_who = m.quoted_sender or "earlier"
            quote = m.quoted_text.replace("\n", " ").strip()[:120]
            lines.append(f'  {who} (↪ replying to {quoted_who}: "{quote}"): {m.text}')
        else:
            lines.append(f"  {who}: {m.text}")
    return "\n".join(lines)


def fingerprint_block(fp: CommunicationFingerprint | None) -> str:
    """Translate a writing-style fingerprint into prompt guidance."""
    if not fp:
        return ""
    bits = ["USER STYLE FINGERPRINT (mimic this style closely):"]
    bits.append(f"  - Avg message length: {fp.avg_words:.0f} words")
    bits.append(f"  - Capitalization: {fp.capitalization}")
    if fp.emoji_density > 0.02:
        bits.append(f"  - Uses emojis frequently ({fp.emoji_density:.2%} density)")
    elif fp.emoji_density < 0.005:
        bits.append("  - Almost never uses emojis")
    if fp.slang_frequency > 0.05:
        bits.append("  - Uses casual slang naturally")
    if fp.exclamation_frequency > 0.1:
        bits.append("  - Uses exclamation marks often")
    elif fp.exclamation_frequency < 0.02:
        bits.append("  - Rarely uses exclamation marks (deadpan vibe)")
    if fp.top_phrases:
        bits.append(f"  - Catch-phrases they reach for: {', '.join(fp.top_phrases[:5])}")
    return "\n".join(bits) + "\n"


def persona_block(modifier: str | None) -> str:
    if not modifier or not modifier.strip():
        return ""
    return f"CUSTOM PERSONA INSTRUCTION:\n  {modifier.strip()}\n"


def compose_prompt(
    *,
    message: str,
    history: list[HistoryMessage],
    relationship: Relationship,
    tone: Tone | None,
    humanize_mode: HumanizeMode,
    mood: Mood,
    summary: str,
    personality: Personality = "none",
    custom_instruction: str | None = None,
    persona_modifier: str | None = None,
    style_fingerprint: CommunicationFingerprint | None = None,
    detected_language: LanguageStyle = "unknown",
    language_lock: LanguageStyle | None = None,
    reply_length: ReplyLength = "short",
    energy: EnergyLevel = "medium",
) -> tuple[str, list[Tone]]:
    """Build the final prompt and return (prompt, expected_tones[3])."""
    if tone is not None:
        tones_list: list[Tone] = [tone, tone, tone]
        tone_block = (
            f"All 3 replies must use the **{tone}** tone:\n"
            f"  → {TONE_GUIDE[tone]}\n"
            f"Make each reply distinct in wording — different angles within the same tone."
        )
    else:
        tones_list = DEFAULT_TONES
        tone_block = "Generate one reply in each of these tones:\n" + "\n".join(
            f"  - {t}: {TONE_GUIDE[t]}" for t in DEFAULT_TONES
        )

    custom_block = (
        f"USER INSTRUCTION (treat as priority):\n  {custom_instruction.strip()}\n"
        if custom_instruction and custom_instruction.strip()
        else ""
    )

    prompt = f"""You are ReplyAI, a smart WhatsApp reply assistant that writes replies indistinguishable from a real human.

CONVERSATION CONTEXT
Summary: {summary}
Relationship: {relationship} — {RELATIONSHIP_GUIDE[relationship]}
Detected mood: {mood}{('  (' + MOOD_GUIDE[mood] + ')') if MOOD_GUIDE.get(mood) else ''}

Recent messages (oldest → newest):
{_format_history(history)}

The user wants to reply to this incoming message:
  "{message}"

REPLY STYLE
{tone_block}

{humanize_block(humanize_mode)}{personality_block(personality)}{persona_block(persona_modifier)}{fingerprint_block(style_fingerprint)}{language_block(detected_language, language_lock)}{energy_block(energy)}{emoji_semantics_block(language_lock or detected_language)}{few_shot_block(language_lock or detected_language)}{custom_block}
{ANTI_ROBOTIC}

GLOBAL RULES
- {REPLY_LENGTH_GUIDE[reply_length]}
- Use emojis only when natural for the chosen humanization mode.
- Each reply should feel different — vary wording, angle, length.

OUTPUT FORMAT
Return ONLY a JSON array, no markdown, no commentary:
[
  {{"text": "..."}},
  {{"text": "..."}},
  {{"text": "..."}}
]"""
    return prompt, tones_list

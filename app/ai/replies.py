"""Non-streaming reply pipeline (back-compat / testing)."""
from __future__ import annotations

from app.ai.energy import detect_energy
from app.ai.intent import detect_intent
from app.ai.language import detect_conversation_language, detect_language
from app.ai.llm import complete, parse_json_array
from app.ai.prompt_composer import compose_prompt
from app.ai.quality import attach_confidence, humanize_replies
from app.ai.router import select_reply_model
from app.models.schemas import (
    HistoryMessage,
    HumanizeMode,
    LanguageStyle,
    Mood,
    Personality,
    Relationship,
    Reply,
    ReplyLength,
    Tone,
)


def _extract_texts(raw: str) -> list[str]:
    items = parse_json_array(raw)
    out: list[str] = []
    for item in items:
        if isinstance(item, dict) and "text" in item:
            out.append(str(item["text"]).strip())
    return out


async def generate_replies(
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
    style_fingerprint = None,
    language_lock: LanguageStyle | None = None,
    reply_length: ReplyLength = "short",
) -> list[Reply]:
    intent = detect_intent(message, mood, history)
    energy = detect_energy(message, history)
    model = select_reply_model(mood=mood, tone=tone, intent=intent)

    # Detect language from the incoming message + recent history
    sample = [message] + [m.text for m in history[-5:] if m.text]
    detected_language = detect_conversation_language(sample)

    prompt, tones_list = compose_prompt(
        message=message,
        history=history,
        relationship=relationship,
        tone=tone,
        humanize_mode=humanize_mode,
        mood=mood,
        summary=summary,
        personality=personality,
        custom_instruction=custom_instruction,
        persona_modifier=persona_modifier,
        style_fingerprint=style_fingerprint,
        detected_language=detected_language,
        language_lock=language_lock,
        reply_length=reply_length,
        energy=energy,
    )

    raw = await complete(prompt, model=model, temperature=0.95, max_tokens=600)
    texts = _extract_texts(raw)
    texts = (texts + ["…"] * 3)[:3]

    replies = [Reply(tone=tones_list[i], text=texts[i]) for i in range(3)]
    # POST-FILTER: scrub residual robotic phrasing, then re-score
    cleaned, _ = humanize_replies(replies)
    return cleaned

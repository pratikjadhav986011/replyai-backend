"""Real-time SSE streaming pipeline.

ARCHITECTURE
────────────
Instead of asking the LLM for JSON (which can't be parsed mid-stream
without a streaming JSON parser), we ask for newline-separated replies.
As tokens arrive, every newline marks a reply boundary so we can route
tokens to the correct reply card on the frontend.

PROTOCOL (SSE events)
─────────────────────
  phase            { name: "analyzing" | ... }
  detected_mood    { value }
  detected_intent  { value }
  summary          { value, relationship }
  model_selected   { name }
  reply_init       { index, tone }                       — card appears (skeleton)
  reply_token      { index, delta }                      — append to card
  reply_complete   { index, text, confidence }           — card finalized
  error            { message }
  done             { mood, intent, relationship, summary, model }
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

from app.ai.analysis import build_summary, detect_mood
from app.ai.energy import detect_energy, energy_block
from app.ai.humanizer import humanize_block
from app.ai.intent import INTENT_GUIDE, detect_intent
from app.ai.language import detect_conversation_language, language_block
from app.ai.llm import stream_complete
from app.ai.personalities import personality_block
from app.ai.prompt_composer import (
    ANTI_ROBOTIC,
    DEFAULT_TONES,
    MOOD_GUIDE,
    RELATIONSHIP_GUIDE,
    REPLY_LENGTH_GUIDE,
    TONE_GUIDE,
    fingerprint_block,
    persona_block,
)
from app.ai.quality import clean_robotic_text, realism_confidence
from app.ai.router import select_reply_model
from app.ai.slang import emoji_semantics_block, few_shot_block
from app.models.schemas import (
    CommunicationFingerprint,
    ConversationMemory,
    EnergyLevel,
    HistoryMessage,
    HumanizeMode,
    LanguageStyle,
    Personality,
    Relationship,
    ReplyLength,
    Tone,
)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ────────────────────────────────────────────────────────────────────────────
# Streaming-friendly prompt (newline-separated output)
# ────────────────────────────────────────────────────────────────────────────

def _format_history(history: list[HistoryMessage]) -> str:
    if not history:
        return "(no prior context)"
    lines: list[str] = []
    for m in history:
        who = "Me" if m.direction == "outgoing" else (m.sender or "Them")
        if m.quoted_text:
            qw = m.quoted_sender or "earlier"
            quote = m.quoted_text.replace("\n", " ").strip()[:120]
            lines.append(f'  {who} (↪ {qw}: "{quote}"): {m.text}')
        else:
            lines.append(f"  {who}: {m.text}")
    return "\n".join(lines)


def _memory_block(memory: ConversationMemory | None) -> str:
    if not memory or memory.interaction_count == 0:
        return ""
    parts = [
        "USER MEMORY (this contact):",
    ]
    if memory.summary:
        parts.append(f"  Past context: {memory.summary}")
    if memory.typing_style:
        parts.append(f"  Their typing style: {memory.typing_style}")
    if memory.avg_msg_words:
        parts.append(f"  Avg msg length: ~{memory.avg_msg_words:.0f} words")
    if memory.common_phrases:
        parts.append(f"  Catch-phrases they use: {', '.join(memory.common_phrases[:5])}")
    parts.append(f"  Past interactions: {memory.interaction_count}")
    return "\n".join(parts) + "\n"


def compose_streaming_prompt(
    *,
    message: str,
    history: list[HistoryMessage],
    relationship: Relationship,
    tone: Tone | None,
    humanize_mode: HumanizeMode,
    personality: Personality,
    custom_instruction: str | None,
    mood: str,
    intent: str,
    summary: str,
    memory: ConversationMemory | None,
    persona_modifier: str | None = None,
    style_fingerprint: CommunicationFingerprint | None = None,
    detected_language: LanguageStyle = "unknown",
    language_lock: LanguageStyle | None = None,
    reply_length: ReplyLength = "short",
    energy: EnergyLevel = "medium",
) -> tuple[str, list[Tone]]:
    """Returns (prompt, tones[3]). Output format is newline-separated, NOT JSON."""
    if tone is not None:
        tones: list[Tone] = [tone, tone, tone]
        tone_block = (
            f"All 3 lines must use the **{tone}** tone:\n  → {TONE_GUIDE[tone]}"
        )
    else:
        tones = list(DEFAULT_TONES)
        tone_block = (
            "Three lines, one per tone in this exact order:\n"
            f"  Line 1 = {DEFAULT_TONES[0]}: {TONE_GUIDE[DEFAULT_TONES[0]]}\n"
            f"  Line 2 = {DEFAULT_TONES[1]}: {TONE_GUIDE[DEFAULT_TONES[1]]}\n"
            f"  Line 3 = {DEFAULT_TONES[2]}: {TONE_GUIDE[DEFAULT_TONES[2]]}"
        )

    intent_line = INTENT_GUIDE.get(intent, "")
    mood_line = MOOD_GUIDE.get(mood, "")

    custom_block = (
        f"USER INSTRUCTION (priority):\n  {custom_instruction.strip()}\n"
        if custom_instruction and custom_instruction.strip()
        else ""
    )

    prompt = f"""You are ReplyAI, a smart WhatsApp reply assistant.

CONTEXT
Summary: {summary}
Relationship: {relationship} — {RELATIONSHIP_GUIDE[relationship]}
Mood: {mood}{('  (' + mood_line + ')') if mood_line else ''}
Intent: {intent}{('  (' + intent_line + ')') if intent_line else ''}

Recent messages (oldest → newest):
{_format_history(history)}

{_memory_block(memory)}
The user wants to reply to:
  "{message}"

REPLY STYLE
{tone_block}

{humanize_block(humanize_mode)}{personality_block(personality)}{persona_block(persona_modifier)}{fingerprint_block(style_fingerprint)}{language_block(detected_language, language_lock)}{energy_block(energy)}{emoji_semantics_block(language_lock or detected_language)}{few_shot_block(language_lock or detected_language)}{custom_block}
{ANTI_ROBOTIC}

GLOBAL RULES
- {REPLY_LENGTH_GUIDE[reply_length]}
- Each line distinct in wording — different angle, different length.

OUTPUT FORMAT — CRITICAL
- Output exactly 3 lines. One reply per line.
- No numbering, no quotes, no markdown, no commentary.
- Just three plain lines of text separated by single newlines.
"""
    return prompt, tones


# ────────────────────────────────────────────────────────────────────────────
# Streaming orchestrator
# ────────────────────────────────────────────────────────────────────────────

async def stream_replies(
    message: str,
    history: list[HistoryMessage],
    relationship: Relationship,
    tone: Tone | None,
    humanize_mode: HumanizeMode,
    personality: Personality = "none",
    custom_instruction: str | None = None,
    memory: ConversationMemory | None = None,
    persona_modifier: str | None = None,
    style_fingerprint: CommunicationFingerprint | None = None,
    language_lock: LanguageStyle | None = None,
    reply_length: ReplyLength = "short",
) -> AsyncGenerator[str, None]:
    # ─── Stage 1: heuristic analysis (sub-millisecond) ───
    yield _sse("phase", {"name": "analyzing"})
    await asyncio.sleep(0.25)

    mood = detect_mood(message, history)
    yield _sse("detected_mood", {"value": mood})
    await asyncio.sleep(0.1)

    intent = detect_intent(message, mood, history)
    yield _sse("detected_intent", {"value": intent})
    await asyncio.sleep(0.1)

    energy = detect_energy(message, history)
    yield _sse("detected_energy", {"value": energy})
    await asyncio.sleep(0.1)

    # Detect language from current message + recent history
    sample = [message] + [m.text for m in history[-5:] if m.text]
    detected_language = detect_conversation_language(sample)
    yield _sse("detected_language", {"value": detected_language, "locked": bool(language_lock)})
    await asyncio.sleep(0.1)

    summary = build_summary(relationship, mood, history)
    yield _sse("summary", {"value": summary, "relationship": relationship})

    # ─── Stage 2: model selection ───
    model = select_reply_model(mood=mood, tone=tone, intent=intent)
    yield _sse("model_selected", {"name": model})

    # ─── Stage 3: build prompt and emit reply skeletons ───
    prompt, tones = compose_streaming_prompt(
        message=message,
        history=history,
        relationship=relationship,
        tone=tone,
        humanize_mode=humanize_mode,
        personality=personality,
        custom_instruction=custom_instruction,
        mood=mood,
        intent=intent,
        summary=summary,
        memory=memory,
        persona_modifier=persona_modifier,
        style_fingerprint=style_fingerprint,
        detected_language=detected_language,
        language_lock=language_lock,
        reply_length=reply_length,
        energy=energy,
    )

    yield _sse("phase", {"name": "generating"})

    # Emit all reply_init events up-front so the UI shows 3 skeletons
    for i, t in enumerate(tones):
        yield _sse("reply_init", {"index": i, "tone": t})

    # ─── Stage 4: real token streaming ───
    accumulated = ["", "", ""]
    current_index = 0

    try:
        async for delta in stream_complete(prompt, model=model):
            if current_index >= 3:
                break  # Got our 3 lines, ignore trailing tokens

            # Process the chunk character by character to handle newlines mid-chunk
            buffer = delta
            while buffer and current_index < 3:
                if "\n" in buffer:
                    head, buffer = buffer.split("\n", 1)
                    if head:
                        accumulated[current_index] += head
                        yield _sse("reply_token", {"index": current_index, "delta": head})
                    # Newline = boundary
                    text = accumulated[current_index].strip()
                    if text:
                        cleaned, _rewrites = clean_robotic_text(text)
                        final_text = cleaned or text
                        yield _sse("reply_complete", {
                            "index": current_index,
                            "text": final_text,
                            "confidence": realism_confidence(final_text),
                        })
                        current_index += 1
                else:
                    accumulated[current_index] += buffer
                    yield _sse("reply_token", {"index": current_index, "delta": buffer})
                    buffer = ""
    except Exception as e:
        yield _sse("error", {"message": str(e)})
        return

    # ─── Stage 5: flush any in-progress reply at EOF ───
    if current_index < 3:
        text = accumulated[current_index].strip()
        if text:
            cleaned, _rewrites = clean_robotic_text(text)
            final_text = cleaned or text
            yield _sse("reply_complete", {
                "index": current_index,
                "text": final_text,
                "confidence": realism_confidence(final_text),
            })
            current_index += 1

    # Pad any missing replies (model under-delivered)
    for i in range(current_index, 3):
        yield _sse("reply_complete", {"index": i, "text": "…", "confidence": 60})

    yield _sse("done", {
        "relationship": relationship,
        "mood": mood,
        "intent": intent,
        "summary": summary,
        "model": model,
        "language": detected_language,
        "energy": energy,
    })

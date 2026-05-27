"""Rewrite engine — transforms a user's draft into stylistic variants."""
from __future__ import annotations

from app.ai.humanizer import humanize_block
from app.ai.llm import complete, parse_json_array
from app.ai.personalities import personality_block
from app.ai.quality import realism_confidence
from app.ai.router import select_rewrite_model
from app.models.schemas import (
    HistoryMessage,
    HumanizeMode,
    Personality,
    Relationship,
    RewriteSliders,
    RewriteStyle,
    RewriteVariant,
)

STYLE_GUIDE: dict[RewriteStyle, str] = {
    "smarter": "Sharper word choice. Tighter phrasing. Sound thoughtful, not pretentious.",
    "funnier": "Add wit. Self-aware humor. Light, not corny.",
    "professional": "Polite, clear, business-appropriate. No slang.",
    "attractive": "Confident, magnetic energy. Subtle charm. Never thirsty.",
    "confident": "Crisp, assertive. Drop hedging. Sound sure of yourself.",
    "romantic": "Warm, affectionate, sincere. A little softness.",
    "genz": "lowercase, slang ('fr', 'ngl'), 💀😭 fair game. brief.",
    "shorter": "Cut everything non-essential. Same meaning in fewer words.",
    "emotional": "Add warmth and feeling. Acknowledge emotion in the message.",
    "persuasive": "Stronger framing. Clearer ask. Make them want to say yes.",
}

# ────────────────────────────────────────────────────────────────────────────
# Slider → prompt guidance
# ────────────────────────────────────────────────────────────────────────────

# Each slider is mapped to qualitative bands. Only emits guidance if the
# slider is meaningfully non-default (default = 50).
_SLIDER_BANDS: dict[str, dict[str, str]] = {
    "humor": {
        "low": "Keep it serious — no jokes",
        "high": "Be playful and witty",
    },
    "warmth": {
        "low": "Cool, distanced tone",
        "high": "Warm, friendly, personal",
    },
    "confidence": {
        "low": "Hedged, soft, polite",
        "high": "Assertive and self-assured — no hedging",
    },
    "flirtiness": {
        "low": "",  # default
        "high": "Light playful flirtation — never crude",
    },
    "professionalism": {
        "low": "Casual and informal",
        "high": "Polished, business-appropriate, no slang",
    },
    "emotional_depth": {
        "low": "Surface-level, factual",
        "high": "Emotionally resonant, acknowledges feelings",
    },
    "assertiveness": {
        "low": "Soft suggestions, leave room for them",
        "high": "Direct, take a position",
    },
    "conciseness": {
        "low": "More explanatory, can be longer",
        "high": "Ultra brief — fewer words wins",
    },
    "intelligence": {
        "low": "Plain everyday language",
        "high": "Articulate, precise, sounds well-read",
    },
    "charisma": {
        "low": "Functional, no flourish",
        "high": "Magnetic, memorable phrasing",
    },
}


def _slider_band(value: int) -> str | None:
    """Return 'low' if <= 30, 'high' if >= 70, else None (default range)."""
    if value <= 30:
        return "low"
    if value >= 70:
        return "high"
    return None


def sliders_block(sliders: RewriteSliders | None) -> str:
    if not sliders:
        return ""
    lines: list[str] = []
    for trait, bands in _SLIDER_BANDS.items():
        value = getattr(sliders, trait)
        band = _slider_band(value)
        if not band:
            continue
        guidance = bands.get(band)
        if not guidance:
            continue
        lines.append(f"  - {trait}: {value}/100 → {guidance}")
    if not lines:
        return ""
    return "STYLE DIALS (apply these strongly):\n" + "\n".join(lines) + "\n"


# ────────────────────────────────────────────────────────────────────────────
# Prompt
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


def _build_prompt(
    draft: str,
    history: list[HistoryMessage],
    relationship: Relationship,
    styles: list[RewriteStyle],
    humanize_mode: HumanizeMode,
    personality: Personality,
    sliders: RewriteSliders | None,
    include_explanation: bool,
) -> str:
    style_block = "\n".join(
        f'  - "{s}" → {STYLE_GUIDE[s]}' for s in styles
    )
    explanation_field = (
        ',\n    "explanation": "1 sentence on what you changed and why it works better"'
        if include_explanation
        else ""
    )
    return f"""You rewrite a user's WhatsApp draft into stylistic variants.

ORIGINAL DRAFT:
"{draft}"

CONVERSATION CONTEXT:
Relationship: {relationship}
Recent messages (oldest → newest):
{_format_history(history)}

REWRITE STYLES (one variant each):
{style_block}

{humanize_block(humanize_mode)}{personality_block(personality)}{sliders_block(sliders)}
RULES:
- Preserve the original meaning. Don't invent new requests or facts.
- Keep each rewrite under 25 words.
- Each rewrite must feel native to WhatsApp — not a corporate email.
- Never start with "Sure!", "Of course!", "Certainly!", "As an AI".
- No paragraphs. No quotes around the text.

OUTPUT FORMAT
Return ONLY a JSON array, in the same order as the styles above. Each item:
[
  {{
    "style": "smarter",
    "text": "..."{explanation_field}
  }},
  ...
]"""


async def rewrite(
    *,
    draft: str,
    history: list[HistoryMessage],
    relationship: Relationship,
    styles: list[RewriteStyle],
    humanize_mode: HumanizeMode,
    personality: Personality,
    sliders: RewriteSliders | None = None,
    include_explanation: bool = True,
) -> list[RewriteVariant]:
    prompt = _build_prompt(
        draft, history, relationship, styles, humanize_mode, personality,
        sliders, include_explanation,
    )
    raw = await complete(prompt, model=select_rewrite_model(), temperature=0.85, max_tokens=900)
    items = parse_json_array(raw)

    by_style: dict[str, dict] = {}
    for item in items:
        if isinstance(item, dict) and "style" in item and "text" in item:
            by_style[str(item["style"])] = {
                "text": str(item["text"]).strip(),
                "explanation": (str(item["explanation"]).strip() if "explanation" in item else None),
            }

    variants: list[RewriteVariant] = []
    for s in styles:
        entry = by_style.get(s)
        if not entry or not entry["text"]:
            continue
        variants.append(
            RewriteVariant(
                style=s,
                text=entry["text"],
                explanation=entry.get("explanation"),
                confidence=realism_confidence(entry["text"]),
            )
        )
    return variants

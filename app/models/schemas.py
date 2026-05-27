from typing import Literal, Optional

from pydantic import BaseModel, Field

Tone = Literal[
    "normal", "funny", "smart",
    "flirty", "professional", "genz",
    "savage", "romantic", "supportive"
]

HumanizeMode = Literal[
    "off", "natural", "casual", "chaotic_genz", "ultra_human",
    "minimal", "emoji_heavy", "dry_texter", "soft_warm",
]

Personality = Literal[
    "none",
    "chill_friend", "corporate_assistant", "flirty_texter",
    "meme_brain", "emotional_support", "confident_speaker",
]

RewriteStyle = Literal[
    "smarter", "funnier", "professional", "attractive", "confident",
    "romantic", "genz", "shorter", "emotional", "persuasive",
]

Relationship = Literal["friend", "romantic", "professional", "family", "unknown"]
Direction = Literal["incoming", "outgoing"]
Mood = Literal[
    "neutral", "happy", "excited", "sad", "angry",
    "joking", "stressed", "romantic", "sarcastic"
]
Intent = Literal[
    "statement", "question", "scheduling", "apology",
    "flirting", "planning", "support_request", "argument",
]

LanguageStyle = Literal[
    "english", "hinglish", "marathi_hinglish",
    "hindi_devanagari", "marathi_devanagari",
    "mixed", "unknown",
]

ReplyLength = Literal["short", "medium", "long"]

EnergyLevel = Literal["low", "chill", "medium", "high", "hyper"]


class HistoryMessage(BaseModel):
    sender: Optional[str] = None
    text: str
    direction: Direction
    quoted_text: Optional[str] = None
    quoted_sender: Optional[str] = None


class ConversationMemory(BaseModel):
    """Per-contact memory snapshot sent by the client."""
    chat_id: Optional[str] = None
    summary: Optional[str] = None
    typing_style: Optional[str] = None
    avg_msg_words: Optional[float] = None
    common_phrases: list[str] = Field(default_factory=list)
    interaction_count: int = 0


class CommunicationFingerprint(BaseModel):
    """User's own writing style — used for 'mimic me' personas."""
    avg_words: float
    emoji_density: float
    capitalization: Literal["lower", "title", "mixed"]
    slang_frequency: float
    exclamation_frequency: float
    question_frequency: float
    top_phrases: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    message: str
    history: list[HistoryMessage] = Field(default_factory=list)
    relationship: Relationship = "unknown"
    tone: Optional[Tone] = None
    humanize_mode: HumanizeMode = "natural"
    personality: Personality = "none"
    custom_instruction: Optional[str] = None
    memory: Optional[ConversationMemory] = None
    persona_modifier: Optional[str] = None
    style_fingerprint: Optional[CommunicationFingerprint] = None
    language_lock: Optional[LanguageStyle] = None  # user override; None = auto-detect
    reply_length: ReplyLength = "short"


class Reply(BaseModel):
    tone: Tone
    text: str
    confidence: Optional[int] = None


class AnalysisInfo(BaseModel):
    mood: Mood
    intent: Intent
    relationship: Relationship
    summary: str
    model: str
    language: LanguageStyle = "unknown"
    energy: EnergyLevel = "medium"


class ReplyResponse(BaseModel):
    replies: list[Reply]
    analysis: AnalysisInfo


class RewriteSliders(BaseModel):
    """Per-trait dials (0-100). Translated into prompt guidance."""
    humor: int = 50
    warmth: int = 50
    confidence: int = 50
    flirtiness: int = 0
    professionalism: int = 50
    emotional_depth: int = 50
    assertiveness: int = 50
    conciseness: int = 50
    intelligence: int = 50
    charisma: int = 50


class RewriteRequest(BaseModel):
    draft: str
    history: list[HistoryMessage] = Field(default_factory=list)
    relationship: Relationship = "unknown"
    styles: list[RewriteStyle] = Field(default_factory=lambda: ["smarter", "funnier", "professional"])
    humanize_mode: HumanizeMode = "natural"
    personality: Personality = "none"
    sliders: Optional[RewriteSliders] = None
    include_explanation: bool = True


class RewriteVariant(BaseModel):
    style: RewriteStyle
    text: str
    explanation: Optional[str] = None
    confidence: Optional[int] = None


class RewriteResponse(BaseModel):
    original: str
    variants: list[RewriteVariant]

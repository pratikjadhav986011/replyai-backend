from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.ai.analysis import build_summary, detect_mood
from app.ai.energy import detect_energy
from app.ai.intent import detect_intent
from app.ai.language import detect_conversation_language
from app.ai.replies import generate_replies
from app.ai.rewrite import rewrite as rewrite_drafts
from app.ai.router import select_reply_model
from app.ai.streaming import stream_replies
from app.models.schemas import (
    AnalysisInfo,
    ReplyRequest,
    ReplyResponse,
    RewriteRequest,
    RewriteResponse,
)

router = APIRouter()


@router.post("/generate-replies", response_model=ReplyResponse)
async def generate(req: ReplyRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    try:
        mood = detect_mood(req.message, req.history)
        intent = detect_intent(req.message, mood, req.history)
        energy = detect_energy(req.message, req.history)
        summary = build_summary(req.relationship, mood, req.history)
        sample = [req.message] + [m.text for m in req.history[-5:] if m.text]
        detected_language = detect_conversation_language(sample)
        model = select_reply_model(mood=mood, tone=req.tone, intent=intent)
        replies = await generate_replies(
            message=req.message,
            history=req.history,
            relationship=req.relationship,
            tone=req.tone,
            humanize_mode=req.humanize_mode,
            mood=mood,
            summary=summary,
            personality=req.personality,
            custom_instruction=req.custom_instruction,
            persona_modifier=req.persona_modifier,
            style_fingerprint=req.style_fingerprint,
            language_lock=req.language_lock,
            reply_length=req.reply_length,
        )
        return ReplyResponse(
            replies=replies,
            analysis=AnalysisInfo(
                mood=mood,
                intent=intent,
                relationship=req.relationship,
                summary=summary,
                model=model,
                language=detected_language,
                energy=energy,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI generation failed: {e}")


@router.post("/generate-replies/stream")
async def generate_stream(req: ReplyRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    return StreamingResponse(
        stream_replies(
            message=req.message,
            history=req.history,
            relationship=req.relationship,
            tone=req.tone,
            humanize_mode=req.humanize_mode,
            personality=req.personality,
            custom_instruction=req.custom_instruction,
            memory=req.memory,
            persona_modifier=req.persona_modifier,
            style_fingerprint=req.style_fingerprint,
            language_lock=req.language_lock,
            reply_length=req.reply_length,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/rewrite", response_model=RewriteResponse)
async def rewrite_endpoint(req: RewriteRequest):
    if not req.draft.strip():
        raise HTTPException(status_code=400, detail="Draft cannot be empty")
    if not req.styles:
        raise HTTPException(status_code=400, detail="At least one style required")
    try:
        variants = await rewrite_drafts(
            draft=req.draft,
            history=req.history,
            relationship=req.relationship,
            styles=req.styles,
            humanize_mode=req.humanize_mode,
            personality=req.personality,
            sliders=req.sliders,
            include_explanation=req.include_explanation,
        )
        return RewriteResponse(original=req.draft, variants=variants)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rewrite failed: {e}")

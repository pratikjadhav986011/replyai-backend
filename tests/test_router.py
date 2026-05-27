from app.ai.router import (
    FAST_MODEL,
    SMART_MODEL,
    fallback_for,
    select_reply_model,
    select_rewrite_model,
)


class TestSelectReplyModel:
    def test_default_uses_fast(self):
        assert select_reply_model(mood="neutral", tone=None, intent="statement") == FAST_MODEL

    def test_high_empathy_mood_uses_smart(self):
        for mood in ("sad", "angry", "stressed", "romantic"):
            assert select_reply_model(mood=mood, tone=None, intent="statement") == SMART_MODEL

    def test_high_stakes_intent_uses_smart(self):
        for intent in ("argument", "support_request", "apology"):
            assert select_reply_model(mood="neutral", tone=None, intent=intent) == SMART_MODEL

    def test_smart_or_professional_tone_uses_smart(self):
        assert select_reply_model(mood="neutral", tone="smart", intent="statement") == SMART_MODEL
        assert select_reply_model(mood="neutral", tone="professional", intent="statement") == SMART_MODEL

    def test_funny_tone_keeps_fast(self):
        assert select_reply_model(mood="happy", tone="funny", intent="statement") == FAST_MODEL


class TestRewriteModel:
    def test_uses_smart(self):
        assert select_rewrite_model() == SMART_MODEL


class TestFallback:
    def test_smart_falls_to_fast(self):
        assert fallback_for(SMART_MODEL) == FAST_MODEL

    def test_fast_self_floor(self):
        assert fallback_for(FAST_MODEL) == FAST_MODEL

    def test_unknown_model_falls_to_fast(self):
        assert fallback_for("nonexistent") == FAST_MODEL

from app.ai.rewrite import sliders_block
from app.models.schemas import RewriteSliders


class TestSlidersBlock:
    def test_default_sliders_emit_nothing(self):
        # All defaults (50, except flirtiness=0)
        block = sliders_block(RewriteSliders())
        assert block == ""

    def test_high_humor_emits_high_band(self):
        block = sliders_block(RewriteSliders(humor=85))
        assert "humor" in block
        assert "playful" in block.lower()

    def test_low_confidence_emits_low_band(self):
        block = sliders_block(RewriteSliders(confidence=15))
        assert "confidence" in block
        assert "hedged" in block.lower() or "soft" in block.lower()

    def test_default_band_skipped(self):
        # 50 is default — no guidance emitted
        block = sliders_block(RewriteSliders(humor=50, warmth=50))
        assert block == ""

    def test_flirtiness_only_high_band_emits(self):
        # Default for flirtiness is 0 (low band) but low_band is empty string
        block = sliders_block(RewriteSliders(flirtiness=0))
        assert "flirtiness" not in block

        block_high = sliders_block(RewriteSliders(flirtiness=80))
        assert "flirtiness" in block_high

    def test_multiple_sliders_combined(self):
        block = sliders_block(RewriteSliders(humor=80, conciseness=80, warmth=10))
        assert "humor" in block
        assert "conciseness" in block
        assert "warmth" in block

    def test_none_input_returns_empty(self):
        assert sliders_block(None) == ""

    def test_band_thresholds(self):
        # 30 is the upper bound of "low"; 31 is default (no emit)
        assert "humor" in sliders_block(RewriteSliders(humor=30))
        assert "humor" not in sliders_block(RewriteSliders(humor=31))
        # 70 is the lower bound of "high"; 69 is default
        assert "humor" in sliders_block(RewriteSliders(humor=70))
        assert "humor" not in sliders_block(RewriteSliders(humor=69))

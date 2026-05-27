from app.ai.language import (
    detect_conversation_language,
    detect_language,
    language_block,
)


class TestDetectLanguage:
    def test_english(self):
        assert detect_language("hey, where are you?") == "english"
        assert detect_language("I'll be there in 5 minutes") == "english"

    def test_marathi_hinglish(self):
        # User's exact examples from the spec
        assert detect_language("kay karto ahes") == "marathi_hinglish"
        assert detect_language("kuthe ahes") == "marathi_hinglish"
        assert detect_language("jevan jhala ka") == "marathi_hinglish"
        assert detect_language("mi yetoy") == "marathi_hinglish"
        assert detect_language("ghari ahe") == "marathi_hinglish"
        assert detect_language("tu kashi ahes") == "marathi_hinglish"

    def test_hinglish(self):
        assert detect_language("kya kar rahe ho") == "hinglish"
        assert detect_language("main abhi aata hu") == "hinglish"
        assert detect_language("kahan ho yaar") == "hinglish"
        assert detect_language("kal milte hain") == "hinglish"

    def test_devanagari_hindi(self):
        assert detect_language("तुम कहाँ हो") == "hindi_devanagari"
        assert detect_language("मैं घर पे हूँ") == "hindi_devanagari"

    def test_devanagari_marathi(self):
        # Marathi-specific Devanagari markers
        assert detect_language("तू कुठे आहेस") == "marathi_devanagari"
        assert detect_language("मी आहे काय") == "marathi_devanagari"

    def test_marathi_dominates_over_hinglish_overlap(self):
        # 'hai' is a Hinglish marker but 'ahes' is Marathi-specific
        assert detect_language("kuthe ahes hai") == "marathi_hinglish"

    def test_empty_returns_unknown(self):
        assert detect_language("") == "unknown"
        assert detect_language("   ") == "unknown"

    def test_only_punctuation_returns_unknown(self):
        assert detect_language("???!!!") == "unknown"


class TestConversationLanguage:
    def test_dominant_marathi_hinglish(self):
        msgs = ["kuthe ahes", "kay re", "jevan jhala", "mi ghari ahe", "tu ka"]
        assert detect_conversation_language(msgs) == "marathi_hinglish"

    def test_dominant_english(self):
        msgs = ["hey", "are you free", "i'll be late", "see you soon"]
        assert detect_conversation_language(msgs) == "english"

    def test_mixed_when_no_dominant(self):
        # 1 marathi, 1 hinglish, 1 english — no 60% dominance
        msgs = ["kuthe ahes", "kahan ho", "where are you"]
        assert detect_conversation_language(msgs) == "mixed"

    def test_empty(self):
        assert detect_conversation_language([]) == "unknown"


class TestLanguageBlock:
    def test_returns_marathi_guidance_when_detected(self):
        block = language_block("marathi_hinglish", None)
        assert "Marathi" in block
        assert "ahe" in block.lower() or "ahes" in block.lower()
        assert "do not translate" in block.lower() or "don't translate" in block.lower()

    def test_lock_overrides_detection(self):
        block = language_block("english", "marathi_hinglish")
        assert "Marathi" in block

    def test_unknown_lock_falls_back_to_detected(self):
        block = language_block("english", "unknown")
        assert "English" in block

    def test_none_lock_uses_detected(self):
        block = language_block("hinglish", None)
        assert "Hinglish" in block

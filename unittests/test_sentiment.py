"""
Tests for sentiment parsing:
  parse_sentiment_score, is_uso_roll_window.
"""
from datetime import datetime
from unittest.mock import patch

import pytest

from src import sentiment_analyzer


# ===================================================================
# is_uso_roll_window
# ===================================================================

class TestIsUsoRollWindow:
    def test_within_roll_window(self):
        dt = datetime(2026, 4, 7, 10, 0)
        assert sentiment_analyzer.is_uso_roll_window(dt) is True

    def test_outside_roll_window(self):
        dt = datetime(2026, 4, 15, 10, 0)
        assert sentiment_analyzer.is_uso_roll_window(dt) is False

    def test_boundary_day_5(self):
        dt = datetime(2026, 4, 5, 0, 0)
        assert sentiment_analyzer.is_uso_roll_window(dt) is True

    def test_boundary_day_12(self):
        dt = datetime(2026, 4, 12, 23, 59)
        assert sentiment_analyzer.is_uso_roll_window(dt) is True

    def test_day_4_outside(self):
        dt = datetime(2026, 4, 4, 23, 59)
        assert sentiment_analyzer.is_uso_roll_window(dt) is False

    def test_day_13_outside(self):
        dt = datetime(2026, 4, 13, 0, 0)
        assert sentiment_analyzer.is_uso_roll_window(dt) is False


# ===================================================================
# parse_sentiment_score  —  FinBERT + LLM bias parsing
# ===================================================================

class TestParseSentimentFinBertLLM:
    def test_positive_finbert_bias(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Sentiment Analysis: 5 Positive, 1 Negative, 2 Neutral | Bias: Positive",
            None,
        )
        assert result["finbert_bias"] == "POSITIVE"
        assert result["score"] >= 1

    def test_negative_finbert_bias(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Sentiment Analysis: 1 Positive, 5 Negative, 2 Neutral | Bias: Negative",
            None,
        )
        assert result["finbert_bias"] == "NEGATIVE"
        assert result["score"] <= -1

    def test_neutral_finbert_bias(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Sentiment Analysis: 3 Positive, 3 Negative, 4 Neutral | Bias: Neutral",
            None,
        )
        assert result["finbert_bias"] == "NEUTRAL"

    def test_bullish_llm_sentiment(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None,
            "Overall Sentiment: Bullish\nConfidence: 80\nKey Drivers: supply cut\nTrading Impact: positive",
        )
        assert result["llm_bias"] == "BULLISH"
        assert result["llm_confidence"] == 80
        # High-confidence bullish: score ≥ 2 (1 for bullish + 1 for conf≥75)
        assert result["score"] >= 2

    def test_bearish_llm_sentiment(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None,
            "Overall Sentiment: Bearish\nConfidence: 90\nKey Drivers: demand drop",
        )
        assert result["llm_bias"] == "BEARISH"
        assert result["llm_confidence"] == 90
        assert result["score"] <= -2

    def test_neutral_llm_sentiment(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None,
            "Overall Sentiment: Neutral\nConfidence: 50",
        )
        assert result["llm_bias"] == "NEUTRAL"
        assert result["score"] == 0

    def test_low_confidence_no_extra_point(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None,
            "Overall Sentiment: Bullish\nConfidence: 40",
        )
        assert result["llm_confidence"] == 40
        # Only 1 point for bullish, not 2 (confidence < 75)
        assert result["score"] == 1

    def test_combined_finbert_and_llm(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Bias: Positive",
            "Overall Sentiment: Bullish\nConfidence: 80",
        )
        # +1 finbert + +1 bullish + +1 high-conf bullish = 3
        assert result["score"] == 3
        assert result["bias"] == "BULLISH"


# ===================================================================
# parse_sentiment_score  —  Raw news headline scanning
# ===================================================================

class TestParseSentimentRawNews:
    def test_inventory_build_bearish(self):
        news_raw = [{"headline": "EIA reports inventory build of 5M barrels", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["score"] <= -1
        assert "inventory-build-or-supply-increase" in result["oil_bias_notes"]

    def test_inventory_draw_bullish(self):
        news_raw = [{"headline": "API shows surprise inventory draw in crude stocks", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["score"] >= 1
        assert "inventory-draw-or-supply-disruption" in result["oil_bias_notes"]

    def test_inventory_draw_keyword(self):
        news_raw = [{"headline": "EIA reports large inventory draw", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["score"] >= 1
        assert "inventory-draw-or-supply-disruption" in result["oil_bias_notes"]

    def test_opec_cut_bullish(self):
        news_raw = [{"headline": "OPEC+ announces deeper production cut", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["score"] >= 1
        assert "inventory-draw-or-supply-disruption" in result["oil_bias_notes"]

    def test_supply_increase_bearish(self):
        news_raw = [{"headline": "OPEC+ production increase confirmed", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["score"] <= -1

    def test_pipeline_outage_bullish(self):
        news_raw = [{"headline": "Major pipeline outage in Gulf", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["score"] >= 1

    def test_sanctions_bullish(self):
        news_raw = [{"headline": "New sanctions on Iranian oil", "summary": "sanction imposed"}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["score"] >= 1

    def test_macro_shock_on_attack(self):
        news_raw = [{"headline": "Missile attack on oil facility", "summary": "attack on refinery"}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["macro_shock"] is True

    def test_macro_shock_on_escalation(self):
        news_raw = [{"headline": "Escalation in Middle East tensions", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["macro_shock"] is True

    def test_surprise_build_triggers_shock(self):
        news_raw = [{"headline": "Unexpected inventory surprise build", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["macro_shock"] is True

    def test_roll_date_in_headline(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None, None,
            [{"headline": "USO contract roll date approaching, contango risk", "summary": ""}],
        )
        assert result["roll_date_active"] is True

    def test_large_barrel_surprise_triggers_shock(self):
        news_raw = [{"headline": "unexpected 5.3 million bbl draw reported", "summary": "surprise"}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        assert result["macro_shock"] is True

    def test_small_barrel_no_shock(self):
        news_raw = [{"headline": "1.0 million bbl draw reported", "summary": ""}]
        result = sentiment_analyzer.parse_sentiment_score(None, None, news_raw)
        # No "unexpected" or "surprise" → no shock
        assert result["macro_shock"] is False


# ------------------------------------------------------------------ #
# Gemini quota/backoff behaviour tests
# ------------------------------------------------------------------ #

def test_gemini_quota_error_sets_cooldown(monkeypatch):
    import src.llm_prompter as llm_prompter
    import src.sentiment_analyzer as sa

    class DummyModels:
        def generate_content(self, *a, **k):
            raise Exception("RESOURCE_EXHAUSTED: retry in 47s due to quota limit")

    dummy = type('C', (), {'models': DummyModels()})()
    monkeypatch.setattr(llm_prompter, 'gemini_client', dummy)

    # Reset module-level cooldown state
    sa.gemini_quota_cooldown_until = None
    sa.gemini_quota_last_log_at = None

    result = sa.get_gemini_news_llm_sentiment(["headline"])
    assert "quota cooldown active" in result
    assert "47s" in result


def test_gemini_zero_retry_falls_back(monkeypatch):
    import src.llm_prompter as llm_prompter
    import src.sentiment_analyzer as sa

    class DummyModels:
        def generate_content(self, *a, **k):
            # Include RESOURCE_EXHAUSTED so the quota-path is taken, but with 0s
            # to verify the fallback to the default cooldown.
            raise Exception("RESOURCE_EXHAUSTED: retryDelay': '0s'")

    dummy = type('C', (), {'models': DummyModels()})()
    monkeypatch.setattr(llm_prompter, 'gemini_client', dummy)

    sa.gemini_quota_cooldown_until = None
    sa.gemini_quota_last_log_at = None

    result = sa.get_gemini_news_llm_sentiment(["headline"])
    assert "quota cooldown active" in result
    # fallback uses the module default when the provider reports a non-positive delay
    assert sa._format_retry_seconds(sa.DEFAULT_GEMINI_RETRY_SECONDS) in result


# ===================================================================
# parse_sentiment_score  —  Score clamping
# ===================================================================

class TestParseSentimentScoreClamping:
    def test_score_clamped_at_4(self):
        # Flood with bullish signals
        news_raw = [
            {"headline": "inventory draw", "summary": ""},
            {"headline": "production cut OPEC+ cut", "summary": ""},
            {"headline": "supply disruption pipeline outage", "summary": ""},
            {"headline": "sanction on oil exports", "summary": ""},
        ]
        result = sentiment_analyzer.parse_sentiment_score(
            "Bias: Positive",
            "Overall Sentiment: Bullish\nConfidence: 90",
            news_raw,
        )
        assert result["score"] <= 4

    def test_score_clamped_at_minus_4(self):
        news_raw = [
            {"headline": "inventory build", "summary": ""},
            {"headline": "stockpile build huge surplus", "summary": ""},
            {"headline": "OPEC+ production increase", "summary": ""},
            {"headline": "output increase confirmed", "summary": ""},
            {"headline": "supply increase globally", "summary": ""},
        ]
        result = sentiment_analyzer.parse_sentiment_score(
            "Bias: Negative",
            "Overall Sentiment: Bearish\nConfidence: 95",
            news_raw,
        )
        assert result["score"] >= -4


# ===================================================================
# parse_sentiment_score  —  Bias field
# ===================================================================

class TestParseSentimentBiasField:
    def test_bullish_bias(self):
        result = sentiment_analyzer.parse_sentiment_score("Bias: Positive", None)
        assert result["bias"] == "BULLISH"

    def test_bearish_bias(self):
        result = sentiment_analyzer.parse_sentiment_score("Bias: Negative", None)
        assert result["bias"] == "BEARISH"

    def test_neutral_bias(self):
        result = sentiment_analyzer.parse_sentiment_score(None, None)
        assert result["bias"] == "NEUTRAL"
        assert result["score"] == 0


# ===================================================================
# parse_sentiment_score  —  Edge cases
# ===================================================================

class TestParseSentimentEdgeCases:
    def test_all_none_inputs(self):
        result = sentiment_analyzer.parse_sentiment_score(None, None, None)
        assert result["score"] == 0
        assert result["bias"] == "NEUTRAL"
        assert result["macro_shock"] is False
        assert result["oil_bias_notes"] == []

    def test_empty_headline(self):
        result = sentiment_analyzer.parse_sentiment_score(None, None, [{"headline": "", "summary": ""}])
        assert result["score"] == 0

    def test_empty_news_list(self):
        result = sentiment_analyzer.parse_sentiment_score(None, None, [])
        assert result["score"] == 0

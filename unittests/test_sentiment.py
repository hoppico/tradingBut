"""Tests for the Plutus sentiment parser and oil roll-window helpers."""

from datetime import datetime

from src import sentiment_analyzer


# ===================================================================
# is_uso_roll_window
# ===================================================================

class TestIsUsoRollWindow:
    def test_within_roll_window(self):
        dt = datetime(2026, 4, 7, 10, 0)
        assert sentiment_analyzer.is_oil_roll_window(dt) is True

    def test_outside_roll_window(self):
        dt = datetime(2026, 4, 15, 10, 0)
        assert sentiment_analyzer.is_oil_roll_window(dt) is False

    def test_boundary_day_5(self):
        dt = datetime(2026, 4, 5, 0, 0)
        assert sentiment_analyzer.is_oil_roll_window(dt) is True

    def test_boundary_day_12(self):
        dt = datetime(2026, 4, 12, 23, 59)
        assert sentiment_analyzer.is_oil_roll_window(dt) is True

    def test_day_4_outside(self):
        dt = datetime(2026, 4, 4, 23, 59)
        assert sentiment_analyzer.is_oil_roll_window(dt) is False

    def test_day_13_outside(self):
        dt = datetime(2026, 4, 13, 0, 0)
        assert sentiment_analyzer.is_oil_roll_window(dt) is False


# ===================================================================
# parse_sentiment_score  —  Plutus bias / probability parsing
# ===================================================================


class TestParseSentimentPlutus:
    def test_positive_provider_bias_from_summary(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Plutus Sentiment: Bias: Bullish | Confidence: 72% | Bullish: 72% | Bearish: 18% | Neutral: 10%",
            None,
        )
        assert result["provider_bias"] == "BULLISH"
        assert result["score"] >= 1

    def test_negative_provider_bias_from_summary(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Plutus Sentiment: Bias: Bearish | Confidence: 68% | Bullish: 15% | Bearish: 68% | Neutral: 17%",
            None,
        )
        assert result["provider_bias"] == "BEARISH"
        assert result["score"] <= -1

    def test_neutral_provider_bias_from_summary(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Plutus Sentiment: Bias: Neutral | Confidence: 55% | Bullish: 23% | Bearish: 22% | Neutral: 55%",
            None,
        )
        assert result["provider_bias"] == "NEUTRAL"

    def test_bullish_detail_sets_confidence_and_probabilities(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None,
            "Provider: PLUTUS\nOverall Sentiment: Bullish\nConfidence: 80\nBullish Probability: 80\nBearish Probability: 12\nNeutral Probability: 8\nSummary: supply is tightening\nKey Drivers: OPEC+ discipline, inventory draw\nTrading Impact: near-term upside bias for crude\nRisk Flags: awaiting EIA confirmation",
        )
        assert result["llm_bias"] == "BULLISH"
        assert result["llm_confidence"] == 80
        assert result["bullish_pct"] == 80
        assert result["bearish_pct"] == 12
        assert result["neutral_pct"] == 8
        assert result["summary"] == "supply is tightening"
        assert result["trading_impact"] == "near-term upside bias for crude"
        assert result["score"] >= 2

    def test_bearish_detail_sets_confidence(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None,
            "Provider: PLUTUS\nOverall Sentiment: Bearish\nConfidence: 90\nBullish Probability: 6\nBearish Probability: 90\nNeutral Probability: 4\nSummary: demand tone is deteriorating\nKey Drivers: growth fears, refinery weakness\nTrading Impact: downside pressure for crude\nRisk Flags: headline sentiment may already be priced in",
        )
        assert result["llm_bias"] == "BEARISH"
        assert result["llm_confidence"] == 90
        assert result["score"] <= -2

    def test_low_confidence_no_extra_point(self):
        result = sentiment_analyzer.parse_sentiment_score(
            None,
            "Provider: PLUTUS\nOverall Sentiment: Bullish\nConfidence: 40\nBullish Probability: 55\nBearish Probability: 20\nNeutral Probability: 25",
        )
        assert result["llm_confidence"] == 40
        assert result["score"] == 1

    def test_combined_summary_and_detail_do_not_double_count(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Plutus Sentiment: Bias: Bullish | Confidence: 80% | Bullish: 80% | Bearish: 12% | Neutral: 8%",
            "Provider: PLUTUS\nOverall Sentiment: Bullish\nConfidence: 80\nBullish Probability: 80\nBearish Probability: 12\nNeutral Probability: 8",
        )
        assert result["score"] == 2
        assert result["bias"] == "BULLISH"

    def test_snapshot_defaults_include_effective_guard_fields(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Plutus Sentiment: Bias: Bearish | Confidence: 68% | Bullish: 15% | Bearish: 68% | Neutral: 17%",
            None,
        )
        assert result["technical_trend_conflict"] is False
        assert result["technical_trend_conflict_side"] is None
        assert result["effective_score"] == result["score"]
        assert result["effective_bias"] == result["bias"]
        assert result["effective_llm_bias"] == result["llm_bias"]
        assert result["effective_llm_confidence"] == result["llm_confidence"]


class TestPlutusSentimentPrompt:
    def test_prompt_includes_professional_batch_requirements(self):
        prompt = sentiment_analyzer._build_news_sentiment_prompt(
            ["OPEC+ signals deeper production restraint"],
            news_items=[
                {
                    "datetime": 1776418200,
                    "summary": "Officials flagged tighter supply discipline.",
                }
            ],
        )
        assert "professional energy-market sentiment analyst" in prompt
        assert "bullish_pct, bearish_pct, and neutral_pct" in prompt
        assert "NEWS BATCH" in prompt
        assert "OPEC+ signals deeper production restraint" in prompt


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


# Note: Gemma/local Ollama sentiment provider removed in tradebot-0026; tests
# that exercised the prior Ollama/Gemma paths were removed accordingly.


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
            "Plutus Sentiment: Bias: Bullish | Confidence: 90% | Bullish: 90% | Bearish: 6% | Neutral: 4%",
            "Provider: PLUTUS\nOverall Sentiment: Bullish\nConfidence: 90",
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
            "Plutus Sentiment: Bias: Bearish | Confidence: 95% | Bullish: 3% | Bearish: 95% | Neutral: 2%",
            "Provider: PLUTUS\nOverall Sentiment: Bearish\nConfidence: 95",
            news_raw,
        )
        assert result["score"] >= -4


# ===================================================================
# parse_sentiment_score  —  Bias field
# ===================================================================

class TestParseSentimentBiasField:
    def test_bullish_bias(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Plutus Sentiment: Bias: Bullish | Confidence: 62% | Bullish: 62% | Bearish: 23% | Neutral: 15%",
            None,
        )
        assert result["bias"] == "BULLISH"

    def test_bearish_bias(self):
        result = sentiment_analyzer.parse_sentiment_score(
            "Plutus Sentiment: Bias: Bearish | Confidence: 64% | Bullish: 18% | Bearish: 64% | Neutral: 18%",
            None,
        )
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
        assert result["provider_bias"] == "NEUTRAL"
        assert result["macro_shock"] is False
        assert result["oil_bias_notes"] == []

    def test_empty_headline(self):
        result = sentiment_analyzer.parse_sentiment_score(None, None, [{"headline": "", "summary": ""}])
        assert result["score"] == 0

    def test_empty_news_list(self):
        result = sentiment_analyzer.parse_sentiment_score(None, None, [])
        assert result["score"] == 0

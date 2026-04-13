"""
Tests that mock external APIs (Alpaca, Telegram, Ollama/Gemini, FinBERT)
to verify the bot's integration glue without network calls.
"""
import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from src import config_manager
from src import utilities
from src import sentiment_analyzer
from src import decision_maker
from src import llm_prompter
from src import alpaca_trader
from src import logger as logger_module
from src import telegram_interface
from src import trading_engine


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _lot(lot_id="test_lot", side="BUY", entry=70.0, qty=1, sl=69.0, tp=72.0):
    return {
        "id": lot_id, "side": side, "qty": qty, "entry": entry,
        "sl": sl, "tp": tp, "peak_price": entry, "peak_profit": 0.0,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


@pytest.fixture(autouse=True)
def _reset_gemini_quota_backoff():
    sentiment_analyzer.gemini_quota_cooldown_until = None
    sentiment_analyzer.gemini_quota_last_log_at = None
    yield
    sentiment_analyzer.gemini_quota_cooldown_until = None
    sentiment_analyzer.gemini_quota_last_log_at = None


# ===================================================================
# get_sentiment_score  —  FinBERT pipeline mocked
# ===================================================================

class TestGetSentimentScoreMocked:
    def test_positive_dominates(self, monkeypatch):
        fake_pipe = MagicMock()
        fake_pipe.return_value = [
            {"label": "positive", "score": 0.9},
            {"label": "positive", "score": 0.8},
            {"label": "negative", "score": 0.7},
        ]
        monkeypatch.setattr(sentiment_analyzer, "sentiment_pipe", fake_pipe)
        result = sentiment_analyzer.get_sentiment_score(["good news", "oil up", "oil down"])
        assert "Positive" in result or "Bias: Positive" in result

    def test_negative_dominates(self, monkeypatch):
        fake_pipe = MagicMock()
        fake_pipe.return_value = [
            {"label": "negative", "score": 0.9},
            {"label": "negative", "score": 0.9},
            {"label": "positive", "score": 0.5},
        ]
        monkeypatch.setattr(sentiment_analyzer, "sentiment_pipe", fake_pipe)
        result = sentiment_analyzer.get_sentiment_score(["bad", "worse", "ok"])
        assert "Negative" in result or "Bias: Negative" in result

    def test_neutral_when_tied(self, monkeypatch):
        fake_pipe = MagicMock()
        fake_pipe.return_value = [
            {"label": "positive", "score": 0.8},
            {"label": "negative", "score": 0.8},
        ]
        monkeypatch.setattr(sentiment_analyzer, "sentiment_pipe", fake_pipe)
        result = sentiment_analyzer.get_sentiment_score(["up", "down"])
        assert "Neutral" in result

    def test_no_headlines(self):
        result = sentiment_analyzer.get_sentiment_score([])
        assert "No news" in result

    def test_pipeline_none(self, monkeypatch):
        monkeypatch.setattr(sentiment_analyzer, "sentiment_pipe", None)
        monkeypatch.setattr(sentiment_analyzer, "finbert_init_attempted", True)
        monkeypatch.setattr(sentiment_analyzer, "finbert_error", "test error")
        result = sentiment_analyzer.get_sentiment_score(["some headline"])
        assert "unavailable" in result.lower()


# ===================================================================
# get_local_news_llm_sentiment  —  Ollama mocked
# ===================================================================

class TestGetLocalNewsLlmSentiment:
    def test_returns_content(self, monkeypatch):
        fake_response = {
            "message": {
                "content": "Overall Sentiment: Bullish\nConfidence: 75\nKey Drivers: supply cut\nTrading Impact: positive"
            }
        }
        monkeypatch.setattr(sentiment_analyzer.ollama, "chat", MagicMock(return_value=fake_response))
        result = sentiment_analyzer.get_local_news_llm_sentiment(["Oil prices surge"])
        assert "Bullish" in result

    def test_empty_headlines(self):
        result = sentiment_analyzer.get_local_news_llm_sentiment([])
        assert "No news" in result

    def test_ollama_failure(self, monkeypatch):
        monkeypatch.setattr(sentiment_analyzer.ollama, "chat", MagicMock(side_effect=Exception("connection refused")))
        result = sentiment_analyzer.get_local_news_llm_sentiment(["headline"])
        assert "unavailable" in result.lower()


class TestGetGeminiNewsLlmSentiment:
    def test_quota_error_logs_short_warning_and_sets_cooldown(self, monkeypatch):
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = Exception(
            "429 RESOURCE_EXHAUSTED. Please retry in 36.645450173s. "
            "{'details': [{'retryDelay': '36s'}]}"
        )
        monkeypatch.setattr(llm_prompter, "gemini_client", fake_client)
        warning_spy = MagicMock()
        monkeypatch.setattr(sentiment_analyzer.logger, "warning", warning_spy)

        result = sentiment_analyzer.get_gemini_news_llm_sentiment(["Oil prices surge"])

        assert "quota cooldown active" in result.lower()
        assert fake_client.models.generate_content.call_count == 1
        assert warning_spy.call_count == 1
        assert sentiment_analyzer.gemini_quota_cooldown_until is not None

    def test_active_quota_cooldown_skips_provider_call_and_extra_logging(self, monkeypatch):
        fake_client = MagicMock()
        monkeypatch.setattr(llm_prompter, "gemini_client", fake_client)
        warning_spy = MagicMock()
        monkeypatch.setattr(sentiment_analyzer.logger, "warning", warning_spy)
        sentiment_analyzer.gemini_quota_cooldown_until = datetime.now() + sentiment_analyzer.timedelta(seconds=30)

        result = sentiment_analyzer.get_gemini_news_llm_sentiment(["Oil prices surge"])

        assert "quota cooldown active" in result.lower()
        assert fake_client.models.generate_content.call_count == 0
        assert warning_spy.call_count == 0


# ===================================================================
# extract_ollama_content
# ===================================================================

class TestExtractOllamaContent:
    def test_dict_response(self):
        resp = {"message": {"content": "hello world"}}
        assert sentiment_analyzer.extract_ollama_content(resp) == "hello world"

    def test_object_response(self):
        msg = MagicMock()
        msg.content = "test content"
        resp = MagicMock()
        resp.message = msg
        assert sentiment_analyzer.extract_ollama_content(resp) == "test content"

    def test_plain_string(self):
        assert sentiment_analyzer.extract_ollama_content("raw text") == "raw text"

    def test_empty_content(self):
        resp = {"message": {"content": ""}}
        assert sentiment_analyzer.extract_ollama_content(resp) == ""


# ===================================================================
# escape_telegram_html
# ===================================================================

class TestEscapeTelegramHtml:
    def test_escapes_angle_brackets(self):
        assert "&lt;" in utilities.escape_telegram_html("<script>")
        assert "&gt;" in utilities.escape_telegram_html("<script>")

    def test_escapes_ampersand(self):
        assert "&amp;" in utilities.escape_telegram_html("A & B")

    def test_preserves_normal_text(self):
        assert utilities.escape_telegram_html("hello") == "hello"


# ===================================================================
# is_shortable_symbol  —  mocked Alpaca client
# ===================================================================

class TestIsShortableSymbol:
    def test_shortable(self, monkeypatch):
        mock_account = MagicMock()
        mock_account.shorting_enabled = True
        mock_asset = MagicMock()
        mock_asset.shortable = True
        mock_asset.easy_to_borrow = True
        mock_client = MagicMock()
        mock_client.get_account.return_value = mock_account
        mock_client.get_asset.return_value = mock_asset
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)
        assert alpaca_trader.is_shortable_symbol() is True

    def test_not_shortable(self, monkeypatch):
        mock_account = MagicMock()
        mock_account.shorting_enabled = True
        mock_asset = MagicMock()
        mock_asset.shortable = False
        mock_asset.easy_to_borrow = True
        mock_client = MagicMock()
        mock_client.get_account.return_value = mock_account
        mock_client.get_asset.return_value = mock_asset
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)
        assert alpaca_trader.is_shortable_symbol() is False

    def test_not_easy_to_borrow(self, monkeypatch):
        mock_account = MagicMock()
        mock_account.shorting_enabled = True
        mock_asset = MagicMock()
        mock_asset.shortable = True
        mock_asset.easy_to_borrow = False
        mock_client = MagicMock()
        mock_client.get_account.return_value = mock_account
        mock_client.get_asset.return_value = mock_asset
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)
        assert alpaca_trader.is_shortable_symbol() is False

    def test_api_failure_returns_false(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.get_account.side_effect = Exception("API down")
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)
        assert alpaca_trader.is_shortable_symbol() is False


# ===================================================================
# safe_submit_order  —  mocked, verify rejection handling
# ===================================================================

class TestSafeSubmitOrder:
    @pytest.mark.asyncio
    async def test_successful_order(self, monkeypatch):
        mock_order = MagicMock()
        mock_order.status = "accepted"
        mock_client = MagicMock()
        mock_client.submit_order.return_value = mock_order
        mock_client.get_all_positions.return_value = []
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = MagicMock()
        result = await alpaca_trader.safe_submit_order(mock_app, order_req, "USO", price=70.0)
        assert result is not None

    @pytest.mark.asyncio
    async def test_rejected_order_returns_none(self, monkeypatch):
        mock_order = MagicMock()
        mock_order.status = "rejected"
        mock_order.reject_reason = "insufficient funds"
        mock_client = MagicMock()
        mock_client.submit_order.return_value = mock_order
        mock_client.get_all_positions.return_value = []
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = MagicMock()
        result = await alpaca_trader.safe_submit_order(mock_app, order_req, "USO", price=70.0)
        assert result is None

    @pytest.mark.asyncio
    async def test_exception_returns_none(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.submit_order.side_effect = Exception("network error")
        mock_client.get_all_positions.return_value = []
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = MagicMock()
        result = await alpaca_trader.safe_submit_order(mock_app, order_req, "USO", price=70.0)
        assert result is None


class TestGetOrderFillPrice:
    @pytest.mark.asyncio
    async def test_prefers_broker_fill_over_quote_fallback(self, monkeypatch):
        submitted_order = MagicMock()
        submitted_order.id = "order-123"
        submitted_order.filled_avg_price = None

        refreshed_order = MagicMock()
        refreshed_order.filled_avg_price = "69.92"
        refreshed_order.status = "filled"

        mock_client = MagicMock()
        mock_client.get_order_by_id.return_value = refreshed_order
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)

        fill_price = await alpaca_trader.get_order_fill_price(submitted_order, fallback_price=70.12)

        assert fill_price == pytest.approx(69.92)
        assert fill_price != pytest.approx(70.12)


class TestGetLatestMarketPrice:
    @pytest.mark.asyncio
    async def test_returns_fallback_and_logs_price_sync_error(self, monkeypatch):
        mock_data_client = MagicMock()
        mock_data_client.get_stock_bars.side_effect = Exception("feed down")
        monkeypatch.setattr(alpaca_trader, "data_client", mock_data_client)
        error_log = MagicMock()
        monkeypatch.setattr(alpaca_trader.logger, "error", error_log)

        result = await alpaca_trader.get_latest_market_price("USO", fallback_price=70.25)

        assert result == pytest.approx(70.25)
        error_log.assert_called_once()
        assert "[PRICE_SYNC_ERROR]" in error_log.call_args.args[0]


class TestFetchTechnicalMarketData:
    @pytest.mark.asyncio
    async def test_requests_latest_bars_using_end_timestamp(self, monkeypatch):
        requests = []

        def _fake_get_stock_bars(request):
            requests.append(request)
            bars = MagicMock()
            index = pd.date_range("2026-04-10 09:30", periods=80, freq="1min", tz="America/New_York")
            bars.df = pd.DataFrame(
                {
                    "open": [70.0 + i * 0.01 for i in range(80)],
                    "high": [70.1 + i * 0.01 for i in range(80)],
                    "low": [69.9 + i * 0.01 for i in range(80)],
                    "close": [70.0 + i * 0.01 for i in range(80)],
                    "volume": [1000.0 + i for i in range(80)],
                },
                index=index,
            )
            bars.data = {config_manager.TARGET_SYMBOL: [object()]}
            return bars

        monkeypatch.setattr(trading_engine, "data_client", MagicMock(get_stock_bars=_fake_get_stock_bars))
        monkeypatch.setattr(trading_engine, "compute_technical_signals", MagicMock(return_value="tech"))
        monkeypatch.setattr(trading_engine, "build_market_rule_inputs", MagicMock(return_value={"price": 70.79, "atr": 0.2}))
        monkeypatch.setattr(trading_engine, "compute_higher_tf_context", MagicMock(return_value={"trend_regime": "CONFIRMED_TREND"}))
        monkeypatch.setattr(trading_engine, "send_telegram_error", AsyncMock())

        app = MagicMock()
        app.bot = AsyncMock()

        price, tech, rule_inputs = await trading_engine._fetch_technical_market_data(app)

        assert price == pytest.approx(70.79)
        assert tech == "tech"
        assert rule_inputs["htf"]["trend_regime"] == "CONFIRMED_TREND"
        assert len(requests) == 2
        assert requests[0].end is not None
        assert requests[1].end is not None
        assert getattr(requests[0], "start", None) is None
        assert getattr(requests[1], "start", None) is None

    @pytest.mark.asyncio
    async def test_reindexes_sparse_minute_bars_before_rule_inputs(self, monkeypatch):
        captured_lengths = []

        def _fake_get_stock_bars(request):
            bars = MagicMock()
            sparse_index = pd.date_range(
                "2026-04-10 12:02",
                periods=25,
                freq="4min",
                tz="UTC",
            )
            multi_index = pd.MultiIndex.from_arrays(
                [[config_manager.TARGET_SYMBOL] * len(sparse_index), sparse_index],
                names=["symbol", "timestamp"],
            )
            bars.df = pd.DataFrame(
                {
                    "open": [70.0 + i * 0.01 for i in range(len(sparse_index))],
                    "high": [70.1 + i * 0.01 for i in range(len(sparse_index))],
                    "low": [69.9 + i * 0.01 for i in range(len(sparse_index))],
                    "close": [70.0 + i * 0.01 for i in range(len(sparse_index))],
                    "volume": [1000.0 + i for i in range(len(sparse_index))],
                    "trade_count": [10 + i for i in range(len(sparse_index))],
                },
                index=multi_index,
            )
            bars.data = {config_manager.TARGET_SYMBOL: [object()]}
            return bars

        def _capture_rule_inputs(df):
            captured_lengths.append(len(df))
            return {"price": float(df.iloc[-1]["close"]), "atr": 0.2}

        monkeypatch.setattr(
            trading_engine,
            "data_client",
            MagicMock(get_stock_bars=_fake_get_stock_bars),
        )
        monkeypatch.setattr(trading_engine, "compute_technical_signals", MagicMock(return_value="tech"))
        monkeypatch.setattr(trading_engine, "build_market_rule_inputs", MagicMock(side_effect=_capture_rule_inputs))
        monkeypatch.setattr(trading_engine, "compute_higher_tf_context", MagicMock(return_value=None))
        monkeypatch.setattr(trading_engine, "send_telegram_error", AsyncMock())

        app = MagicMock()
        app.bot = AsyncMock()

        price, tech, rule_inputs = await trading_engine._fetch_technical_market_data(app)

        assert tech == "tech"
        assert price == pytest.approx(rule_inputs["price"])
        assert captured_lengths
        assert captured_lengths[0] == 97



class TestGetMarketDataVolatileBypass:
    @pytest.mark.asyncio
    async def test_skips_sentiment_fetch_in_volatile_regime(self, monkeypatch):
        volatile_rule_inputs = {
            "price": 70.40,
            "atr": 0.35,
            "market_regime": "VOLATILE",
            "market_regime_reason": "ATR x1.80 and BBW x1.60",
        }
        monkeypatch.setattr(
            trading_engine,
            "_fetch_technical_market_data",
            AsyncMock(return_value=(70.40, "tech", volatile_rule_inputs)),
        )
        sentiment_fetch = AsyncMock(side_effect=AssertionError("sentiment fetch should be bypassed"))
        monkeypatch.setattr(trading_engine, "_fetch_sentiment_market_data", sentiment_fetch)

        app = MagicMock()
        result = await trading_engine.get_market_data(app)

        assert result[0] == pytest.approx(70.40)
        assert result[1] == "tech"
        assert result[2]["market_regime"] == "VOLATILE"
        assert result[3] == ""
        assert result[4] == []
        assert "bypassed" in result[5].lower()
        assert "bypassed" in result[6].lower()
        assert result[7]["llm_bias"] == "BYPASSED"
        sentiment_fetch.assert_not_awaited()


class TestRouteTradeDecision:
    @pytest.mark.asyncio
    async def test_volatile_regime_bypasses_llm_and_uses_scalp_router(self, monkeypatch):
        quote_snapshot = {"bid_price": 69.98, "ask_price": 70.00, "spread": 0.02}
        scalp_payload = {
            "new_trade_decision": "BUY",
            "new_trade_sl": 69.60,
            "new_trade_tp": 70.60,
            "manage_open_positions": {},
            "reason": "SCALP BUY",
            "detailed_reasoning": "LLM bypassed.",
            "execution_mode": "SCALP_FAST_PATH",
            "llm_bypassed": True,
        }
        get_quote = AsyncMock(return_value=quote_snapshot)
        scalp_strategy = MagicMock(return_value=scalp_payload)
        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", get_quote)
        monkeypatch.setattr(trading_engine, "execute_scalp_strategy", scalp_strategy)
        monkeypatch.setattr(
            trading_engine,
            "get_ai_decision",
            AsyncMock(side_effect=AssertionError("LLM path should be bypassed")),
        )

        result = await trading_engine.route_trade_decision(
            app=MagicMock(),
            lot_mark_price=70.0,
            tech="tech",
            news_txt="",
            news_raw=[],
            news_sentiment="",
            news_llm_sentiment="",
            is_open=True,
            ledger=[],
            decision_context={
                "rule_inputs": {"market_regime": "VOLATILE"},
                "entry_rule_snapshot": {"buy_hard_blocked": False},
                "lot_management_snapshots": {},
            },
        )

        assert result["execution_mode"] == "SCALP_FAST_PATH"
        assert result["llm_bypassed"] is True
        get_quote.assert_awaited_once_with(config_manager.TARGET_SYMBOL)
        scalp_strategy.assert_called_once()

    @pytest.mark.asyncio
    async def test_normal_regime_keeps_standard_ai_path(self, monkeypatch):
        ai_payload = {
            "new_trade_decision": "HOLD",
            "manage_open_positions": {},
            "reason": "Normal flow",
            "detailed_reasoning": "Normal flow",
        }
        get_ai = AsyncMock(return_value=ai_payload)
        monkeypatch.setattr(trading_engine, "get_ai_decision", get_ai)
        monkeypatch.setattr(
            trading_engine,
            "get_latest_quote_snapshot",
            AsyncMock(side_effect=AssertionError("quote path should not run in normal regime")),
        )

        result = await trading_engine.route_trade_decision(
            app=MagicMock(),
            lot_mark_price=70.0,
            tech="tech",
            news_txt="news",
            news_raw=[{"headline": "headline"}],
            news_sentiment="sentiment",
            news_llm_sentiment="llm sentiment",
            is_open=True,
            ledger=[],
            decision_context={
                "rule_inputs": {"market_regime": "NORMAL"},
                "entry_rule_snapshot": {},
                "lot_management_snapshots": {},
            },
        )

        assert result == ai_payload
        get_ai.assert_awaited_once()


class TestBuildInternalLot:
    def test_builds_distinct_per_lot_risk_state(self):
        lot = alpaca_trader.build_internal_lot(
            "BUY",
            1,
            70.25,
            entry_order_id="order-123",
            sl=69.40,
            tp=72.10,
            lot_id="lot-1",
            created_at="2026-04-10 09:30:00",
        )

        assert lot["id"] == "lot-1"
        assert lot["entry"] == pytest.approx(70.25)
        assert lot["entry_fill_price"] == pytest.approx(70.25)
        assert lot["entry_order_id"] == "order-123"
        assert lot["sl"] == pytest.approx(69.40)
        assert lot["tp"] == pytest.approx(72.10)


class TestCmdStatusUsesPerLotPnl:
    @pytest.mark.asyncio
    async def test_reports_distinct_per_lot_pnls_even_when_broker_position_is_aggregate(self, monkeypatch):
        account = MagicMock()
        account.equity = "10000.00"
        mock_client = MagicMock()
        mock_client.get_account.return_value = account
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)

        position = MagicMock()
        position.symbol = "USO"
        position.qty = "2"
        position.avg_entry_price = "75.0"
        position.current_price = "78.0"
        position.unrealized_pl = "6.0"
        position.unrealized_plpc = "0.04"
        position_snapshot = alpaca_trader.get_position_pnl_snapshot(position, 90.0)
        lot_a = alpaca_trader.build_internal_lot("BUY", 1, 70.0, lot_id="lot_a", sl=69.0, tp=80.0)
        lot_b = alpaca_trader.build_internal_lot("BUY", 1, 80.0, lot_id="lot_b", sl=78.0, tp=84.0)

        monkeypatch.setattr(
            alpaca_trader,
            "refresh_broker_state",
            AsyncMock(return_value=(position, [lot_a, lot_b], [], position_snapshot)),
        )
        monkeypatch.setattr(
            alpaca_trader,
            "get_latest_market_price",
            AsyncMock(return_value=78.0),
        )

        update = MagicMock()
        update.effective_user.id = telegram_interface.MY_ID
        update.message = MagicMock()
        update.message.reply_text = AsyncMock()
        context = MagicMock()

        await telegram_interface.cmd_status(update, context)

        sent_text = update.message.reply_text.await_args.args[0]
        assert "Per-LOT Unrealized P&amp;L: +8.00 (+11.43%)" in sent_text
        assert "Per-LOT Unrealized P&amp;L: -2.00 (-2.50%)" in sent_text
        assert "EntryFill: $70.00" in sent_text
        assert "EntryFill: $80.00" in sent_text

    @pytest.mark.asyncio
    async def test_reports_pnl_sanity_alert_when_lot_sum_mismatches_alpaca(self, monkeypatch):
        account = MagicMock()
        account.equity = "10000.00"
        mock_client = MagicMock()
        mock_client.get_account.return_value = account
        monkeypatch.setattr(alpaca_trader, "trading_client", mock_client)

        position = MagicMock()
        position.symbol = "USO"
        position.qty = "200"
        position.avg_entry_price = "75.0"
        position.current_price = "75.25"
        position.unrealized_pl = "40.0"
        position.unrealized_plpc = str(40.0 / (75.0 * 200.0))
        position_snapshot = alpaca_trader.get_position_pnl_snapshot(position, 0.0)
        lot_a = alpaca_trader.build_internal_lot("BUY", 100, 70.0, lot_id="lot_a", sl=69.0, tp=80.0)
        lot_b = alpaca_trader.build_internal_lot("BUY", 100, 80.0, lot_id="lot_b", sl=78.0, tp=84.0)

        monkeypatch.setattr(
            alpaca_trader,
            "refresh_broker_state",
            AsyncMock(return_value=(position, [lot_a, lot_b], [], position_snapshot)),
        )
        monkeypatch.setattr(
            alpaca_trader,
            "get_latest_market_price",
            AsyncMock(return_value=75.25),
        )

        update = MagicMock()
        update.effective_user.id = telegram_interface.MY_ID
        update.message = MagicMock()
        update.message.reply_text = AsyncMock()
        context = MagicMock()

        await telegram_interface.cmd_status(update, context)

        sent_text = update.message.reply_text.await_args.args[0]
        assert "PnL sanity check FAILED" in sent_text
        assert "lot sum $50.00 vs Alpaca $40.00" in sent_text
        assert "Using Alpaca aggregate position P&amp;L as the total reference while the lot ledger is reconciled." in sent_text


# ===================================================================
# Compact summary helpers
# ===================================================================

class TestCompactTechnicalSummary:
    def test_from_rule_inputs(self):
        rule_inputs = {
            "rsi": 55.0, "rsi_state": "NEUTRAL",
            "macd_signal": "BULLISH", "macd_momentum_state": "STRENGTHENING",
            "adx": 28.0, "adx_slope": 0.3, "atr": 0.15,
            "vwap": 70.5, "price_vs_vwap": "ABOVE", "obv_signal": "BULLISH",
        }
        result = decision_maker.compact_technical_summary(rule_inputs=rule_inputs)
        assert "RSI" in result
        assert "MACD" in result
        assert "ADX" in result

    def test_unavailable(self):
        result = decision_maker.compact_technical_summary(tech_summary="Technical signals currently unavailable.")
        assert result == "Math unavailable"


class TestCompactSentimentSummary:
    def test_with_snapshot(self):
        snap = {"score": 2, "bias": "BULLISH", "finbert_bias": "POSITIVE",
                "llm_bias": "BULLISH", "llm_confidence": 80}
        result = decision_maker.compact_sentiment_summary("", "", sentiment_snapshot=snap)
        assert "BULLISH" in result
        assert "80%" in result

    def test_without_snapshot(self):
        result = decision_maker.compact_sentiment_summary(
            "Bias: Positive",
            "Overall Sentiment: Bullish\nConfidence: 75",
        )
        assert "Positive" in result
        assert "Bullish" in result


# ===================================================================
# format helpers
# ===================================================================

class TestFormatProfitLabel:
    def test_gain(self):
        assert "GAIN" in logger_module.format_profit_label(5.25)
        assert "+$5.25" in logger_module.format_profit_label(5.25)

    def test_loss(self):
        assert "LOSS" in logger_module.format_profit_label(-3.50)
        assert "-$3.50" in logger_module.format_profit_label(-3.50)

    def test_flat(self):
        assert "FLAT" in logger_module.format_profit_label(0.0)


class TestIsExecutedTradeReportDecision:
    def test_buy_submit(self):
        assert logger_module.is_executed_trade_report_decision("BUY SUBMIT") is True

    def test_close_submit(self):
        assert logger_module.is_executed_trade_report_decision("CLOSE SUBMIT lot_abc") is True

    def test_hold(self):
        assert logger_module.is_executed_trade_report_decision("HOLD") is False

    def test_manage(self):
        assert logger_module.is_executed_trade_report_decision("MANAGE/HOLD") is False


# ===================================================================
# normalize_numeric_fields / insert_missing_commas
# ===================================================================

class TestNormalizeNumericFields:
    def test_evaluates_expression(self):
        text = '{"new_trade_sl": 70 - 0.5, "new_trade_tp": 70 + 1.5}'
        result = llm_prompter.normalize_numeric_fields(text)
        assert "69.5" in result
        assert "71.5" in result

    def test_preserves_plain_numbers(self):
        text = '{"new_trade_sl": 69.5}'
        result = llm_prompter.normalize_numeric_fields(text)
        assert "69.5" in result


class TestInsertMissingCommas:
    def test_inserts_comma(self):
        text = '{\n"a": 1\n"b": 2\n}'
        result = llm_prompter.insert_missing_commas(text)
        assert '"a": 1,' in result


class TestFormatReasoningMessage:
    def test_includes_detailed_sentences(self):
        message = telegram_interface.format_reasoning_message(
            "Buy approved.",
            "Buy approved. Weighted confluence flipped bullish. Reversal buy setup is active.",
        )
        assert "<b>Reason:</b>" in message
        assert "<b>Detail:</b>" in message
        assert "- Weighted confluence flipped bullish." in message

    def test_no_change_when_valid(self):
        text = '{\n"a": 1,\n"b": 2\n}'
        result = llm_prompter.insert_missing_commas(text)
        assert result == text

"""
Tests that mock external APIs (broker, Telegram, Ollama/Gemini, Plutus)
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
from src import mt5_trader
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
    # Gemma/local quota backoff state removed in tradebot-0026; no-op fixture
    yield


# ===================================================================
# get_sentiment_score  —  Plutus sentiment mocked
# ===================================================================

class TestGetSentimentScoreMocked:
    def test_positive_dominates(self, monkeypatch):
        monkeypatch.setattr(
            sentiment_analyzer,
            "_request_plutus_sentiment_payload",
            lambda headlines, news_items=None: {
                "market_bias": "BULLISH",
                "confidence_pct": 78,
                "bullish_pct": 78,
                "bearish_pct": 12,
                "neutral_pct": 10,
                "summary": "tightening supply tone",
                "key_drivers": ["supply cut"],
                "trading_impact": "near-term upside bias",
                "risk_flags": ["awaiting EIA"],
            },
        )
        result = sentiment_analyzer.get_sentiment_score(["good news", "oil up", "oil down"])
        assert "Bullish" in result
        assert "78%" in result

    def test_negative_dominates(self, monkeypatch):
        monkeypatch.setattr(
            sentiment_analyzer,
            "_request_plutus_sentiment_payload",
            lambda headlines, news_items=None: {
                "market_bias": "BEARISH",
                "confidence_pct": 81,
                "bullish_pct": 9,
                "bearish_pct": 81,
                "neutral_pct": 10,
                "summary": "demand tone is weakening",
                "key_drivers": ["demand drop"],
                "trading_impact": "near-term downside bias",
                "risk_flags": ["mixed macro data"],
            },
        )
        result = sentiment_analyzer.get_sentiment_score(["bad", "worse", "ok"])
        assert "Bearish" in result
        assert "81%" in result

    def test_neutral_when_tied(self, monkeypatch):
        monkeypatch.setattr(
            sentiment_analyzer,
            "_request_plutus_sentiment_payload",
            lambda headlines, news_items=None: {
                "market_bias": "NEUTRAL",
                "confidence_pct": 55,
                "bullish_pct": 20,
                "bearish_pct": 25,
                "neutral_pct": 55,
                "summary": "headline mix is balanced",
                "key_drivers": ["mixed signals"],
                "trading_impact": "limited directional edge",
                "risk_flags": ["choppy tape"],
            },
        )
        result = sentiment_analyzer.get_sentiment_score(["up", "down"])
        assert "Neutral" in result

    def test_no_headlines(self):
        result = sentiment_analyzer.get_sentiment_score([])
        assert "No news" in result

    def test_pipeline_none(self, monkeypatch):
        monkeypatch.setattr(
            sentiment_analyzer,
            "_request_plutus_sentiment_payload",
            MagicMock(side_effect=RuntimeError("test error")),
        )
        result = sentiment_analyzer.get_sentiment_score(["some headline"])
        assert "unavailable" in result.lower()


# The old FinBERT-only path was replaced by the local Plutus sentiment model.
# These tests keep the rest of the bot isolated from the live Ollama runtime.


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
# is_shortable_symbol  —  mocked broker client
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
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        assert mt5_trader.is_shortable_symbol() is True

    def test_not_shortable(self, monkeypatch):
        mock_account = MagicMock()
        mock_account.shorting_enabled = True
        mock_asset = MagicMock()
        mock_asset.shortable = False
        mock_asset.easy_to_borrow = True
        mock_client = MagicMock()
        mock_client.get_account.return_value = mock_account
        mock_client.get_asset.return_value = mock_asset
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        assert mt5_trader.is_shortable_symbol() is False

    def test_not_easy_to_borrow(self, monkeypatch):
        mock_account = MagicMock()
        mock_account.shorting_enabled = True
        mock_asset = MagicMock()
        mock_asset.shortable = True
        mock_asset.easy_to_borrow = False
        mock_client = MagicMock()
        mock_client.get_account.return_value = mock_account
        mock_client.get_asset.return_value = mock_asset
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        assert mt5_trader.is_shortable_symbol() is False

    def test_api_failure_returns_false(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.get_account.side_effect = Exception("API down")
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        assert mt5_trader.is_shortable_symbol() is False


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
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = MagicMock()
        result = await mt5_trader.safe_submit_order(mock_app, order_req, "USO", price=70.0)
        assert result is not None

    @pytest.mark.asyncio
    async def test_rejected_order_returns_none(self, monkeypatch):
        mock_order = MagicMock()
        mock_order.status = "rejected"
        mock_order.reject_reason = "insufficient funds"
        mock_client = MagicMock()
        mock_client.submit_order.return_value = mock_order
        mock_client.get_all_positions.return_value = []
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = MagicMock()
        result = await mt5_trader.safe_submit_order(mock_app, order_req, "USO", price=70.0)
        assert result is None

    @pytest.mark.asyncio
    async def test_exception_returns_none(self, monkeypatch):
        mock_client = MagicMock()
        mock_client.submit_order.side_effect = Exception("network error")
        mock_client.get_all_positions.return_value = []
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = MagicMock()
        result = await mt5_trader.safe_submit_order(mock_app, order_req, "USO", price=70.0)
        assert result is None

    @pytest.mark.asyncio
    async def test_retries_advanced_order_stop_threshold_once(self, monkeypatch):
        first_error = Exception(
            json.dumps(
                {
                    "base_price": "123.18",
                    "code": 42210000,
                    "message": "stop_loss.stop_price must be <= base_price - 0.01",
                }
            )
        )
        successful_order = {"id": "entry-1", "status": "accepted"}

        class DummyStopLoss:
            def __init__(self, stop_price):
                self.stop_price = stop_price

        class DummyTakeProfit:
            def __init__(self, limit_price):
                self.limit_price = limit_price

        class DummyOrderRequest:
            side = "BUY"
            stop_loss = DummyStopLoss(123.17)
            take_profit = DummyTakeProfit(123.30)

        mock_client = MagicMock()
        mock_client.submit_order.side_effect = [first_error, successful_order]
        mock_client.get_all_positions.return_value = []
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        monkeypatch.setattr(mt5_trader, "get_order_fill_price", AsyncMock(return_value=0.0))

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = DummyOrderRequest()

        result = await mt5_trader.safe_submit_order(
            mock_app,
            order_req,
            "USO",
            price=123.20,
            context="New Entry",
        )

        assert result == successful_order
        assert mock_client.submit_order.call_count == 2
        assert order_req.stop_loss.stop_price == pytest.approx(123.16)

    @pytest.mark.asyncio
    async def test_retries_advanced_order_take_profit_threshold_once(self, monkeypatch):
        first_error = Exception(
            json.dumps(
                {
                    "base_price": "124.27",
                    "code": 42210000,
                    "message": "take_profit.limit_price must be >= base_price + 0.01",
                }
            )
        )
        successful_order = {"id": "entry-2", "status": "accepted"}

        class DummyStopLoss:
            def __init__(self, stop_price):
                self.stop_price = stop_price

        class DummyTakeProfit:
            def __init__(self, limit_price):
                self.limit_price = limit_price

        class DummyOrderRequest:
            side = "BUY"
            stop_loss = DummyStopLoss(124.20)
            take_profit = DummyTakeProfit(124.28)

        mock_client = MagicMock()
        mock_client.submit_order.side_effect = [first_error, successful_order]
        mock_client.get_all_positions.return_value = []
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        monkeypatch.setattr(mt5_trader, "get_order_fill_price", AsyncMock(return_value=0.0))

        mock_app = MagicMock()
        mock_app.bot = AsyncMock()
        order_req = DummyOrderRequest()

        result = await mt5_trader.safe_submit_order(
            mock_app,
            order_req,
            "USO",
            price=124.25,
            context="New Entry",
        )

        assert result == successful_order
        assert mock_client.submit_order.call_count == 2
        assert order_req.take_profit.limit_price == pytest.approx(124.29)


class TestCancelLotBrokerProtection:
    @pytest.mark.asyncio
    async def test_waits_for_cancel_to_clear_before_removing_metadata(self, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_cancel",
            sl=69.0,
            tp=72.0,
        )
        lot["tp_order_id"] = "tp-1"
        lot["risk_order_group_id"] = "grp-1"
        lot["risk_order_class"] = "OCO"

        mock_client = MagicMock()
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        open_order_snapshots = [
            [{"id": "tp-1"}, {"id": "grp-1"}],
            [],
        ]

        def fake_get_open_orders_for_symbol(_symbol):
            return open_order_snapshots.pop(0) if open_order_snapshots else []

        sleep_mock = AsyncMock()

        monkeypatch.setattr(mt5_trader, "get_open_orders_for_symbol", fake_get_open_orders_for_symbol)
        monkeypatch.setattr(mt5_trader.asyncio, "sleep", sleep_mock)

        result = await mt5_trader.cancel_lot_broker_protection(lot)

        assert result["cancel_pending"] is False
        assert result["broker_changed"] is True
        assert result["ledger_changed"] is True
        assert lot["tp_order_id"] is None
        assert lot["risk_order_group_id"] is None
        sleep_mock.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_keeps_metadata_when_cancel_is_still_pending(self, monkeypatch):
        lot = mt5_trader.build_internal_lot(
            "BUY",
            1,
            70.0,
            lot_id="lot_cancel_pending",
            sl=69.0,
            tp=72.0,
        )
        lot["tp_order_id"] = "tp-2"
        lot["risk_order_group_id"] = "grp-2"
        lot["risk_order_class"] = "OCO"

        mock_client = MagicMock()
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)
        monkeypatch.setattr(mt5_trader, "PROTECTIVE_CANCEL_SETTLE_ATTEMPTS", 1)
        monkeypatch.setattr(
            mt5_trader,
            "get_open_orders_for_symbol",
            lambda _symbol: [{"id": "tp-2"}, {"id": "grp-2"}],
        )

        result = await mt5_trader.cancel_lot_broker_protection(lot)

        assert result["cancel_pending"] is True
        assert result["ledger_changed"] is False
        assert lot["tp_order_id"] == "tp-2"
        assert lot["risk_order_group_id"] == "grp-2"
        assert "pending" in result["error"]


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
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        fill_price = await mt5_trader.get_order_fill_price(submitted_order, fallback_price=70.12)

        assert fill_price == pytest.approx(69.92)
        assert fill_price != pytest.approx(70.12)


class TestGetLatestMarketPrice:
    @pytest.mark.asyncio
    async def test_returns_fallback_and_logs_price_sync_error(self, monkeypatch):
        mock_data_client = MagicMock()
        mock_data_client.get_stock_bars.side_effect = Exception("feed down")
        monkeypatch.setattr(mt5_trader, "data_client", mock_data_client)
        error_log = MagicMock()
        monkeypatch.setattr(mt5_trader.logger, "error", error_log)

        result = await mt5_trader.get_latest_market_price("USO", fallback_price=70.25)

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



class TestGetMarketDataVolatileFlow:
    @pytest.mark.asyncio
    async def test_fetches_sentiment_even_in_volatile_regime(self, monkeypatch):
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
        sentiment_fetch = AsyncMock(return_value=(
            "headline text",
            [{"headline": "headline"}],
            "Plutus sentiment",
            "Plutus detail",
            {"score": 1, "llm_bias": "NEUTRAL", "provider": "PLUTUS"},
        ))
        monkeypatch.setattr(trading_engine, "_fetch_sentiment_market_data", sentiment_fetch)

        app = MagicMock()
        result = await trading_engine.get_market_data(app)

        assert result[0] == pytest.approx(70.40)
        assert result[1] == "tech"
        assert result[2]["market_regime"] == "VOLATILE"
        assert result[3] == "headline text"
        assert result[4] == [{"headline": "headline"}]
        assert result[5] == "Plutus sentiment"
        assert result[6] == "Plutus detail"
        assert result[7]["llm_bias"] == "NEUTRAL"
        sentiment_fetch.assert_awaited_once()


class TestFetchSentimentMarketData:
    @pytest.mark.asyncio
    async def test_maps_logical_oil_symbol_to_finnhub_company_ticker(self, monkeypatch):
        monkeypatch.setattr(config_manager, "TARGET_SYMBOL", "OIL")
        monkeypatch.setattr(config_manager, "FINNHUB_KEY", "test-finnhub")
        monkeypatch.setattr(
            trading_engine,
            "get_oil_market_session_snapshot",
            lambda reference_time=None: {
                "selected_market": "WTI",
                "preferred_market": "WTI",
                "active_markets": ["WTI"],
            },
        )

        requested_urls = []

        class DummyResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return [{
                    "headline": "OPEC+ signals tighter output discipline",
                    "summary": "Supply tone remains firm.",
                    "datetime": 1776418200,
                }]

        def fake_get(url, timeout=10):
            requested_urls.append(url)
            return DummyResponse()

        sentiment = AsyncMock(return_value=("Plutus sentiment", "Plutus detail"))
        parsed_snapshot = {"score": 1, "bias": "BULLISH"}
        monkeypatch.setattr(trading_engine.requests, "get", fake_get)
        monkeypatch.setattr(trading_engine, "analyze_news_sentiment_async", sentiment)
        monkeypatch.setattr(trading_engine, "parse_sentiment_score", MagicMock(return_value=parsed_snapshot))
        monkeypatch.setattr(trading_engine, "send_telegram_error", AsyncMock())

        news_txt, news_raw, news_sentiment, news_llm_sentiment, snapshot = await trading_engine._fetch_sentiment_market_data(MagicMock())

        assert requested_urls
        assert all("symbol=OIL" not in url for url in requested_urls)
        assert "symbol=USO" in requested_urls[0]
        assert news_raw[0]["headline"] == "OPEC+ signals tighter output discipline"
        assert "OPEC+ signals tighter output discipline" in news_txt
        assert news_sentiment == "Plutus sentiment"
        assert news_llm_sentiment == "Plutus detail"
        assert snapshot == parsed_snapshot
        sentiment.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retries_alternate_finnhub_ticker_when_first_company_batch_is_empty(self, monkeypatch):
        monkeypatch.setattr(config_manager, "TARGET_SYMBOL", "OIL")
        monkeypatch.setattr(config_manager, "FINNHUB_KEY", "test-finnhub")
        monkeypatch.setattr(
            trading_engine,
            "get_oil_market_session_snapshot",
            lambda reference_time=None: {
                "selected_market": "WTI",
                "preferred_market": "WTI",
                "active_markets": ["WTI", "BRENT"],
            },
        )

        requested_urls = []

        class DummyResponse:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._payload

        def fake_get(url, timeout=10):
            requested_urls.append(url)
            if "symbol=USO" in url:
                return DummyResponse([])
            if "symbol=BNO" in url:
                return DummyResponse([{
                    "headline": "Brent supply disruption lifts crude complex",
                    "summary": "North Sea outage tightens prompt market.",
                    "datetime": 1776419200,
                }])
            raise AssertionError(f"Unexpected Finnhub URL: {url}")

        sentiment = AsyncMock(return_value=("Plutus sentiment", "Plutus detail"))
        parsed_snapshot = {"score": 2, "bias": "BULLISH"}
        monkeypatch.setattr(trading_engine.requests, "get", fake_get)
        monkeypatch.setattr(trading_engine, "analyze_news_sentiment_async", sentiment)
        monkeypatch.setattr(trading_engine, "parse_sentiment_score", MagicMock(return_value=parsed_snapshot))
        monkeypatch.setattr(trading_engine, "send_telegram_error", AsyncMock())

        news_txt, news_raw, news_sentiment, news_llm_sentiment, snapshot = await trading_engine._fetch_sentiment_market_data(MagicMock())

        assert len(requested_urls) == 2
        assert "symbol=USO" in requested_urls[0]
        assert "symbol=BNO" in requested_urls[1]
        assert news_raw[0]["headline"] == "Brent supply disruption lifts crude complex"
        assert "Brent supply disruption lifts crude complex" in news_txt
        assert news_sentiment == "Plutus sentiment"
        assert news_llm_sentiment == "Plutus detail"
        assert snapshot == parsed_snapshot
        sentiment.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_falls_back_to_rss_when_finnhub_is_unavailable(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config_manager, "FINNHUB_KEY", "test-finnhub")
        monkeypatch.setattr(config_manager, "BASE_DIR", str(tmp_path))

        rss_sources_path = tmp_path / "rsssource.txt"
        rss_sources_path.write_text(
            "https://feed-one.example/rss\nhttps://feed-two.example/rss\n",
            encoding="utf-8",
        )

        def build_rss_item(index, timestamp):
            return (
                "<item>"
                f"<title>RSS headline {index}</title>"
                f"<description><![CDATA[Summary {index}]]></description>"
                f"<pubDate>{timestamp}</pubDate>"
                "</item>"
            )

        feed_one_xml = (
            "<?xml version='1.0' encoding='UTF-8'?>"
            "<rss><channel>"
            + "".join(
                build_rss_item(index, f"Mon, {index:02d} Apr 2026 12:00:00 GMT")
                for index in range(1, 11)
            )
            + "</channel></rss>"
        )
        feed_two_xml = (
            "<?xml version='1.0' encoding='UTF-8'?>"
            "<rss><channel>"
            + "".join(
                build_rss_item(index, f"Tue, {index:02d} Apr 2026 18:30:00 GMT")
                for index in range(11, 21)
            )
            + "</channel></rss>"
        )

        requested_urls = []

        class DummyResponse:
            def __init__(self, text):
                self.content = text.encode("utf-8")

            def raise_for_status(self):
                return None

        def fake_get(url, timeout=10):
            requested_urls.append(url)
            if "finnhub.io" in url:
                raise RuntimeError("finnhub unreachable")
            if url == "https://feed-one.example/rss":
                return DummyResponse(feed_one_xml)
            if url == "https://feed-two.example/rss":
                return DummyResponse(feed_two_xml)
            raise AssertionError(f"Unexpected URL: {url}")

        sentiment = AsyncMock(return_value=("Plutus sentiment", "Plutus detail"))
        parsed_snapshot = {"score": 1, "bias": "BULLISH"}
        send_error = AsyncMock()
        monkeypatch.setattr(trading_engine.requests, "get", fake_get)
        monkeypatch.setattr(trading_engine, "analyze_news_sentiment_async", sentiment)
        monkeypatch.setattr(trading_engine, "parse_sentiment_score", MagicMock(return_value=parsed_snapshot))
        monkeypatch.setattr(trading_engine, "send_telegram_error", send_error)

        news_txt, news_raw, news_sentiment, news_llm_sentiment, snapshot = await trading_engine._fetch_sentiment_market_data(MagicMock())

        assert any("finnhub.io" in url for url in requested_urls)
        assert "https://feed-one.example/rss" in requested_urls
        assert "https://feed-two.example/rss" in requested_urls
        assert len(news_raw) == 15
        assert news_raw[0]["headline"] == "RSS headline 20"
        assert news_raw[-1]["headline"] == "RSS headline 6"
        assert news_raw[0]["summary"] == "Summary 20"
        assert "RSS headline 20" in news_txt
        assert news_sentiment == "Plutus sentiment"
        assert news_llm_sentiment == "Plutus detail"
        assert snapshot == parsed_snapshot
        send_error.assert_not_awaited()
        sentiment.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rss_selection_is_sticky_after_initial_failure(self, monkeypatch, tmp_path):
        """If the initial Finnhub attempt fails and RSS is used, subsequent
        cycles must continue using RSS (no later Finnhub attempts).
        """
        monkeypatch.setattr(config_manager, "FINNHUB_KEY", "test-finnhub")
        monkeypatch.setattr(config_manager, "BASE_DIR", str(tmp_path))

        rss_sources_path = tmp_path / "rsssource.txt"
        rss_sources_path.write_text(
            "https://feed-one.example/rss\nhttps://feed-two.example/rss\n",
            encoding="utf-8",
        )

        def build_rss_item(index, timestamp):
            return (
                "<item>"
                f"<title>RSS headline {index}</title>"
                f"<description><![CDATA[Summary {index}]]></description>"
                f"<pubDate>{timestamp}</pubDate>"
                "</item>"
            )

        feed_one_xml = (
            "<?xml version='1.0' encoding='UTF-8'?>"
            "<rss><channel>"
            + "".join(
                build_rss_item(index, f"Mon, {index:02d} Apr 2026 12:00:00 GMT")
                for index in range(1, 11)
            )
            + "</channel></rss>"
        )
        feed_two_xml = (
            "<?xml version='1.0' encoding='UTF-8'?>"
            "<rss><channel>"
            + "".join(
                build_rss_item(index, f"Tue, {index:02d} Apr 2026 18:30:00 GMT")
                for index in range(11, 21)
            )
            + "</channel></rss>"
        )

        requested_urls = []

        class DummyResponse:
            def __init__(self, text):
                self.content = text.encode("utf-8")

            def raise_for_status(self):
                return None

        def fake_get(url, timeout=10):
            requested_urls.append(url)
            if "finnhub.io" in url:
                raise RuntimeError("finnhub unreachable")
            if url == "https://feed-one.example/rss":
                return DummyResponse(feed_one_xml)
            if url == "https://feed-two.example/rss":
                return DummyResponse(feed_two_xml)
            raise AssertionError(f"Unexpected URL: {url}")

        sentiment = AsyncMock(return_value=("Plutus sentiment", "Plutus detail"))
        parsed_snapshot = {"score": 1, "bias": "BULLISH"}
        monkeypatch.setattr(trading_engine.requests, "get", fake_get)
        monkeypatch.setattr(trading_engine, "analyze_news_sentiment_async", sentiment)
        monkeypatch.setattr(trading_engine, "parse_sentiment_score", MagicMock(return_value=parsed_snapshot))
        monkeypatch.setattr(trading_engine, "send_telegram_error", AsyncMock())

        # First call: Finnhub is attempted and fails; RSS fallback used.
        news_txt1, news_raw1, news_sentiment1, news_llm_sentiment1, snapshot1 = await trading_engine._fetch_sentiment_market_data(MagicMock())

        assert any("finnhub.io" in url for url in requested_urls)
        assert "https://feed-one.example/rss" in requested_urls
        assert "https://feed-two.example/rss" in requested_urls
        assert len(news_raw1) == 15

        # Clear the recorded URLs and call again: because RSS was chosen on
        # the initial attempt, the runtime should now be sticky and no
        # Finnhub attempts should be made.
        requested_urls.clear()
        news_txt2, news_raw2, news_sentiment2, news_llm_sentiment2, snapshot2 = await trading_engine._fetch_sentiment_market_data(MagicMock())

        assert not any("finnhub.io" in url for url in requested_urls), "Finnhub attempted after sticky RSS selection"
        assert len(news_raw2) == 15
        sentiment.assert_awaited()

    def test_fetch_recent_rss_news_skips_bad_feeds_and_deduplicates(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config_manager, "BASE_DIR", str(tmp_path))

        rss_sources_path = tmp_path / "rsssource.txt"
        rss_sources_path.write_text(
            "https://good-feed.example/rss\nhttps://bad-feed.example/rss\nhttps://good-feed.example/rss\n",
            encoding="utf-8",
        )

        feed_xml = """<?xml version='1.0' encoding='UTF-8'?>
        <rss>
            <channel>
                <item>
                    <title>Repeated headline</title>
                    <description><![CDATA[<p>First summary</p>]]></description>
                    <pubDate>Mon, 20 Apr 2026 12:00:00 GMT</pubDate>
                </item>
                <item>
                    <title>Repeated headline</title>
                    <description><![CDATA[<p>Duplicate summary</p>]]></description>
                    <pubDate>Mon, 20 Apr 2026 12:00:00 GMT</pubDate>
                </item>
                <item>
                    <title>Second headline</title>
                    <description><![CDATA[<div>Second summary</div>]]></description>
                    <pubDate>Mon, 20 Apr 2026 13:00:00 GMT</pubDate>
                </item>
            </channel>
        </rss>
        """

        class DummyResponse:
            def __init__(self, text):
                self.content = text.encode("utf-8")

            def raise_for_status(self):
                return None

        def fake_get(url, timeout=10):
            if url == "https://good-feed.example/rss":
                return DummyResponse(feed_xml)
            if url == "https://bad-feed.example/rss":
                raise RuntimeError("feed unavailable")
            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(trading_engine.requests, "get", fake_get)

        news_items = trading_engine._fetch_recent_rss_news(limit=15)

        assert [item["headline"] for item in news_items] == ["Second headline", "Repeated headline"]
        assert news_items[1]["summary"] == "First summary"
        assert all(isinstance(item["datetime"], int) for item in news_items)


class TestRouteTradeDecision:
    @pytest.mark.asyncio
    async def test_volatile_regime_still_uses_llm_with_scalp_advisory(self, monkeypatch):
        quote_snapshot = {"bid_price": 69.98, "ask_price": 70.00, "spread": 0.02}
        scalp_payload = {
            "new_trade_decision": "BUY",
            "new_trade_sl": 69.60,
            "new_trade_tp": 70.60,
            "manage_open_positions": {},
            "reason": "SCALP BUY",
            "detailed_reasoning": "Scalp advisory.",
            "execution_mode": "SCALP_ADVISORY",
            "llm_bypassed": False,
            "scalp_quote_spread": 0.02,
            "scalp_spread_threshold": 0.05,
        }
        get_quote = AsyncMock(return_value=quote_snapshot)
        scalp_strategy = MagicMock(return_value=scalp_payload)
        captured_context = {}

        async def fake_get_ai(*args, **kwargs):
            captured_context['decision_context'] = args[-1]
            return {
                "new_trade_decision": "BUY",
                "manage_open_positions": {},
                "reason": "LLM confirmed scalp",
                "detailed_reasoning": "LLM confirmed scalp",
            }

        monkeypatch.setattr(trading_engine, "get_latest_quote_snapshot", get_quote)
        monkeypatch.setattr(trading_engine, "execute_scalp_strategy", scalp_strategy)
        monkeypatch.setattr(trading_engine, "get_ai_decision", fake_get_ai)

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

        assert result["reason"] == "LLM confirmed scalp"
        get_quote.assert_awaited_once_with(config_manager.TARGET_SYMBOL)
        scalp_strategy.assert_called_once()
        assert captured_context['decision_context']['scalp_advisory']['new_trade_decision'] == 'BUY'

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
        lot = mt5_trader.build_internal_lot(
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
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        position = MagicMock()
        position.symbol = "USO"
        position.qty = "2"
        position.avg_entry_price = "75.0"
        position.current_price = "78.0"
        position.unrealized_pl = "6.0"
        position.unrealized_plpc = "0.04"
        position_snapshot = mt5_trader.get_position_pnl_snapshot(position, 90.0)
        lot_a = mt5_trader.build_internal_lot("BUY", 1, 70.0, lot_id="lot_a", sl=69.0, tp=80.0)
        lot_b = mt5_trader.build_internal_lot("BUY", 1, 80.0, lot_id="lot_b", sl=78.0, tp=84.0)

        monkeypatch.setattr(
            mt5_trader,
            "refresh_broker_state",
            AsyncMock(return_value=(position, [lot_a, lot_b], [], position_snapshot)),
        )
        monkeypatch.setattr(
            mt5_trader,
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
    async def test_reports_pnl_sanity_alert_when_lot_sum_mismatches_broker(self, monkeypatch):
        account = MagicMock()
        account.equity = "10000.00"
        mock_client = MagicMock()
        mock_client.get_account.return_value = account
        monkeypatch.setattr(mt5_trader, "trading_client", mock_client)

        position = MagicMock()
        position.symbol = "USO"
        position.qty = "200"
        position.avg_entry_price = "75.0"
        position.current_price = "75.25"
        position.unrealized_pl = "40.0"
        position.unrealized_plpc = str(40.0 / (75.0 * 200.0))
        position_snapshot = mt5_trader.get_position_pnl_snapshot(position, 0.0)
        lot_a = mt5_trader.build_internal_lot("BUY", 100, 70.0, lot_id="lot_a", sl=69.0, tp=80.0)
        lot_b = mt5_trader.build_internal_lot("BUY", 100, 80.0, lot_id="lot_b", sl=78.0, tp=84.0)

        monkeypatch.setattr(
            mt5_trader,
            "refresh_broker_state",
            AsyncMock(return_value=(position, [lot_a, lot_b], [], position_snapshot)),
        )
        monkeypatch.setattr(
            mt5_trader,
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
        # PnL sanity check warnings were removed (tradebot-0046); broker P&L
        # is authoritative and local mismatches are no longer surfaced.
        assert "PnL sanity check FAILED" not in sent_text
        assert "lot sum $50.00 vs broker $40.00" not in sent_text
        assert "Using broker aggregate position P&amp;L as the total reference while the lot ledger is reconciled." not in sent_text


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
        snap = {
            "score": 2,
            "bias": "BULLISH",
            "provider": "PLUTUS",
            "provider_bias": "BULLISH",
            "provider_confidence": 80,
            "llm_bias": "BULLISH",
            "llm_confidence": 80,
        }
        result = decision_maker.compact_sentiment_summary("", "", sentiment_snapshot=snap)
        assert "BULLISH" in result
        assert "PLUTUS" in result
        assert "80%" in result

    def test_without_snapshot(self):
        result = decision_maker.compact_sentiment_summary(
            "Plutus Sentiment: Bias: Bullish | Confidence: 75% | Bullish: 75% | Bearish: 15% | Neutral: 10%",
            "Provider: PLUTUS\nOverall Sentiment: Bullish\nConfidence: 75",
        )
        assert "Bullish" in result
        assert "PLUTUS" in result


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
        assert "• Weighted confluence flipped bullish." in message

    def test_no_change_when_valid(self):
        text = '{\n"a": 1,\n"b": 2\n}'
        result = llm_prompter.insert_missing_commas(text)
        assert result == text

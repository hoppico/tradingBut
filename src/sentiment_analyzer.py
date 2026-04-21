"""
sentiment_analyzer — Plutus-powered oil-news sentiment and sentiment parsing.

Responsibilities
~~~~~~~~~~~~~~~~
- Warm the local Plutus sentiment model on startup when available.
- Score a list of oil-market headlines via ``0xroyce/plutus:latest``.
- Build a professional, batch-oriented prompt for short-horizon oil sentiment.
- Parse structured sentiment output plus raw-headline oil keywords into a
  sentiment snapshot dict (``parse_sentiment_score``).
- Detect crude-oil roll windows.

Dependencies: ``config_manager``, ``logger``, local ``ollama`` runtime.
"""

import os
import re
import json
import asyncio
from datetime import datetime

from src.config_manager import TARGET_SYMBOL
from src.logger import logger

try:
    import ollama
except ImportError:
    ollama = None


PLUTUS_SENTIMENT_MODEL = os.getenv("OLLAMA_SENTIMENT_MODEL", "0xroyce/plutus:latest")
SENTIMENT_HEADLINE_LIMIT = 15

SENTIMENT_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "market_bias": {"type": "string", "enum": ["BULLISH", "BEARISH", "NEUTRAL"]},
        "confidence_pct": {"type": "number"},
        "bullish_pct": {"type": "number"},
        "bearish_pct": {"type": "number"},
        "neutral_pct": {"type": "number"},
        "summary": {"type": "string"},
        "key_drivers": {"type": "array", "items": {"type": "string"}},
        "trading_impact": {"type": "string"},
        "risk_flags": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "market_bias",
        "confidence_pct",
        "bullish_pct",
        "bearish_pct",
        "neutral_pct",
        "summary",
        "key_drivers",
        "trading_impact",
        "risk_flags",
    ],
}


sentiment_model_ready = False
sentiment_model_init_attempted = False
sentiment_model_error = None


def _get_sentiment_keep_alive():
    """Return the configured Ollama keep-alive value for the sentiment model."""
    raw_value = os.getenv("OLLAMA_KEEP_ALIVE", "-1")
    try:
        numeric_value = float(raw_value)
        if numeric_value.is_integer():
            return int(numeric_value)
        return numeric_value
    except Exception:
        return raw_value


def _extract_ollama_response_text(response):
    """Extract text from common Ollama response objects."""
    if isinstance(response, dict):
        return str(response.get("message", {}).get("content", "")).strip()

    message = getattr(response, "message", None)
    if isinstance(message, dict):
        return str(message.get("content", "")).strip()
    if message is not None and hasattr(message, "content"):
        return str(message.content).strip()

    return str(response).strip()


def _normalize_percentage(value, fallback=0):
    """Clamp one numeric percentage into the inclusive ``0..100`` range."""
    try:
        numeric_value = float(value)
    except Exception:
        numeric_value = float(fallback)
    return max(0, min(int(round(numeric_value)), 100))


def _build_news_batch(headlines, news_items=None):
    """Return a normalized news batch for the sentiment prompt."""
    batch = []
    news_items = list(news_items or [])
    for index, headline in enumerate(list(headlines or [])[:SENTIMENT_HEADLINE_LIMIT]):
        item = news_items[index] if index < len(news_items) and isinstance(news_items[index], dict) else {}
        timestamp = ""
        raw_timestamp = item.get("datetime")
        if raw_timestamp:
            try:
                timestamp = datetime.fromtimestamp(raw_timestamp).strftime("%Y-%m-%d %H:%M")
            except Exception:
                timestamp = str(raw_timestamp)
        batch.append({
            "timestamp": timestamp,
            "headline": str(headline or "").strip(),
            "summary": str(item.get("summary", "") or "").strip(),
        })
    return [entry for entry in batch if entry["headline"]]


def _build_news_sentiment_prompt(headlines, news_items=None):
    """Return the structured Plutus prompt for one oil-news sentiment batch."""
    batch = _build_news_batch(headlines, news_items=news_items)
    batch_text = "\n\n".join(
        (
            f"Item {index}:\n"
            f"Timestamp: {entry['timestamp'] or 'UNKNOWN'}\n"
            f"Headline: {entry['headline']}\n"
            f"Summary: {entry['summary'] or 'N/A'}"
        )
        for index, entry in enumerate(batch, start=1)
    )
    return (
        f"You are a professional energy-market sentiment analyst focused on short-horizon crude-oil trading for {TARGET_SYMBOL}.\n"
        "Evaluate the following batch of oil-market news and estimate the directional bias for crude prices over the next several hours.\n"
        "Weight supply disruptions, OPEC/OPEC+ policy, inventory draws/builds, refinery outages, sanctions, geopolitical escalation, demand weakness, USD strength, and macro growth signals.\n"
        "Return strict JSON only.\n"
        "Requirements:\n"
        "- market_bias must be BULLISH, BEARISH, or NEUTRAL.\n"
        "- confidence_pct must be 0-100 and represent confidence in market_bias.\n"
        "- bullish_pct, bearish_pct, and neutral_pct must each be 0-100 and should sum to 100.\n"
        "- summary must be one professional sentence.\n"
        "- key_drivers must contain 1 to 5 short phrases.\n"
        "- trading_impact must explain the likely near-term impact on crude.\n"
        "- risk_flags must list any caveats, uncertainty, mixed signals, or awaiting-confirmation risks.\n\n"
        "NEWS BATCH:\n"
        f"{batch_text}"
    )


def _extract_json_response_payload(response_text):
    """Best-effort JSON extraction for the Plutus sentiment response."""
    response_text = str(response_text or "").strip()
    if not response_text:
        return {}

    try:
        return json.loads(response_text)
    except Exception:
        pass

    json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
    if not json_match:
        return {}

    try:
        return json.loads(json_match.group(0))
    except Exception:
        return {}


def _derive_default_probabilities(market_bias, confidence_pct):
    """Return fallback directional probabilities from bias + confidence."""
    remaining_pct = max(0, 100 - confidence_pct)
    if market_bias == "BULLISH":
        return confidence_pct, max(0, remaining_pct - 10), min(remaining_pct, 10)
    if market_bias == "BEARISH":
        return max(0, remaining_pct - 10), confidence_pct, min(remaining_pct, 10)
    neutral_pct = max(confidence_pct, 50)
    residual = max(0, 100 - neutral_pct)
    split_residual = residual // 2
    return split_residual, residual - split_residual, neutral_pct


def _normalize_probabilities(market_bias, confidence_pct, bullish_pct, bearish_pct, neutral_pct):
    """Return one normalized set of directional probabilities."""
    total_pct = bullish_pct + bearish_pct + neutral_pct
    if total_pct <= 0:
        return _derive_default_probabilities(market_bias, confidence_pct)
    if total_pct == 100:
        return bullish_pct, bearish_pct, neutral_pct

    scale = 100.0 / float(total_pct)
    bullish_pct = _normalize_percentage(bullish_pct * scale, bullish_pct)
    bearish_pct = _normalize_percentage(bearish_pct * scale, bearish_pct)
    neutral_pct = max(0, 100 - bullish_pct - bearish_pct)
    return bullish_pct, bearish_pct, neutral_pct


def _normalize_sentiment_payload(payload, raw_response=""):
    """Return a normalized Plutus sentiment payload."""
    payload = dict(payload or {})
    raw_bias = str(payload.get("market_bias", payload.get("bias", "NEUTRAL"))).upper()
    if "BULLISH" in raw_bias:
        market_bias = "BULLISH"
    elif "BEARISH" in raw_bias:
        market_bias = "BEARISH"
    else:
        market_bias = "NEUTRAL"

    confidence_pct = _normalize_percentage(
        payload.get("confidence_pct", payload.get("confidence", 0)),
        0,
    )
    bullish_pct = _normalize_percentage(payload.get("bullish_pct", 0), 0)
    bearish_pct = _normalize_percentage(payload.get("bearish_pct", 0), 0)
    neutral_pct = _normalize_percentage(payload.get("neutral_pct", 0), 0)
    bullish_pct, bearish_pct, neutral_pct = _normalize_probabilities(
        market_bias,
        confidence_pct,
        bullish_pct,
        bearish_pct,
        neutral_pct,
    )

    key_drivers = [
        str(item).strip()
        for item in (payload.get("key_drivers") or [])
        if str(item).strip()
    ][:5]
    risk_flags = [
        str(item).strip()
        for item in (payload.get("risk_flags") or [])
        if str(item).strip()
    ][:5]

    return {
        "provider": "PLUTUS",
        "market_bias": market_bias,
        "confidence_pct": confidence_pct,
        "bullish_pct": bullish_pct,
        "bearish_pct": bearish_pct,
        "neutral_pct": neutral_pct,
        "summary": str(payload.get("summary", "") or "").strip(),
        "key_drivers": key_drivers,
        "trading_impact": str(payload.get("trading_impact", "") or "").strip(),
        "risk_flags": risk_flags,
        "raw_response": str(raw_response or "").strip(),
    }


def _request_plutus_sentiment_payload(headlines, news_items=None):
    """Call the local Plutus model and return one normalized sentiment payload."""
    if ollama is None:
        raise RuntimeError("ollama package is not installed")

    prompt = _build_news_sentiment_prompt(headlines, news_items=news_items)
    response = ollama.chat(
        model=PLUTUS_SENTIMENT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=SENTIMENT_RESPONSE_SCHEMA,
        options={"temperature": 0.1},
        keep_alive=_get_sentiment_keep_alive(),
    )
    response_text = _extract_ollama_response_text(response)
    payload = _extract_json_response_payload(response_text)
    if not payload:
        raise RuntimeError("Plutus returned an empty or non-JSON sentiment payload")
    return _normalize_sentiment_payload(payload, raw_response=response_text)


def _format_plutus_sentiment_summary(payload):
    """Return a concise one-line sentiment summary for logs and prompts."""
    payload = _normalize_sentiment_payload(payload)
    return (
        f"Plutus Sentiment: Bias: {payload['market_bias'].title()} | "
        f"Confidence: {payload['confidence_pct']}% | "
        f"Bullish: {payload['bullish_pct']}% | "
        f"Bearish: {payload['bearish_pct']}% | "
        f"Neutral: {payload['neutral_pct']}%"
    )


def _format_plutus_sentiment_detail(payload):
    """Return the structured multi-line sentiment detail for prompt context."""
    payload = _normalize_sentiment_payload(payload)
    key_drivers = ", ".join(payload.get("key_drivers") or []) or "None"
    risk_flags = ", ".join(payload.get("risk_flags") or []) or "None"
    return (
        f"Provider: {payload['provider']}\n"
        f"Overall Sentiment: {payload['market_bias'].title()}\n"
        f"Confidence: {payload['confidence_pct']}\n"
        f"Bullish Probability: {payload['bullish_pct']}\n"
        f"Bearish Probability: {payload['bearish_pct']}\n"
        f"Neutral Probability: {payload['neutral_pct']}\n"
        f"Summary: {payload.get('summary') or 'N/A'}\n"
        f"Key Drivers: {key_drivers}\n"
        f"Trading Impact: {payload.get('trading_impact') or 'N/A'}\n"
        f"Risk Flags: {risk_flags}"
    )


def initialize_sentiment_model():
    """Warm the local Plutus sentiment model so later cycles respond faster."""
    global sentiment_model_ready, sentiment_model_init_attempted, sentiment_model_error

    if sentiment_model_ready:
        return True
    if sentiment_model_init_attempted and sentiment_model_error:
        return False

    sentiment_model_init_attempted = True

    if ollama is None:
        sentiment_model_error = "ollama package is not installed"
        logger.warning(f"Plutus sentiment model unavailable: {sentiment_model_error}")
        return False

    try:
        logger.info(f"Warming Plutus sentiment model: {PLUTUS_SENTIMENT_MODEL}")
        response = ollama.chat(
            model=PLUTUS_SENTIMENT_MODEL,
            messages=[{"role": "user", "content": "Reply with READY only."}],
            options={"temperature": 0},
            keep_alive=_get_sentiment_keep_alive(),
        )
        warmup_text = _extract_ollama_response_text(response)
        if not warmup_text:
            raise RuntimeError("empty warmup response")
        sentiment_model_ready = True
        sentiment_model_error = None
        return True
    except Exception as e:
        sentiment_model_error = str(e)
        logger.warning(f"Plutus sentiment model warmup failed: {e}")
        return False


def initialize_finbert():
    """Backward-compatible alias kept for older startup code paths."""
    return initialize_sentiment_model()


def get_sentiment_score(headlines, news_items=None):
    """Run the local Plutus sentiment model and return a concise summary."""
    if not headlines:
        return "Plutus Sentiment: No news to analyze."

    try:
        payload = _request_plutus_sentiment_payload(headlines, news_items=news_items)
        return _format_plutus_sentiment_summary(payload)
    except Exception as e:
        logger.error(f"Plutus sentiment inference failed: {e}")
        return f"Plutus Sentiment unavailable: {e}"


async def analyze_news_sentiment_async(headlines, news_items=None):
    """Compute oil-market sentiment with the local Plutus model.

    The helper returns two strings so the rest of the bot can keep using the
    existing sentiment plumbing: a concise summary and a structured detailed
    breakdown for prompt/logging context.
    """
    if not headlines:
        return (
            "Plutus Sentiment: No news to analyze.",
            "Plutus Detail: No news to analyze.",
        )

    try:
        payload = await asyncio.to_thread(
            _request_plutus_sentiment_payload,
            headlines,
            news_items,
        )
    except Exception as e:
        logger.error(f"Plutus sentiment task failed: {e}")
        return (
            f"Plutus Sentiment unavailable: {e}",
            f"Plutus Detail unavailable: {e}",
        )

    return _format_plutus_sentiment_summary(payload), _format_plutus_sentiment_detail(payload)


# ------------------------------------------------------------------ #
#  Oil roll-date window detection
# ------------------------------------------------------------------ #

def is_oil_roll_window(reference_time=None):
    """Return True when the current date falls in the oil roll window (days 5-12)."""
    reference_time = reference_time or datetime.now()
    return 5 <= reference_time.day <= 12


# ------------------------------------------------------------------ #
#  Combined sentiment-score parsing
# ------------------------------------------------------------------ #


def _extract_sentiment_bias(summary_text, detail_text):
    """Return the normalized provider bias from sentiment summary/detail text."""
    combined_text = "\n".join(str(part or "") for part in (summary_text, detail_text))
    bias_match = re.search(
        r"(?:Overall Sentiment|Bias):\s*([A-Za-z]+)",
        combined_text,
        re.IGNORECASE,
    )
    if not bias_match:
        return "NEUTRAL"

    raw_bias = bias_match.group(1).strip().upper()
    if "BULLISH" in raw_bias or raw_bias == "POSITIVE":
        return "BULLISH"
    if "BEARISH" in raw_bias or raw_bias == "NEGATIVE":
        return "BEARISH"
    return "NEUTRAL"


def _extract_sentiment_confidence(summary_text, detail_text):
    """Return the provider confidence percentage from sentiment text."""
    combined_text = "\n".join(str(part or "") for part in (summary_text, detail_text))
    confidence_match = re.search(r"Confidence:\s*([0-9]{1,3})", combined_text, re.IGNORECASE)
    if not confidence_match:
        return 0
    return _normalize_percentage(confidence_match.group(1), 0)


def _extract_named_probability(summary_text, detail_text, label):
    """Return one named directional probability from sentiment text."""
    pattern = rf"{label}(?:\s+Probability)?:\s*([0-9]{{1,3}})"
    combined_text = "\n".join(str(part or "") for part in (summary_text, detail_text))
    probability_match = re.search(pattern, combined_text, re.IGNORECASE)
    if not probability_match:
        return 0
    return _normalize_percentage(probability_match.group(1), 0)


def _extract_detail_field(detail_text, label):
    """Return one single-line field from the multi-line sentiment detail block."""
    detail_match = re.search(rf"{label}:\s*([^\n]+)", str(detail_text or ""), re.IGNORECASE)
    if not detail_match:
        return ""
    return detail_match.group(1).strip()

def parse_sentiment_score(news_sentiment, news_llm_sentiment, news_raw=None):
    """Merge Plutus sentiment output and raw-headline oil cues.

    The returned dict includes:
      score, bias, provider/provider_bias/provider_confidence,
      llm_bias/llm_confidence compatibility fields, macro_shock,
            roll_date_active, and oil-specific bias notes.

        Technical price context intentionally stays out of this parser. Once the
        trading loop has the latest VWAP relationship, the deterministic decision
        layer annotates this snapshot with ``technical_trend_conflict`` and the
        corresponding ``effective_*`` fields.
    """
    score = 0
    provider_bias = _extract_sentiment_bias(news_sentiment, news_llm_sentiment)
    provider_confidence = _extract_sentiment_confidence(news_sentiment, news_llm_sentiment)
    bullish_pct = _extract_named_probability(news_sentiment, news_llm_sentiment, "Bullish")
    bearish_pct = _extract_named_probability(news_sentiment, news_llm_sentiment, "Bearish")
    neutral_pct = _extract_named_probability(news_sentiment, news_llm_sentiment, "Neutral")
    bullish_pct, bearish_pct, neutral_pct = _normalize_probabilities(
        provider_bias,
        provider_confidence,
        bullish_pct,
        bearish_pct,
        neutral_pct,
    )
    macro_shock = False
    roll_date_active = is_oil_roll_window()
    oil_bias_notes = []
    sentiment_summary = _extract_detail_field(news_llm_sentiment, "Summary")
    trading_impact = _extract_detail_field(news_llm_sentiment, "Trading Impact")
    risk_flags_text = _extract_detail_field(news_llm_sentiment, "Risk Flags")
    risk_flags = [flag.strip() for flag in risk_flags_text.split(",") if flag.strip()][:5]
    key_drivers_text = _extract_detail_field(news_llm_sentiment, "Key Drivers")
    key_drivers = [driver.strip() for driver in key_drivers_text.split(",") if driver.strip()][:5]

    if provider_bias == "BULLISH":
        score += 1
    elif provider_bias == "BEARISH":
        score -= 1

    if provider_confidence >= 75 and provider_bias == "BULLISH":
        score += 1
    elif provider_confidence >= 75 and provider_bias == "BEARISH":
        score -= 1

    # --- Raw headline keyword scanning ---
    for item in news_raw or []:
        headline = str(item.get('headline', '')).lower()
        summary = str(item.get('summary', '')).lower()
        combined = f"{headline} {summary}"
        if not combined.strip():
            continue

        if re.search(r'inventory build|inventories build|stockpile build|opec\+ production increase|output increase|supply increase', combined):
            score -= 1
            oil_bias_notes.append("inventory-build-or-supply-increase")
        if re.search(r'inventory draw|inventories draw|stockpile draw|opec\+ cut|production cut|supply disruption|pipeline outage|sanction', combined):
            score += 1
            oil_bias_notes.append("inventory-draw-or-supply-disruption")
        if re.search(r'emergency opec|missile|strike|attack|unexpected inventory|surprise draw|surprise build|escalation', combined):
            macro_shock = True
        if re.search(r'roll date|contract roll|futures roll|contango', combined):
            roll_date_active = True

        barrels_match = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*(m|million)\s*(?:bbl|barrel)', combined)
        if barrels_match:
            try:
                if float(barrels_match.group(1)) > 2.0 and re.search(r'unexpected|surprise', combined):
                    macro_shock = True
            except Exception:
                pass

    score = max(min(score, 4), -4)
    bias = "BULLISH" if score > 0 else "BEARISH" if score < 0 else "NEUTRAL"
    return {
        "score": score,
        "bias": bias,
        "provider": "PLUTUS",
        "provider_bias": provider_bias,
        "provider_confidence": provider_confidence,
        "bullish_pct": bullish_pct,
        "bearish_pct": bearish_pct,
        "neutral_pct": neutral_pct,
        "summary": sentiment_summary,
        "key_drivers": key_drivers,
        "trading_impact": trading_impact,
        "risk_flags": risk_flags,
        "llm_bias": provider_bias,
        "llm_confidence": provider_confidence,
        "finbert_bias": provider_bias,
        "macro_shock": macro_shock,
        "roll_date_active": roll_date_active,
        "technical_trend_conflict": False,
        "technical_trend_conflict_side": None,
        "technical_trend_conflict_reason": "",
        "effective_score": score,
        "effective_bias": bias,
        "effective_provider_bias": provider_bias,
        "effective_provider_confidence": provider_confidence,
        "effective_llm_bias": provider_bias,
        "effective_llm_confidence": provider_confidence,
        "oil_bias_notes": oil_bias_notes[:5],
    }

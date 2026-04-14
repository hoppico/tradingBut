"""
sentiment_analyzer — FinBERT headline scoring and sentiment parsing.

Responsibilities
~~~~~~~~~~~~~~~~
- Initialise the FinBERT (ProsusAI/finbert) pipeline on first use.
- Score a list of headlines via FinBERT (``get_sentiment_score``).
- Parse FinBERT and raw-headline signals into a structured
    sentiment snapshot dict (``parse_sentiment_score``).
- Detect USO contract-roll windows.

Only FinBERT is used for news sentiment in this module; legacy LLM
providers (Gemma/local/Ollama) have been removed per tradebot-0026.

Dependencies: ``config_manager``, ``utilities``, ``logger``.
"""

import os
import re
import asyncio
from datetime import datetime, timedelta

from src.config_manager import TARGET_SYMBOL
from src.logger import logger

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import pipeline
    import torch
except ImportError:
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    pipeline = None
    torch = None

# ------------------------------------------------------------------ #
#  Model identifiers
# ------------------------------------------------------------------ #

FINBERT_MODEL_NAME = "ProsusAI/finbert"



def _build_news_sentiment_prompt(headlines):
    """Return the shared prompt used by all sentiment LLM providers."""
    return (
        f"You are analyzing {TARGET_SYMBOL} news headlines for short-term trading sentiment.\n"
        "Read all headlines and return a concise plain-text summary with exactly these 4 lines:\n"
        "Overall Sentiment: Bullish, Bearish, or Neutral\n"
        "Confidence: 0-100\n"
        "Key Drivers: short comma-separated list\n"
        "Trading Impact: one concise sentence focused on immediate relevance\n\n"
        "Headlines:\n"
        + "\n".join(f"- {headline}" for headline in headlines[:15])
    )


def _extract_sentiment_confidence(sentiment_text):
    """Return the integer confidence from a provider response, if present."""
    match = re.search(r'Confidence:\s*([0-9]{1,3})', str(sentiment_text or ''), re.IGNORECASE)
    if not match:
        return -1
    try:
        return int(match.group(1))
    except Exception:
        return -1


def _is_usable_llm_sentiment(sentiment_text):
    """Return True when the LLM produced a real sentiment payload."""
    normalized = str(sentiment_text or '').strip().lower()
    return bool(normalized) and 'unavailable' not in normalized and 'no news to analyze' not in normalized

# ------------------------------------------------------------------ #
#  Module-level FinBERT state
# ------------------------------------------------------------------ #

sentiment_pipe = None
finbert_init_attempted = False
finbert_error = None


# ------------------------------------------------------------------ #
#  FinBERT initialisation
# ------------------------------------------------------------------ #

def initialize_finbert():
    """Lazily load the FinBERT model from local cache (no download)."""
    global sentiment_pipe, finbert_init_attempted, finbert_error

    if sentiment_pipe is not None:
        return sentiment_pipe
    if finbert_init_attempted:
        return None

    finbert_init_attempted = True

    if not all([AutoTokenizer, AutoModelForSequenceClassification, pipeline, torch]):
        finbert_error = "transformers and torch are not installed"
        logger.warning(f"FinBERT unavailable: {finbert_error}")
        return None

    try:
        use_gpu = torch.cuda.is_available()
        logger.info(f"Initializing FinBERT on {'GPU' if use_gpu else 'CPU'}...")
        tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME, local_files_only=True)
        sentiment_pipe = pipeline(
            "sentiment-analysis",
            model=model,
            tokenizer=tokenizer,
            device=0 if use_gpu else -1,
        )
        finbert_error = None
        return sentiment_pipe
    except Exception as e:
        finbert_error = f"local cache unavailable or invalid: {e}"
        logger.warning(f"FinBERT unavailable without local cache: {e}")
        return None


# ------------------------------------------------------------------ #
#  FinBERT headline scoring
# ------------------------------------------------------------------ #

def get_sentiment_score(headlines):
    """Run FinBERT over *headlines* and return a human-readable summary."""
    if not headlines:
        return "Sentiment Analysis: No news to analyze."

    pipe = initialize_finbert()
    if pipe is None:
        return f"Sentiment Analysis unavailable: {finbert_error or 'unknown error'}"

    try:
        results = pipe(headlines[:15])
        pos = sum(1 for r in results if r['label'].lower() == 'positive')
        neg = sum(1 for r in results if r['label'].lower() == 'negative')
        neu = sum(1 for r in results if r['label'].lower() == 'neutral')

        if pos > neg:
            bias = "Positive"
        elif neg > pos:
            bias = "Negative"
        else:
            bias = "Neutral"

        return f"Sentiment Analysis: {pos} Positive, {neg} Negative, {neu} Neutral | Bias: {bias}"
    except Exception as e:
        logger.error(f"FinBERT inference failed: {e}")
        return f"Sentiment Analysis unavailable: {e}"


# ------------------------------------------------------------------ #
#  Ollama content extraction
# ------------------------------------------------------------------ #

async def analyze_news_sentiment_async(headlines):
    """Compute FinBERT news sentiment only.

    The bot no longer uses the Gemma/local LLM provider for news sentiment
    (see tradebot-0026). This helper runs FinBERT in a worker thread and
    returns a placeholder LLM string so callers that expect a two-tuple
    remain compatible.
    """
    if not headlines:
        return (
            "Sentiment Analysis: No news to analyze.",
            "Local News LLM Analysis: removed (FinBERT-only)",
        )

    try:
        finbert_result = await asyncio.to_thread(get_sentiment_score, headlines)
    except Exception as e:
        logger.error(f"FinBERT sentiment task failed: {e}")
        finbert_result = f"Sentiment Analysis unavailable: {e}"

    return finbert_result, "Local News LLM Analysis: removed (FinBERT-only)"


# ------------------------------------------------------------------ #
#  USO roll-date window detection
# ------------------------------------------------------------------ #

def is_uso_roll_window(reference_time=None):
    """Return True when the current date falls in the USO roll window (days 5-12)."""
    reference_time = reference_time or datetime.now()
    return 5 <= reference_time.day <= 12


# ------------------------------------------------------------------ #
#  Combined sentiment-score parsing
# ------------------------------------------------------------------ #

def parse_sentiment_score(news_sentiment, news_llm_sentiment, news_raw=None):
    """Merge FinBERT bias, LLM bias, and raw-headline keyword scanning
    into a single structured sentiment snapshot dict.

    The returned dict includes:
      score, bias, finbert_bias, llm_bias, llm_confidence,
      macro_shock, roll_date_active, oil_bias_notes.
    """
    score = 0
    finbert_bias = "NEUTRAL"
    llm_bias = "NEUTRAL"
    llm_confidence = 0
    macro_shock = False
    roll_date_active = is_uso_roll_window()
    oil_bias_notes = []

    # --- FinBERT bias ---
    finbert_match = re.search(r'Bias: ([A-Za-z]+)', str(news_sentiment or ''), re.IGNORECASE)
    if finbert_match:
        finbert_bias = finbert_match.group(1).upper()
        if finbert_bias == "POSITIVE":
            score += 1
        elif finbert_bias == "NEGATIVE":
            score -= 1

    # --- LLM bias ---
    llm_match = re.search(r'Overall Sentiment:\s*([^\n]+)', str(news_llm_sentiment or ''), re.IGNORECASE)
    if llm_match:
        llm_bias = llm_match.group(1).strip().upper()
        if "BULLISH" in llm_bias:
            score += 1
            llm_bias = "BULLISH"
        elif "BEARISH" in llm_bias:
            score -= 1
            llm_bias = "BEARISH"
        else:
            llm_bias = "NEUTRAL"

    conf_match = re.search(r'Confidence:\s*([0-9]{1,3})', str(news_llm_sentiment or ''), re.IGNORECASE)
    if conf_match:
        llm_confidence = int(conf_match.group(1))
        if llm_confidence >= 75 and llm_bias == "BULLISH":
            score += 1
        elif llm_confidence >= 75 and llm_bias == "BEARISH":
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
        "finbert_bias": finbert_bias,
        "llm_bias": llm_bias,
        "llm_confidence": llm_confidence,
        "macro_shock": macro_shock,
        "roll_date_active": roll_date_active,
        "oil_bias_notes": oil_bias_notes[:5],
    }

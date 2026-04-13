"""
sentiment_analyzer — FinBERT, local-news LLM, and sentiment-score parsing.

Responsibilities
~~~~~~~~~~~~~~~~
* Initialise the FinBERT (ProsusAI/finbert) pipeline on first use.
* Score a list of headlines via FinBERT (``get_sentiment_score``).
* Analyse headlines via a local Ollama LLM (``get_local_news_llm_sentiment``).
* Parse combined FinBERT + LLM + raw-headline signals into a structured
  sentiment snapshot dict (``parse_sentiment_score``).
* Detect USO contract-roll windows.

Dependencies: ``config_manager``, ``utilities``, ``logger``.
"""

import os
import re
import asyncio
from datetime import datetime, timedelta

import ollama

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
LOCAL_NEWS_LLM_MODEL = os.getenv('LOCAL_NEWS_LLM_MODEL', 'martain7r/finance-llama-8b:q4_k_m')
GEMINI_LOG_COOLDOWN_SECONDS = 300
# If the provider reports a non-positive retry delay (e.g. 0s), fall back
# to this default cooldown so logging and behaviour remain meaningful.
DEFAULT_GEMINI_RETRY_SECONDS = 10


def _format_retry_seconds(seconds):
    """Return a compact human-readable duration string."""
    seconds = max(int(round(float(seconds))), 0)
    minutes, remaining_seconds = divmod(seconds, 60)
    if minutes <= 0:
        return f"{remaining_seconds}s"
    return f"{minutes}m {remaining_seconds}s"


def _extract_gemini_retry_delay_seconds(error_text):
    """Extract a Gemini retry delay in seconds from a provider error string."""
    text = str(error_text or "")
    retry_info_match = re.search(r"retryDelay'?:\s*'?(\d+)s", text, re.IGNORECASE)
    if retry_info_match:
        return max(int(retry_info_match.group(1)), 0)

    retry_message_match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", text, re.IGNORECASE)
    if retry_message_match:
        return max(int(round(float(retry_message_match.group(1)))), 0)

    return 60


def _is_gemini_quota_error(error_text):
    """Return True when the Gemini error text represents quota exhaustion."""
    text = str(error_text or "").upper()
    return (
        "RESOURCE_EXHAUSTED" in text
        or "QUOTA EXCEEDED" in text
        or "429" in text and "GENERATE_CONTENT" in text
    )


def _summarize_exception_message(error):
    """Return a short single-line exception summary."""
    first_line = str(error or "").strip().splitlines()[0] if str(error or "").strip() else "unknown error"
    return first_line[:220]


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
gemini_quota_cooldown_until = None
gemini_quota_last_log_at = None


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

def extract_ollama_content(response):
    """Extract the text content from various Ollama response shapes."""
    if isinstance(response, dict):
        return str(response.get('message', {}).get('content', '')).strip()

    message = getattr(response, 'message', None)
    if isinstance(message, dict):
        return str(message.get('content', '')).strip()
    if message is not None and hasattr(message, 'content'):
        return str(message.content).strip()

    return str(response).strip()


# ------------------------------------------------------------------ #
#  Local-news LLM sentiment (Ollama)
# ------------------------------------------------------------------ #

def get_local_news_llm_sentiment(headlines):
    """Ask the local Ollama model for a sentiment summary of *headlines*."""
    if not headlines:
        return "Local News LLM Analysis: No news to analyze."

    prompt = _build_news_sentiment_prompt(headlines)

    try:
        response = ollama.chat(
            model=LOCAL_NEWS_LLM_MODEL,
            messages=[{'role': 'user', 'content': prompt}],
        )
        content = extract_ollama_content(response)
        if not content:
            return "Local News LLM Analysis unavailable: empty response from model."
        return content[:1500]
    except Exception as e:
        logger.error(f"Local news LLM analysis failed: {e}")
        return f"Local News LLM Analysis unavailable: {e}"


def get_gemini_news_llm_sentiment(headlines):
    """Ask Gemini for a sentiment summary of *headlines* when configured.

    This path is optional. The async orchestration layer fires it in parallel
    with the local Ollama model and then chooses the most useful result.
    """
    if not headlines:
        return "Gemini News LLM Analysis: No news to analyze."

    from src.llm_prompter import gemini_client

    global gemini_quota_cooldown_until, gemini_quota_last_log_at

    if gemini_client is None:
        return "Gemini News LLM Analysis unavailable: GEMINI_API_KEY is not configured."

    now = datetime.now()
    if gemini_quota_cooldown_until and now < gemini_quota_cooldown_until:
        return (
            "Gemini News LLM Analysis unavailable: quota cooldown active "
            f"for {_format_retry_seconds((gemini_quota_cooldown_until - now).total_seconds())}."
        )

    prompt = _build_news_sentiment_prompt(headlines)
    try:
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash-lite',
            contents=prompt,
        )
        content = str(getattr(response, 'text', '') or '').strip()
        gemini_quota_cooldown_until = None
        gemini_quota_last_log_at = None
        if not content:
            return "Gemini News LLM Analysis unavailable: empty response from model."
        return content[:1500]
    except Exception as e:
        error_text = str(e)
        if _is_gemini_quota_error(error_text):
            retry_seconds = _extract_gemini_retry_delay_seconds(error_text)
            # Normalize non-positive delays to a sensible default so logs
            # do not show confusing "0s" backoffs and the cooldown window
            # remains effective.
            if retry_seconds <= 0:
                retry_seconds = DEFAULT_GEMINI_RETRY_SECONDS

            gemini_quota_cooldown_until = now + timedelta(seconds=retry_seconds)
            should_log = (
                gemini_quota_last_log_at is None
                or (now - gemini_quota_last_log_at).total_seconds() >= GEMINI_LOG_COOLDOWN_SECONDS
            )
            if should_log:
                logger.warning(
                    "Gemini news LLM quota exhausted; backing off for %s. Provider: %s",
                    _format_retry_seconds(retry_seconds),
                    _summarize_exception_message(e),
                )
                gemini_quota_last_log_at = now
            return (
                "Gemini News LLM Analysis unavailable: quota cooldown active "
                f"for {_format_retry_seconds(retry_seconds)}."
            )

        logger.error(
            "Gemini news LLM analysis failed: %s",
            _summarize_exception_message(e),
        )
        return f"Gemini News LLM Analysis unavailable: {e}"


def combine_news_llm_sentiments(provider_outputs):
    """Select the strongest LLM sentiment result from concurrent providers.

    The chosen payload remains parseable by ``parse_sentiment_score`` because we
    keep the canonical 4-line sentiment format at the top of the returned text.
    Supplemental provider notes are appended below those lines.
    """
    usable_outputs = [
        (provider_name, output_text)
        for provider_name, output_text in (provider_outputs or {}).items()
        if not isinstance(output_text, Exception)
        if _is_usable_llm_sentiment(output_text)
    ]
    if not usable_outputs:
        return "Local News LLM Analysis unavailable: no sentiment LLM produced a usable result."

    usable_outputs.sort(
        key=lambda item: _extract_sentiment_confidence(item[1]),
        reverse=True,
    )
    primary_provider, primary_output = usable_outputs[0]
    if len(usable_outputs) == 1:
        return primary_output

    secondary_notes = [
        f"Secondary {provider_name}: {output_text.splitlines()[0][:160]}"
        for provider_name, output_text in usable_outputs[1:]
    ]
    return primary_output + "\n" + "\n".join(secondary_notes)


async def get_news_llm_sentiments_async(headlines):
    """Run all configured news-sentiment LLMs concurrently.

    Each provider call runs in a worker thread so the event loop can keep doing
    market-data work. ``asyncio.gather`` is coordinated via the helper in
    ``llm_prompter`` to keep the fan-out reusable for other LLM workloads.
    """
    if not headlines:
        return {
            'local': "Local News LLM Analysis: No news to analyze.",
            'gemini': "Gemini News LLM Analysis: No news to analyze.",
        }

    from src.llm_prompter import gather_llm_requests

    provider_tasks = {
        'local': asyncio.wait_for(
            asyncio.to_thread(get_local_news_llm_sentiment, headlines),
            timeout=90,
        ),
        'gemini': asyncio.wait_for(
            asyncio.to_thread(get_gemini_news_llm_sentiment, headlines),
            timeout=60,
        ),
    }
    return await gather_llm_requests(provider_tasks)


async def analyze_news_sentiment_async(headlines):
    """Compute FinBERT and multi-LLM news sentiment concurrently.

    FinBERT and the LLMs are independent consumers of the same headline list,
    so ``asyncio.gather`` lets them execute in parallel without shared-state
    races. Each heavy call is isolated in its own worker thread.
    """
    if not headlines:
        return (
            "Sentiment Analysis: No news to analyze.",
            "Local News LLM Analysis: No news to analyze.",
        )

    finbert_task = asyncio.create_task(asyncio.to_thread(get_sentiment_score, headlines))
    llm_task = asyncio.create_task(get_news_llm_sentiments_async(headlines))
    finbert_result, llm_results = await asyncio.gather(
        finbert_task,
        llm_task,
        return_exceptions=True,
    )

    if isinstance(finbert_result, Exception):
        logger.error(f"FinBERT sentiment task failed: {finbert_result}")
        news_sentiment = f"Sentiment Analysis unavailable: {finbert_result}"
    else:
        news_sentiment = finbert_result

    if isinstance(llm_results, Exception):
        logger.error(f"News sentiment LLM fan-out failed: {llm_results}")
        news_llm_sentiment = f"Local News LLM Analysis unavailable: {llm_results}"
    else:
        news_llm_sentiment = combine_news_llm_sentiments(llm_results)

    return news_sentiment, news_llm_sentiment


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

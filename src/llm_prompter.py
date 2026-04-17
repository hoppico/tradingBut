"""
llm_prompter — LLM prompt construction and AI-response parsing.

Responsibilities
~~~~~~~~~~~~~~~~
* Build the full decision prompt injected into the LLM.
* Call Ollama / Gemini and parse the JSON response.
* Robust JSON extraction: code-fence stripping, numeric-expression
  evaluation, missing-comma repair, fallback field-level extraction.
* Sanitise / validate the parsed payload against trading rules.

Dependencies: ``config_manager``, ``utilities``, ``decision_maker``, ``logger``.
"""

import os
import re
import ast
import json
import asyncio
import operator
from datetime import datetime

import ollama

from src import config_manager
from src.utilities import coerce_float, escape_telegram_html
from src.decision_maker import (
    get_position_side,
    _lot_held_seconds,
    get_adjusted_risk_buffers,
    format_lot_management_snapshots,
    compact_technical_summary,
    compact_sentiment_summary,
    enforce_ai_trade_decision,
    short_entries_enabled_by_config,
)
from src.logger import logger, schedule_super_verbose
# ------------------------------------------------------------------ #
#  LLM response JSON schema (passed to Ollama ``format=``)
# ------------------------------------------------------------------ #

DECISION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "new_trade_decision": {"type": "string", "enum": ["BUY", "HOLD", "SELL"]},
        "new_trade_sl": {"type": "number"},
        "new_trade_tp": {"type": "number"},
        "manage_open_positions": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["CLOSE", "HOLD", "UPDATE"]},
                    "sl": {"type": "number"},
                    "tp": {"type": "number"},
                    "expectation": {"type": "string"},
                },
                "required": ["action", "sl", "tp"],
            },
        },
        "reason": {"type": "string"},
        "detailed_reasoning": {"type": "string"},
    },
    "required": [
        "new_trade_decision",
        "new_trade_sl",
        "new_trade_tp",
        "manage_open_positions",
        "reason",
        "detailed_reasoning",
    ],
}

# ------------------------------------------------------------------ #
#  Gemini client (initialised at import time from env)
# ------------------------------------------------------------------ #

gemini_client = None
if os.getenv('GEMINI_API_KEY'):
    gemini_client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))


DEFAULT_OLLAMA_MODEL = 'gemma4:e4b'
DEFAULT_GEMINI_MODEL = 'gemini-2.5-flash-lite'
DEFAULT_OLLAMA_KEEP_ALIVE = -1
LOCAL_LLM_ALIASES = {'local', 'ollama'}


def _normalize_ollama_keep_alive(raw_keep_alive):
    """Coerce env-provided keep_alive values into Ollama-friendly types."""
    if raw_keep_alive is None:
        return DEFAULT_OLLAMA_KEEP_ALIVE

    if isinstance(raw_keep_alive, (int, float)):
        numeric_keep_alive = float(raw_keep_alive)
        if numeric_keep_alive.is_integer():
            return int(numeric_keep_alive)
        return numeric_keep_alive

    text = str(raw_keep_alive).strip()
    if not text:
        return DEFAULT_OLLAMA_KEEP_ALIVE

    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()

    try:
        numeric_keep_alive = float(text)
        if numeric_keep_alive.is_integer():
            return int(numeric_keep_alive)
        return numeric_keep_alive
    except ValueError:
        return text


def extract_ollama_response_text(response):
    """Extract text from common Ollama response shapes."""
    if isinstance(response, dict):
        return str(response.get('message', {}).get('content', '')).strip()

    message = getattr(response, 'message', None)
    if isinstance(message, dict):
        return str(message.get('content', '')).strip()
    if message is not None and hasattr(message, 'content'):
        return str(message.content).strip()

    return str(response).strip()


def resolve_llm_target(model_name: str | None = None):
    """Return the resolved model name and provider for one decision call.

    Local/ollama aliases resolve to ``OLLAMA_MODEL`` so deployments no longer
    need ``LLM_MODEL=local`` in the environment just to reach the configured
    Ollama model.
    """
    requested = str(
        model_name or os.getenv('LLM_MODEL') or os.getenv('LLM model') or ''
    ).strip()
    configured_engine = str(
        config_manager.bot_state.get('llm_engine', 'local')
    ).strip().lower()

    ollama_model = str(os.getenv('OLLAMA_MODEL', DEFAULT_OLLAMA_MODEL)).strip()
    if not ollama_model:
        ollama_model = DEFAULT_OLLAMA_MODEL

    gemini_model = str(os.getenv('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)).strip()
    if not gemini_model:
        gemini_model = DEFAULT_GEMINI_MODEL

    if requested:
        requested_lower = requested.lower()
        if requested_lower in LOCAL_LLM_ALIASES:
            return ollama_model, 'ollama'
        if requested_lower == 'gemini':
            return gemini_model, 'gemini'
        if (
            requested_lower.startswith('gemini-')
            or requested_lower.startswith('models/gemini')
        ):
            return requested, 'gemini'
        return requested, 'ollama'

    if configured_engine == 'gemini':
        return gemini_model, 'gemini'
    return ollama_model, 'ollama'


def get_ollama_keep_alive():
    """Return the configured Ollama keep-alive value for resident models."""
    raw_keep_alive = os.getenv('OLLAMA_KEEP_ALIVE', DEFAULT_OLLAMA_KEEP_ALIVE)
    return _normalize_ollama_keep_alive(raw_keep_alive)


def _extract_ollama_loaded_model_names(process_response):
    """Return normalized model names from the response of ``ollama.ps()``."""
    if process_response is None:
        return set()

    models = getattr(process_response, 'models', None)
    if models is None and isinstance(process_response, dict):
        models = (
            process_response.get('models')
            or process_response.get('processes')
            or process_response.get('items')
        )
    if models is None and isinstance(process_response, (list, tuple, set)):
        models = process_response

    loaded_names = set()
    for model in models or []:
        if isinstance(model, dict):
            name = model.get('model') or model.get('name')
        else:
            name = getattr(model, 'model', None) or getattr(model, 'name', None)
        if name:
            loaded_names.add(str(name).strip())
    return loaded_names


async def warmup_llm_model(model_name: str | None = None):
    """Warm the configured LLM so the runtime path is ready before the first cycle.

    For local Ollama deployments, this performs a tiny generation request and
    keeps the model resident according to ``OLLAMA_KEEP_ALIVE`` so the first
    trading cycle does not pay the cold-start cost.
    """
    model, provider = resolve_llm_target(model_name)

    if provider == 'gemini':
        if gemini_client is None:
            logger.warning(
                f"Gemini engine selected ({model}) but GEMINI_API_KEY is missing; no remote model warmup is possible."
            )
            return {
                'provider': provider,
                'model': model,
                'ready': False,
                'resident': False,
                'reason': 'gemini client unavailable',
            }

        logger.info(
            f"Gemini engine selected ({model}); provider is remote so there is no local GPU model to preload."
        )
        return {
            'provider': provider,
            'model': model,
            'ready': True,
            'resident': False,
            'reason': 'remote provider',
        }

    keep_alive = get_ollama_keep_alive()
    try:
        try:
            await asyncio.to_thread(
                ollama.generate,
                model=model,
                prompt='Warm up and reply with OK.',
                options={'temperature': 0, 'num_predict': 1},
                keep_alive=keep_alive,
            )
        except Exception as exc:
            retry_keep_alive = None
            if (
                isinstance(keep_alive, str)
                and 'missing unit in duration' in str(exc).lower()
            ):
                retry_keep_alive = _normalize_ollama_keep_alive(keep_alive)
            if retry_keep_alive is None or retry_keep_alive == keep_alive:
                raise
            keep_alive = retry_keep_alive
            await asyncio.to_thread(
                ollama.generate,
                model=model,
                prompt='Warm up and reply with OK.',
                options={'temperature': 0, 'num_predict': 1},
                keep_alive=keep_alive,
            )
        loaded_names = set()
        try:
            loaded_names = _extract_ollama_loaded_model_names(
                await asyncio.to_thread(ollama.ps)
            )
        except Exception as ps_error:
            logger.info(f"Ollama warmup completed for {model}, but ollama.ps() could not be inspected: {ps_error}")

        resident = model in loaded_names if loaded_names else True
        logger.info(
            f"Ollama warmup ready for {model} (keep_alive={keep_alive}, resident={resident})."
        )
        return {
            'provider': provider,
            'model': model,
            'ready': True,
            'resident': resident,
            'reason': '',
        }
    except Exception as exc:
        logger.warning(f"Ollama warmup failed for {model}: {exc}")
        return {
            'provider': provider,
            'model': model,
            'ready': False,
            'resident': False,
            'reason': str(exc),
        }


async def gather_llm_requests(request_map):
    """Run a dict of awaitable LLM requests concurrently and keep names intact."""
    request_names = list(request_map.keys())
    results = await asyncio.gather(
        *(request_map[name] for name in request_names),
        return_exceptions=True,
    )
    return {
        request_name: result
        for request_name, result in zip(request_names, results)
    }
def extract_json_object(raw_text):
    """Extract the first complete JSON object from *raw_text*.

    Handles code-fenced blocks (```json ... ```) as well as bare
    JSON embedded in surrounding prose.
    """
    if not raw_text:
        return None

    text = raw_text.strip()
    fence_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1)

    start = text.find('{')
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == '\\':
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return None


def safe_eval_numeric_expression(expr):
    """Safely evaluate a simple arithmetic expression string."""
    allowed_binary_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    allowed_unary_ops = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_binary_ops:
            return allowed_binary_ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_unary_ops:
            return allowed_unary_ops[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported numeric expression")

    parsed = ast.parse(expr, mode='eval')
    return _eval(parsed)


def normalize_numeric_fields(json_text):
    """Evaluate arithmetic expressions in SL/TP numeric fields."""
    pattern = re.compile(
        r'("(?:new_trade_sl|new_trade_tp|sl|tp)"\s*:\s*)([^,}\n]+(?:\s*[+\-*/]\s*[^,}\n]+)*)'
    )

    def repl(match):
        prefix = match.group(1)
        raw_value = match.group(2).strip()
        if raw_value.startswith('"') and raw_value.endswith('"'):
            raw_value = raw_value[1:-1].strip()
        try:
            value = safe_eval_numeric_expression(raw_value)
            return f"{prefix}{value:.4f}"
        except Exception:
            return match.group(0)

    return pattern.sub(repl, json_text)


def insert_missing_commas(json_text):
    """Best-effort repair of missing commas between JSON object members."""
    lines = json_text.splitlines()
    repaired = []
    for idx, line in enumerate(lines):
        stripped = line.rstrip()
        if idx < len(lines) - 1:
            next_line = lines[idx + 1].lstrip()
            if next_line.startswith('"') and stripped and not stripped.endswith((',', '{', '[')):
                if stripped.endswith(('}', ']', '"')) or re.search(r'-?\d(?:[\d.]*)(?:[eE][+\-]?\d+)?$', stripped):
                    stripped += ','
        repaired.append(stripped)
    return '\n'.join(repaired)


def extract_string_field(text, field_name):
    """Pull a quoted string value for *field_name* from raw JSON text."""
    pattern = re.compile(rf'"{field_name}"\s*:\s*"((?:\\.|[^"\\])*)"', re.DOTALL)
    match = pattern.search(text)
    if not match:
        return None
    return bytes(match.group(1), 'utf-8').decode('unicode_escape')


def extract_numeric_field(text, field_name):
    """Pull a numeric value (or expression) for *field_name* from raw JSON text."""
    pattern = re.compile(rf'"{field_name}"\s*:\s*([^,}}\n]+(?:\s*[+\-*/]\s*[^,}}\n]+)*)', re.DOTALL)
    match = pattern.search(text)
    if not match:
        return None
    raw_value = match.group(1).strip().strip('"')
    try:
        return safe_eval_numeric_expression(raw_value)
    except Exception:
        return None


def normalize_reasoning_text(text, fallback='No explanation provided by AI.'):
    """Normalize AI reasoning into stable single-paragraph text."""
    normalized = str(text or '').replace('\r', '\n').strip()
    if not normalized:
        return fallback
    normalized = re.sub(r'[ \t]+', ' ', normalized)
    normalized = re.sub(r'\n{2,}', '\n', normalized)
    normalized = re.sub(r'\s*\|\s*', ' | ', normalized)
    return normalized.strip() or fallback


def build_short_reason(summary_text, detailed_text):
    """Create a concise one-line reason from the provided reasoning fields."""
    summary = normalize_reasoning_text(summary_text, '') if summary_text else ''
    if summary and len(summary) <= 220:
        return summary

    detailed = normalize_reasoning_text(detailed_text)
    first_sentence = re.split(r'(?<=[.!?])\s+', detailed, maxsplit=1)[0].strip()
    if first_sentence:
        return first_sentence[:220]
    return detailed[:220] or 'No explanation provided by AI.'


# ------------------------------------------------------------------ #
#  Payload sanitisation
# ------------------------------------------------------------------ #

def sanitize_ai_payload(payload, ledger, at_or_over_capacity):
    """Validate and normalise the parsed AI response dict."""
    allowed_trade_actions = {"BUY", "HOLD", "SELL"}
    allowed_lot_actions = {"CLOSE", "SELL", "BUY", "HOLD", "UPDATE"}
    ledger_by_id = {lot['id']: lot for lot in ledger}
    ledger_side = get_position_side(ledger)

    new_trade_decision = str(payload.get('new_trade_decision', 'HOLD')).upper().strip()
    # SELL handling: allow SELL through the parser when configuration enables
    # shorting. Broker eligibility is enforced later by the authoritative
    # entry snapshot and deterministic enforcement layer.
    if new_trade_decision == 'SELL':
        if not short_entries_enabled_by_config():
            new_trade_decision = 'HOLD'
    if new_trade_decision not in allowed_trade_actions:
        new_trade_decision = 'HOLD'
    if at_or_over_capacity and new_trade_decision in {"BUY", "SELL"}:
        new_trade_decision = 'HOLD'

    sanitized_positions = {}
    raw_positions = payload.get('manage_open_positions', {})
    if isinstance(raw_positions, dict):
        for lot_id, action_data in raw_positions.items():
            if lot_id not in ledger_by_id or not isinstance(action_data, dict):
                continue

            action = str(action_data.get('action', 'HOLD')).upper().strip()
            if action not in allowed_lot_actions:
                action = 'HOLD'

            current_lot = ledger_by_id[lot_id]
            current_side = str(current_lot.get('side', 'BUY')).upper()
            if action == 'SELL' and current_side == 'BUY':
                action = 'CLOSE'
            elif action == 'BUY' and current_side == 'SELL':
                action = 'CLOSE'
            elif action in {'SELL', 'BUY'}:
                action = 'HOLD'

            target_sl = coerce_float(action_data.get('sl', current_lot.get('sl', 0.0)), current_lot.get('sl', 0.0))
            target_tp = coerce_float(action_data.get('tp', current_lot.get('tp', 0.0)), current_lot.get('tp', 0.0))
            current_sl = coerce_float(current_lot.get('sl', 0.0), 0.0)
            current_tp = coerce_float(current_lot.get('tp', 0.0), 0.0)
            if action == 'UPDATE' and round(target_sl, 4) == round(current_sl, 4) and round(target_tp, 4) == round(current_tp, 4):
                action = 'HOLD'

            # Expectation: an advisory one-line market-expectation string
            raw_expectation = action_data.get('expectation')
            if raw_expectation is None:
                expectation_str = ''
            else:
                expectation_str = str(raw_expectation).strip()
                if len(expectation_str) > 400:
                    expectation_str = expectation_str[:400]

            sanitized_positions[lot_id] = {
                'action': action,
                'sl': target_sl,
                'tp': target_tp,
                'expectation': expectation_str,
            }

    detailed_reasoning = normalize_reasoning_text(
        payload.get('detailed_reasoning') or payload.get('reason'),
    )
    reason = build_short_reason(payload.get('reason', ''), detailed_reasoning)
    return {
        'new_trade_decision': new_trade_decision,
        'new_trade_sl': coerce_float(payload.get('new_trade_sl', 0.0), 0.0),
        'new_trade_tp': coerce_float(payload.get('new_trade_tp', 0.0), 0.0),
        'manage_open_positions': sanitized_positions,
        'reason': reason,
        'detailed_reasoning': detailed_reasoning,
    }


def ensure_all_open_lots_are_evaluated(payload, ledger):
    """Backfill HOLD instructions when the model omits an open lot.

    The prompt explicitly asks the model to evaluate every lot each cycle, but
    this guard keeps the downstream execution path deterministic even when the
    model drops one of the lot ids from ``manage_open_positions``.
    """
    normalized_payload = dict(payload or {})
    managed_positions = dict(normalized_payload.get('manage_open_positions', {}))
    for lot in ledger or []:
        managed_positions.setdefault(lot['id'], {
            'action': 'HOLD',
            'sl': coerce_float(lot.get('sl', 0.0), 0.0),
            'tp': coerce_float(lot.get('tp', 0.0), 0.0),
            'expectation': '',
        })
    normalized_payload['manage_open_positions'] = managed_positions
    return normalized_payload


# ------------------------------------------------------------------ #
#  Fallback / primary payload parsing
# ------------------------------------------------------------------ #

def fallback_parse_ai_payload(raw_text, ledger, at_or_over_capacity):
    """Field-level regex extraction when ``json.loads`` fails."""
    text = extract_json_object(raw_text) or raw_text
    payload = {
        'new_trade_decision': extract_string_field(text, 'new_trade_decision') or 'HOLD',
        'new_trade_sl': extract_numeric_field(text, 'new_trade_sl') if extract_numeric_field(text, 'new_trade_sl') is not None else 0.0,
        'new_trade_tp': extract_numeric_field(text, 'new_trade_tp') if extract_numeric_field(text, 'new_trade_tp') is not None else 0.0,
        'manage_open_positions': {},
        'reason': extract_string_field(text, 'reason') or 'No explanation provided by AI.',
        'detailed_reasoning': extract_string_field(text, 'detailed_reasoning') or extract_string_field(text, 'reason') or 'No explanation provided by AI.',
    }

    manage_match = re.search(
        r'"manage_open_positions"\s*:\s*\{([\s\S]*?)\}\s*(?:,\s*"(?:reason|detailed_reasoning)"|$)',
        text,
    )
    if manage_match:
        manage_body = manage_match.group(1)
        entry_pattern = re.compile(r'"([^"]*)"\s*:\s*\{([\s\S]*?)\}(?:,|$)')
        for entry_match in entry_pattern.finditer(manage_body):
            lot_id = entry_match.group(1).strip()
            entry_body = entry_match.group(2)
            payload['manage_open_positions'][lot_id] = {
                'action': extract_string_field(entry_body, 'action') or 'HOLD',
                'sl': extract_numeric_field(entry_body, 'sl'),
                'tp': extract_numeric_field(entry_body, 'tp'),
                'expectation': extract_string_field(entry_body, 'expectation') or '',
            }

    return sanitize_ai_payload(payload, ledger, at_or_over_capacity)


def parse_ai_payload(raw_text, ledger, at_or_over_capacity):
    """Parse the LLM's raw text response into a clean payload dict."""
    json_text = extract_json_object(raw_text)
    if not json_text:
        return fallback_parse_ai_payload(raw_text, ledger, at_or_over_capacity)

    candidates = [json_text]
    normalized_text = normalize_numeric_fields(json_text)
    if normalized_text != json_text:
        candidates.append(normalized_text)
    comma_fixed_text = insert_missing_commas(normalized_text)
    if comma_fixed_text not in candidates:
        candidates.append(comma_fixed_text)

    last_error = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            return sanitize_ai_payload(parsed, ledger, at_or_over_capacity)
        except Exception as exc:
            last_error = exc

    try:
        return fallback_parse_ai_payload(json_text, ledger, at_or_over_capacity)
    except Exception:
        raise last_error or ValueError('JSON parse failure')


# ------------------------------------------------------------------ #
#  Full LLM decision call
# ------------------------------------------------------------------ #


async def call_llm(prompt: str, model_name: str | None = None) -> str:
    """Invoke the configured LLM and return the raw textual response.

    Selection logic:
    - `local` / `ollama` aliases resolve to the `OLLAMA_MODEL` env var.
    - Explicit Gemini engine/model names use GenAI when available.
    - All other named models are treated as Ollama model identifiers.

    The function preserves the original Ollama `messages`, `format` and
    `options` arguments so the structured JSON format request remains intact.
    """
    name, provider = resolve_llm_target(model_name)

    if provider == 'gemini' and gemini_client:
        try:
            response = await asyncio.to_thread(
                gemini_client.models.generate_content,
                model=name,
                contents=prompt,
            )
            return getattr(response, 'text', str(response)).strip()
        except Exception:
            # fall through to the Ollama path below
            pass
    elif provider == 'gemini' and gemini_client is None:
        logger.warning(
            f"Gemini provider selected for {name}, but GEMINI_API_KEY is unavailable; falling back to Ollama."
        )

    res = await asyncio.to_thread(
        ollama.chat,
        model=name,
        messages=[{'role': 'user', 'content': prompt}],
        format=DECISION_RESPONSE_SCHEMA,
        options={"temperature": 0.1},
        keep_alive=get_ollama_keep_alive(),
    )
    return extract_ollama_response_text(res)


async def get_ai_decision(app, price, tech, news_txt, news_raw,
                          news_sentiment, news_llm_sentiment,
                          is_open, ledger, decision_context):
    """Build the prompt, call the configured LLM, parse + enforce the result."""
    history = decision_context['history']
    history_stats = decision_context['history_stats']
    rule_inputs = decision_context['rule_inputs']
    sentiment_snapshot = decision_context['sentiment_snapshot']
    signal_scorecard = decision_context['signal_scorecard']
    entry_rule_snapshot = decision_context['entry_rule_snapshot']
    lot_management_snapshots = decision_context['lot_management_snapshots']
    scalp_advisory = decision_context.get('scalp_advisory') or {}
    status = "OPEN" if is_open else "CLOSED"
    t_now = datetime.now()
    prompt_price = coerce_float(price, coerce_float(rule_inputs.get('price', 0.0), 0.0))

    ledger_count = len(ledger)
    at_or_over_capacity = entry_rule_snapshot['at_or_over_capacity']
    market_direction = entry_rule_snapshot['market_direction']
    capacity_warning = (
        "AT/OVER CAPACITY. DO NOT INITIATE NEW POSITIONS."
        if at_or_over_capacity
        else f"Capacity available ({ledger_count}/{config_manager.bot_state['max_positions']})."
    )
    ledger_str = json.dumps(ledger, indent=2, default=str) if ledger else "[] (No open positions)"
    atr_value = coerce_float(rule_inputs.get('atr', 0.0), 0.0)
    atr_sl, atr_tp = get_adjusted_risk_buffers(
        prompt_price or 0.0, atr_value, sentiment_snapshot.get('roll_date_active', False),
    )
    prompt_rule_inputs = dict(rule_inputs or {})
    if prompt_price > 0:
        prompt_rule_inputs['price'] = prompt_price
    rule_inputs_json = json.dumps(prompt_rule_inputs, indent=2, default=str)
    sentiment_snapshot_json = json.dumps(sentiment_snapshot, indent=2, default=str)
    entry_rule_json = json.dumps(entry_rule_snapshot, indent=2, default=str)
    lot_snapshot_json = format_lot_management_snapshots(lot_management_snapshots)
    history_summary = json.dumps(history_stats, indent=2, default=str)
    short_entries_status_reason = entry_rule_snapshot.get(
        "short_entries_status_reason",
        "Short-entry status unavailable.",
    )
    short_entries_config_enabled = bool(
        entry_rule_snapshot.get(
            "short_entries_config_enabled",
            short_entries_enabled_by_config(),
        )
    )
    short_entries_available = bool(entry_rule_snapshot.get("short_entries_available", False))
    if short_entries_available:
        short_entry_mode = "ENABLED"
    elif short_entries_config_enabled:
        short_entry_mode = "CONFIGURED BUT BLOCKED"
    else:
        short_entry_mode = "DISABLED"
    deployment_mode = "BIDIRECTIONAL" if short_entries_config_enabled else "LONG-ONLY"
    deployment_guidance = (
        "This deployment is configured for bidirectional MT5 oil trading. You may recommend new BUY or SELL entries only when the authoritative entry filters below permit them."
        if short_entries_config_enabled
        else "This deployment currently disables fresh short SELL entries in configuration. Recommend new BUY or HOLD decisions only, and manage any existing SELL lots with CLOSE, HOLD, or UPDATE."
    )
    output_decision_guidance = (
        'new_trade_decision may be "BUY", "SELL", or "HOLD". Only output "SELL" when short_entries_available=true and sell_hard_blocked=false.'
        if short_entries_config_enabled
        else 'new_trade_decision may only be "BUY" or "HOLD" while short entries are disabled by configuration. Treat any blocked SELL setup as HOLD.'
    )

    # Format higher timeframe context
    htf_data = rule_inputs.get("htf") if rule_inputs else None
    if htf_data:
        htf_text = (
            f"RSI(14): {htf_data.get('rsi', 'N/A')} | EMA: {htf_data.get('ema_signal', 'N/A')} | "
            f"MACD: {htf_data.get('macd_signal', 'N/A')} | ADX: {htf_data.get('adx', 'N/A')} | "
            f"Trend: {htf_data.get('trend_regime', 'N/A')} | "
            f"+DI={htf_data.get('di_plus', 'N/A')} -DI={htf_data.get('di_minus', 'N/A')} | "
            f"Price vs SMA50(15m): {htf_data.get('price_vs_sma50', 'N/A')}"
        )
    else:
        htf_text = "Higher timeframe data unavailable."

    if scalp_advisory:
        scalp_advisory_text = (
            f"Suggested decision: {scalp_advisory.get('new_trade_decision', 'HOLD')}\n"
            f"Suggested SL: {coerce_float(scalp_advisory.get('new_trade_sl', 0.0), 0.0):.4f}\n"
            f"Suggested TP: {coerce_float(scalp_advisory.get('new_trade_tp', 0.0), 0.0):.4f}\n"
            f"Spread: ${coerce_float(scalp_advisory.get('scalp_quote_spread', 0.0), 0.0):.4f}"
            f" / Threshold: ${coerce_float(scalp_advisory.get('scalp_spread_threshold', 0.0), 0.0):.4f}\n"
            f"Reason: {scalp_advisory.get('reason', 'No scalp advisory reason provided.')}\n"
            f"Detail: {scalp_advisory.get('detailed_reasoning', scalp_advisory.get('reason', ''))}"
        )
    else:
        scalp_advisory_text = "No volatile scalp advisory for this cycle."

    lot_profit_lines = ""
    if ledger and prompt_price:
        lot_lines = []
        for lot in ledger:
            snapshot = lot_management_snapshots.get(lot['id'], {})
            lot_pnl = snapshot.get('pnl', 0.0)
            lot_pnl_pct = snapshot.get('pnl_pct', 0.0)
            zone = "PROFIT ZONE" if lot_pnl > 0 else ("LOSS ZONE" if lot_pnl < 0 else "BREAKEVEN")
            held_sec = _lot_held_seconds(lot)
            lot_lines.append(
                f"  Lot {lot['id']}: {lot.get('side','BUY')} entry=${coerce_float(lot.get('entry',0),0):.2f} | "
                f"*** {zone} *** Mark=${coerce_float(snapshot.get('market_price', prompt_price), prompt_price):.2f} | "
                f"PnL=${lot_pnl:.2f} ({lot_pnl_pct:+.2f}%) | "
                f"Held={held_sec}s | "
                f"Peak=${snapshot.get('peak_profit', 0.0):.2f} | Pullback=${snapshot.get('profit_pullback', 0.0):.2f} | "
                f"Rec={snapshot.get('recommended_action', 'HOLD')} | "
                f"ProfitLockSL=${coerce_float(snapshot.get('profit_lock_sl', 0.0), 0.0):.2f} | "
                f"CatLossClose={snapshot.get('catastrophic_loss_close_allowed', False)} | "
                f"SL=${coerce_float(lot.get('sl',0),0):.2f} TP=${coerce_float(lot.get('tp',0),0):.2f}"
            )
        lot_profit_lines = "\n".join(lot_lines)

    TARGET_SYMBOL = config_manager.TARGET_SYMBOL
    # Base LLM prompt is side-aware for MT5 oil trading: BUY and SELL entries
    # are both allowed when the authoritative cycle gate permits them.
    base_prompt = f"""You are a disciplined crude-oil trader focused on the continuous oil market ({TARGET_SYMBOL}). {deployment_guidance}

OUTPUT FORMAT (MANDATORY): Return STRICTLY one JSON object only — no markdown, no code fences, no additional commentary. All numeric fields must be fully evaluated decimals (no formulas or expressions). When there are open positions, the `manage_open_positions` object MUST include every open lot id exactly once. If there are no open positions, `manage_open_positions` MUST be exactly {{}}.

SENTIMENT & NEWS USAGE (MANDATORY): You MUST use the provided sentiment analysis together with the accompanying news batch when deciding both current open-position actions (`manage_open_positions`) and any new entry decision (`new_trade_decision`). Treat `news_sentiment` / `news_llm_sentiment` as the structured Plutus signal and the raw `news_txt` / `news_raw` headlines as supporting evidence; if they conflict, briefly explain the reconciliation in `detailed_reasoning` and surface any headline-driven risk flags in `reason`.

CRITICAL RULE HIERARCHY:
1. Hard blocks are absolute: if buy_hard_blocked=true then BUY is forbidden; if sell_hard_blocked=true then SELL is forbidden.
2. Use ENTRY FILTER STATUS and SIGNAL SCORECARD together. The deterministic engine has already reconciled contradictions into weighted confluence, reversal flags, and lot snapshots.
3. If reversal_buy_setup=true or weighted_buy_ready=true and buy_hard_blocked=false, prefer not to add a new BUY when there are open LOSS ZONE lots. HOWEVER, you MAY recommend a fresh BUY when capacity remains available (i.e. `at_or_over_capacity` is False). STRONG BUY or the volatile scalp advisory still permit entries as exceptions.
4. If reversal_sell_setup=true or weighted_sell_ready=true, prefer not to output SELL when there are open LOSS ZONE lots. HOWEVER, you MAY recommend a fresh SELL when capacity remains available (i.e. `at_or_over_capacity` is False), provided `short_entries_available` is true and `sell_hard_blocked` is false. STRONG SELL or the volatile scalp advisory still permit entries as exceptions.

If the volatile scalp advisory is explicitly signalling BUY then that advisory may be treated as an exception to the loss-zone layering restriction for BUY entries.
If the volatile scalp advisory is explicitly signalling SELL then that advisory may be treated as an exception to the loss-zone layering restriction for SELL entries.
5. If short_entries_available=false, treat bearish signals as risk-management context for existing lots and directional caution for fresh entries; do not invent a new SELL.
6. Do not invent a direction that conflicts with the authoritative pre-computed fields below.
7. If a volatile scalp advisory is provided below, you MUST still use the LLM. Treat that scalp advisory as a deterministic side-aware setup summary, not as a bypass of the model.

=== MARKET CONTEXT ===
TIME: {t_now.strftime('%Y-%m-%d %H:%M:%S')} | MARKET: {status} | SYMBOL: {TARGET_SYMBOL}
PRICE: ${prompt_price if prompt_price else 'N/A'}
DEPLOYMENT MODE: {deployment_mode}
CAPACITY: {capacity_warning}
BOOK DIRECTION: {market_direction}
SHORT ENTRY STATUS: {short_entry_mode} | {short_entries_status_reason}

=== OPEN POSITIONS ===
{ledger_str}
{lot_profit_lines if lot_profit_lines else '(No open positions)'}

=== TECHNICAL INDICATORS (1-Minute Bars) ===
{tech}

=== HIGHER TIMEFRAME CONTEXT (15-Minute Bars) ===
{htf_text}

=== VOLATILE REGIME / SCALP ADVISORY (AUTHORITATIVE CONTEXT, NOT A BYPASS) ===
{scalp_advisory_text}

=== PRE-CALCULATED RULE INPUTS (AUTHORITATIVE) ===
{rule_inputs_json}

=== PRE-COMPUTED SIGNAL SCORECARD ===
{signal_scorecard}

=== ENTRY FILTER STATUS ===
{entry_rule_json}
    NOTE: buy_hard_blocked / sell_hard_blocked are absolute new-entry vetoes unless the bot configuration explicitly enables a documented override.
weighted_buy_ready / weighted_sell_ready = deterministic weighted majority result.
reversal_buy_setup / reversal_sell_setup = strong sentiment + 3-of-3 major reversal confirmations.
buy_warnings / sell_warnings = advisory context, not automatic vetoes, unless they restate a hard block.
short_entries_available = runtime short toggle plus MT5 account/symbol permission for fresh SELL entries on this cycle.
short_entries_status_reason = authoritative explanation of whether a new SELL is currently allowed.
If buy_ready is true, the deterministic engine already approves a BUY. If sell_ready is true, the deterministic engine already approves a SELL only when short_entries_available is true and sell_hard_blocked is false.

=== PRE-CALCULATED LOT MANAGEMENT SNAPSHOTS (AUTHORITATIVE) ===
{lot_snapshot_json}

=== SENTIMENT DATA ===
Plutus Summary: {news_sentiment}
Plutus Detail: {news_llm_sentiment}

=== PRE-CALCULATED SENTIMENT SNAPSHOT (AUTHORITATIVE) ===
{sentiment_snapshot_json}

=== NEWS HEADLINES ===
{news_txt if news_txt else 'No news available.'}

=== TODAY'S EXECUTED TRADE EVENTS (FACTUAL ONLY) ===
{history}
Past executions are informational only. Do NOT reuse their old rationale or direction bias. The current scorecard overrides every prior cycle.

=== HISTORY STATS ===
{history_summary}

=== RISK PARAMETERS ===
ATR-based Stop Loss buffer: ${atr_sl:.4f} (2x ATR from entry)
ATR-based Take Profit buffer: ${atr_tp:.4f} (3x ATR from entry, 1.5:1 reward-to-risk)

========================================
DECISION RULES
========================================

--- RULE 0: PROFIT-PRIORITY CLOSE ---
When a lot is in the PROFIT ZONE, prioritize using the 'UPDATE' action to trail the Stop Loss (SL) up to lock in gains, rather than closing prematurely. Only output 'CLOSE' for a profitable lot if the technical momentum is actively breaking down or the scorecard flips against that lot's side.

If any lot in LOT MANAGEMENT SNAPSHOTS has recommended_action = CLOSE, set that lot to CLOSE in manage_open_positions immediately.

If a BUY lot is in the LOSS ZONE, do not blindly hold if the thesis is invalidated. If the Scorecard shifts to STRONG SELL or the Higher Timeframe (HTF) trend breaks bearish, CLOSE the losing BUY lot to preserve capital. Otherwise, HOLD and let the ATR-based Stop Loss protect you.
If a SELL lot is in the LOSS ZONE, do not blindly hold if the thesis is invalidated. If the Scorecard shifts to STRONG BUY or the Higher Timeframe (HTF) trend turns bullish, CLOSE the losing SELL lot to preserve capital. Otherwise, HOLD and let the ATR-based Stop Loss protect you.

--- RULE 1: FOLLOW THE SCORECARD (MANDATORY) ---
The SIGNAL SCORECARD and ENTRY FILTER STATUS together are authoritative.

        If buy_hard_blocked is true AND sell_hard_blocked is true:
                → new_trade_decision = "HOLD".

        If reversal_buy_setup is true OR weighted_buy_ready is true:
                → new_trade_decision = "BUY" only when buy_hard_blocked is false and there are NO open LOSS ZONE lots.

        Else if reversal_sell_setup is true OR weighted_sell_ready is true:
            → new_trade_decision = "SELL" only when sell_hard_blocked is false, short_entries_available is true, and there are NO open LOSS ZONE lots.
            → Otherwise new_trade_decision = "HOLD" and manage existing lots per the authoritative snapshots.

        Else if SCORECARD says STRONG BUY or BUY:
                → new_trade_decision = "BUY" when buy_hard_blocked is false, otherwise "HOLD".

        Else if SCORECARD says SELL or STRONG SELL:
            → new_trade_decision = "SELL" when sell_hard_blocked is false and short_entries_available is true, otherwise "HOLD".

        Else:
                → new_trade_decision = "HOLD".
                → Keep existing lots open unless their individual snapshot says CLOSE.

If ANY open lot is in the LOSS ZONE, default new_trade_decision to "HOLD" for additional entries unless ONE OF the following applies:
    - the cycle snapshot indicates capacity is available (`at_or_over_capacity` is False),
    - the SIGNAL SCORECARD is STRONG BUY or STRONG SELL, or
    - the volatile scalp advisory above is actively signalling an immediate BUY or SELL, or
    - a documented hard block override (configured in repository settings) applies.

    When flat and there are no LOSS ZONE lots, you should not output "HOLD" if a weighted/reversal entry is already approved and the corresponding hard block is false.
YOU MUST FULLY EXIT any lot whose authoritative snapshot says CLOSE, especially BUY lots during STRONG SELL and SELL lots during STRONG BUY.

--- RULE 2: RESOLVING TECHNICALS vs NEWS ---
    - Technicals (EMA, MACD, ADX, VWAP, OBV) = what price is DOING right now.
    - News/sentiment = may lag, may be priced in.
        - The deterministic fields have already weighed sentiment. Trust weighted_bias, reversal_buy_setup, reversal_sell_setup, and the lot snapshots.
        - macro_shock=true can matter a lot when it aligns with price acceptance and momentum improvement.
    - Use Higher Timeframe (15m) context to filter out 1-minute noise. Do not close a winning trade based on a 1-minute dip if the 15-minute trend remains strongly aligned with that lot's side.

--- RULE 3: MANAGING OPEN LOTS (PROFIT-PRIORITY) ---
Every open lot MUST be re-evaluated on every cycle. ``manage_open_positions`` MUST contain every open lot id exactly once.
Use action="CLOSE" to exit, action="HOLD" to keep the lot unchanged, and action="UPDATE" to keep the lot open while changing SL and/or TP.
Follow LOT MANAGEMENT SNAPSHOTS. If recommended_action = CLOSE → close it. If HOLD → hold it or update risk.
Do not close lots that remain aligned with the scorecard unless that lot snapshot explicitly says CLOSE.

PROFIT ZONE lots (PnL > 0):
    - PRIORITIZE using 'UPDATE' to trail SL and secure gains while allowing the trade to reach its TP when momentum persists.
    - HOLD only if: the scorecard remains in favor of that lot's side AND trend is strongly in favor AND momentum is not weakening.
    - If momentum is weakening or the scorecard turns against that lot's side → CLOSE to secure profit.

LOSS ZONE lots (PnL < 0):
    - BUY lot: if the Scorecard shifts to STRONG SELL or the Higher Timeframe (HTF) trend breaks bearish, CLOSE the losing long to preserve capital. Otherwise, HOLD and let the ATR-based Stop Loss protect you.
    - SELL lot: if the Scorecard shifts to STRONG BUY or the Higher Timeframe (HTF) trend turns bullish, CLOSE the losing short to preserve capital. Otherwise, HOLD and let the ATR-based Stop Loss protect you.

BREAKEVEN lots:
    - Treat like HOLD unless the scorecard is clearly against that lot's side.

--- RULE 4: SL / TP (SIDE-AWARE) ---
For new BUY: sl = price - ${atr_sl:.4f}, tp = price + ${atr_tp:.4f}
For new SELL: sl = price + ${atr_sl:.4f}, tp = price - ${atr_tp:.4f}
NEVER set sl or tp to 0.0. Always provide ATR-based levels in the correct direction for the chosen side.
Strictly respect the calculated ATR-based TP for new entries. For held profitable lots, update the SL to trail behind the current price to secure guaranteed profit while allowing the trade to reach the TP.

--- RULE 5: OIL FACTORS ---
Crude oil is driven by EIA/API inventory data, OPEC+, geopolitical supply risk, refinery outages, and USD/DXY moves.
Above VWAP = bullish bias. Below = bearish. OBV confirms volume conviction.

--- RULE 6: OUTPUT FORMAT ---
Return STRICTLY one JSON object. No markdown, no code fences, no commentary.
All numeric fields must be decimal numbers. NO formulas.
If NO open positions, "manage_open_positions" MUST be exactly {{}}.
{output_decision_guidance}
If there ARE open positions, ``manage_open_positions`` MUST include every open lot id.
Set "reason" to one concise sentence.
Set "detailed_reasoning" to 3-4 specific sentences that cite the decisive scorecard / weighted confluence / reversal flags, the most important confirming or conflicting indicators, and why each lot is being held, updated, or closed.

{{
    "new_trade_decision": "BUY" or "SELL" or "HOLD",
    "new_trade_sl": <float>,
    "new_trade_tp": <float>,
    # For any open lot that you choose to HOLD, include an optional one-line
    # advisory phrase in the field "expectation" describing the short-term
    # market expectation (e.g. "Expectation: likely retest VWAP; watching for momentum").
    "manage_open_positions": {{
                "<lot_id>": {{"action": "CLOSE" or "HOLD" or "UPDATE", "sl": <float>, "tp": <float>, "expectation": "<one-line expectation>"}}
    }},
        "reason": "<One-sentence summary>",
        "detailed_reasoning": "<One sentence including the actual trade logic and lot-management explanation>"
}}"""

    model_env, _ = resolve_llm_target()
    prompt = base_prompt
    max_retries = 2

    for attempt in range(max_retries + 1):
        raw_res = "No response"
        try:
            # Centralised model invocation using the resolved provider/model.
            raw_res = await call_llm(prompt, model_env)

            parsed = parse_ai_payload(raw_res, ledger, at_or_over_capacity)
            parsed = ensure_all_open_lots_are_evaluated(parsed, ledger)
            parsed = enforce_ai_trade_decision(
                parsed, entry_rule_snapshot, ledger,
                signal_score_state=decision_context['signal_score_state'],
                lot_management_snapshots=decision_context['lot_management_snapshots'],
            )
            scalp_advisory_decision = str(
                scalp_advisory.get('new_trade_decision', 'HOLD')
            ).upper()
            if scalp_advisory_decision in {'BUY', 'SELL'}:
                parsed['scalp_quote_spread'] = coerce_float(
                    scalp_advisory.get('scalp_quote_spread', 0.0),
                    0.0,
                )
                parsed['scalp_spread_threshold'] = coerce_float(
                    scalp_advisory.get('scalp_spread_threshold', 0.0),
                    0.0,
                )
                if parsed.get('new_trade_decision') == scalp_advisory_decision:
                    parsed['execution_mode'] = 'SCALP_LLM_ASSISTED'
                    parsed['llm_bypassed'] = False
            schedule_super_verbose(
                t_now, model_env, news_raw, news_sentiment, news_llm_sentiment,
                tech, prompt, raw_res, parsed,
            )
            return parsed
        except Exception as e:
            if attempt < max_retries:
                logger.warning(f"JSON Output Error on attempt {attempt+1}: {str(e)}. Retrying...")
                prompt = base_prompt + (
                    f"\n\n[SYSTEM WARNING]: Your last response failed to parse as valid JSON. "
                    f"Error: {str(e)}.\nVERY IMPORTANT: Please correct this and return ONLY valid "
                    f"JSON where numbers are completely evaluated decimals, not mathematical "
                    f"formulas (e.g. 115.08 + 0.1830 is INVALID)."
                )
                await asyncio.sleep(2)
            else:
                schedule_super_verbose(
                    t_now, model_env, news_raw, news_sentiment, news_llm_sentiment,
                    tech, prompt, raw_res, {"error": str(e)},
                )
                return {
                    "new_trade_decision": "HOLD",
                    "new_trade_sl": 0.0,
                    "new_trade_tp": 0.0,
                    "manage_open_positions": {},
                    "reason": f"AI error on {model_env}; holding.",
                    "detailed_reasoning": f"AI Error ({model_env} after {max_retries} retries): {e}",
                }

"""
technical_analysis — Indicator calculations via pandas_ta.

Responsibilities
~~~~~~~~~~~~~~~~
* Compute VWAP from OHLCV DataFrames.
* Build a full human-readable technical-signals summary string.
* Build a structured ``rule_inputs`` dict consumed by decision_maker.
* Compute higher-timeframe (15-min) trend context.
* Format a compact rule-snapshot string for logging.

Dependencies: ``config_manager``, ``utilities``.  No other ``src`` modules.
"""

import re

import pandas as pd
import pandas_ta_classic as ta

from src.config_manager import (
    MIN_TA_BARS,
    ADX_MICRO_TREND_THRESHOLD,
    ADX_CONFIRMED_TREND_THRESHOLD,
    VWAP_SESSION_TIMEZONE,
)
from src.utilities import coerce_float
from src.logger import logger


RSI_OVERSOLD_THRESHOLD = 30.0
RSI_OVERBOUGHT_THRESHOLD = 70.0
RSI_BULLISH_THRESHOLD = 55.0
RSI_BEARISH_THRESHOLD = 45.0
STOCH_OVERSOLD_THRESHOLD = 25.0
STOCH_OVERBOUGHT_THRESHOLD = 75.0
MARKET_REGIME_NORMAL = "NORMAL"
MARKET_REGIME_RANGING = "RANGING"
MARKET_REGIME_VOLATILE = "VOLATILE"
VOLATILITY_ATR_LOOKBACK = 20
VOLATILITY_BBW_LOOKBACK = 20
VOLATILITY_VOLUME_LOOKBACK = 20
VOLATILITY_ATR_MULTIPLIER = 1.5
VOLATILITY_BBW_MULTIPLIER = 1.35
VOLATILITY_VOLUME_CONFIRMATION_MULTIPLIER = 1.5


def classify_rsi_state(rsi_value):
    """Return a stable RSI regime label used across summaries and rules.

    The prior code used ``<30`` for the human-readable summary but ``<50`` for
    the scorecard, which meant the prompt could describe the same RSI print as
    both "neutral" and bearish at once. These shared thresholds remove that
    contradiction.
    """
    rsi_value = coerce_float(rsi_value, 50.0)
    if rsi_value <= RSI_OVERSOLD_THRESHOLD:
        return "OVERSOLD"
    if rsi_value >= RSI_OVERBOUGHT_THRESHOLD:
        return "OVERBOUGHT"
    if rsi_value >= RSI_BULLISH_THRESHOLD:
        return "BULLISH"
    if rsi_value <= RSI_BEARISH_THRESHOLD:
        return "BEARISH"
    return "NEUTRAL"


def classify_stochastic_state(stochastic_k_value):
    """Return the stochastic regime label used by both TA and decision logic."""
    stochastic_k_value = coerce_float(stochastic_k_value, 50.0)
    if stochastic_k_value <= STOCH_OVERSOLD_THRESHOLD:
        return "OVERSOLD"
    if stochastic_k_value >= STOCH_OVERBOUGHT_THRESHOLD:
        return "OVERBOUGHT"
    return "NEUTRAL"


def _get_prior_rolling_average(series, lookback, fallback=0.0):
    """Return a rolling baseline that excludes the current bar when possible."""
    if series is None:
        return fallback

    clean_series = pd.to_numeric(series, errors='coerce').dropna()
    if clean_series.empty:
        return fallback

    if len(clean_series) > 1:
        baseline_window = clean_series.iloc[-(lookback + 1):-1]
        if baseline_window.empty:
            baseline_window = clean_series.iloc[:-1]
    else:
        baseline_window = clean_series.iloc[-1:]

    if baseline_window.empty:
        baseline_window = clean_series.tail(lookback)

    baseline = coerce_float(baseline_window.mean(), fallback)
    return baseline if baseline > 0 else fallback


def compute_bollinger_band_width_series(bbands):
    """Return the Bollinger Band Width series as a percent of the mid band."""
    if bbands is None or bbands.empty:
        return None

    try:
        upper = pd.to_numeric(bbands['BBU_20_2.0'], errors='coerce')
        lower = pd.to_numeric(bbands['BBL_20_2.0'], errors='coerce')
        mid = pd.to_numeric(bbands['BBM_20_2.0'], errors='coerce')
    except Exception:
        return None

    width = ((upper - lower) / mid.replace(0, pd.NA)) * 100.0
    width = width.replace([float('inf'), float('-inf')], pd.NA)
    return width.dropna()


def detect_market_regime(current_data):
    """Classify the current low-timeframe environment as RANGING, NORMAL, or VOLATILE.

    When ADX is supplied and remains below the confirmed-trend threshold, the
    bot treats the tape as choppy/ranging and suppresses fresh directional
    entries even if volatility is expanding.
    """
    current_atr = coerce_float(current_data.get('atr', 0.0), 0.0)
    atr_average = coerce_float(current_data.get('atr_avg', current_atr), current_atr)
    current_bbw = coerce_float(current_data.get('bb_width', 0.0), 0.0)
    bbw_average = coerce_float(current_data.get('bb_width_avg', current_bbw), current_bbw)
    current_volume = coerce_float(current_data.get('volume', 0.0), 0.0)
    volume_average = coerce_float(current_data.get('volume_avg', current_volume), current_volume)
    bbw_slope = coerce_float(current_data.get('bb_width_slope', 0.0), 0.0)
    adx_raw = current_data.get('adx')
    has_adx = adx_raw is not None
    adx_value = coerce_float(adx_raw, 0.0) if has_adx else 0.0

    atr_ratio = (current_atr / atr_average) if atr_average > 0 else 1.0
    bbw_ratio = (current_bbw / bbw_average) if bbw_average > 0 else 1.0
    volume_ratio = (current_volume / volume_average) if volume_average > 0 else 1.0

    if has_adx and adx_value < ADX_CONFIRMED_TREND_THRESHOLD:
        return {
            'market_regime': MARKET_REGIME_RANGING,
            'reason': (
                f"ADX {adx_value:.2f} below {ADX_CONFIRMED_TREND_THRESHOLD:.2f}; "
                "treat the tape as choppy/ranging and suppress fresh directional entries."
            ),
            'atr_ratio': round(atr_ratio, 4),
            'bb_width_ratio': round(bbw_ratio, 4),
            'volume_ratio': round(volume_ratio, 4),
        }

    reasons = []
    if atr_ratio >= VOLATILITY_ATR_MULTIPLIER:
        reasons.append(f"ATR x{atr_ratio:.2f} vs {VOLATILITY_ATR_LOOKBACK}-bar average")
    if bbw_ratio >= VOLATILITY_BBW_MULTIPLIER and bbw_slope >= 0:
        reasons.append(f"BBW x{bbw_ratio:.2f} with expanding bands")
    if volume_ratio >= VOLATILITY_VOLUME_CONFIRMATION_MULTIPLIER and (
            atr_ratio >= (VOLATILITY_ATR_MULTIPLIER - 0.2)
            or bbw_ratio >= (VOLATILITY_BBW_MULTIPLIER - 0.1)):
        reasons.append(f"Volume x{volume_ratio:.2f} confirms the volatility spike")

    market_regime = MARKET_REGIME_VOLATILE if reasons else MARKET_REGIME_NORMAL
    return {
        'market_regime': market_regime,
        'reason': '; '.join(reasons) if reasons else 'ATR and BBW remain inside their normal ranges.',
        'atr_ratio': round(atr_ratio, 4),
        'bb_width_ratio': round(bbw_ratio, 4),
        'volume_ratio': round(volume_ratio, 4),
    }

# ------------------------------------------------------------------ #
#  VWAP
# ------------------------------------------------------------------ #

def compute_vwap_value(df):
    """Compute the latest VWAP value from an OHLCV DataFrame.

    Returns ``None`` when the input is unusable (missing volume, wrong
    index type, etc.).
    """
    if df is None or 'volume' not in df.columns:
        return None

    try:
        price_frame = df[['high', 'low', 'close', 'volume']].copy()
        if isinstance(price_frame.index, pd.MultiIndex):
            price_frame.index = price_frame.index.get_level_values(-1)

        if not isinstance(price_frame.index, pd.DatetimeIndex):
            return None

        if price_frame.index.tz is not None:
            # pandas_ta VWAP groups with to_period(); normalize to
            # exchange-local naive time so the session anchor stays
            # correct and pandas doesn't emit timezone-drop warnings.
            price_frame.index = (
                price_frame.index
                .tz_convert(VWAP_SESSION_TIMEZONE)
                .tz_localize(None)
            )

        price_frame = price_frame.sort_index()
        vwap_series = ta.vwap(
            price_frame['high'],
            price_frame['low'],
            price_frame['close'],
            price_frame['volume'],
        )
        if vwap_series is None or vwap_series.empty:
            return None

        vwap_val = coerce_float(vwap_series.iloc[-1], 0.0)
        return vwap_val if vwap_val > 0 else None
    except Exception:
        return None


# ------------------------------------------------------------------ #
#  Full human-readable technical summary
# ------------------------------------------------------------------ #

def compute_technical_signals(df):
    """Return a multi-line string summarising all technical indicators.

    The string is inserted verbatim into the LLM prompt so that the
    model can see the current state of the market.
    """
    try:
        if df is None or len(df) < MIN_TA_BARS:
            available_bars = len(df) if df is not None else 0
            return f"Not enough data for technical analysis ({available_bars}/{MIN_TA_BARS} bars)."

        df = df.copy()
        current_price = coerce_float(df['close'].iloc[-1], 0.0)
        if current_price <= 0:
            return "Technical signals currently unavailable."

        df['RSI'] = ta.rsi(df['close'], length=14)
        rsi_val = coerce_float(df['RSI'].iloc[-1], 50.0)
        rsi_state = classify_rsi_state(rsi_val)

        df['EMA9'] = ta.ema(df['close'], length=9)
        df['EMA21'] = ta.ema(df['close'], length=21)
        ema9 = coerce_float(df['EMA9'].iloc[-1], current_price)
        ema21 = coerce_float(df['EMA21'].iloc[-1], current_price)

        macd = ta.macd(df['close'])
        if macd is None or macd.empty:
            return "Technical signals currently unavailable."
        macd_val = coerce_float(macd['MACD_12_26_9'].iloc[-1], 0.0)
        macd_sig = coerce_float(macd['MACDs_12_26_9'].iloc[-1], 0.0)
        macd_hist = coerce_float(macd['MACDh_12_26_9'].iloc[-1], 0.0)

        df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)
        atr_val = coerce_float(df['ATR'].iloc[-1], 0.0)

        bbands = ta.bbands(df['close'], length=20, std=2)
        if bbands is None or bbands.empty:
            return "Technical signals currently unavailable."
        bbl = coerce_float(bbands['BBL_20_2.0'].iloc[-1], current_price)
        bbu = coerce_float(bbands['BBU_20_2.0'].iloc[-1], current_price)
        bbm = coerce_float(bbands['BBM_20_2.0'].iloc[-1], current_price)
        bb_width_series = compute_bollinger_band_width_series(bbands)
        bb_width = coerce_float(bb_width_series.iloc[-1], 0.0) if bb_width_series is not None and not bb_width_series.empty else 0.0
        bb_width_avg = _get_prior_rolling_average(bb_width_series, VOLATILITY_BBW_LOOKBACK, bb_width)
        prev_bb_width = coerce_float(
            bb_width_series.iloc[-2] if bb_width_series is not None and len(bb_width_series) > 1 else bb_width,
            bb_width,
        )
        bb_width_slope = bb_width - prev_bb_width

        bb_status = "Neutral (Inside Volatility Bands)"
        if current_price >= bbu:
            bb_status = "Price Piercing UPPER Band (Overbought or Strong Breakout)"
        elif current_price <= bbl:
            bb_status = "Price Piercing LOWER Band (Oversold or Strong Breakdown)"

        df['SMA50'] = ta.sma(df['close'], length=50)
        sma50_raw = coerce_float(df['SMA50'].iloc[-1], 0.0)
        sma50_val = sma50_raw if sma50_raw > 0 else None

        adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
        adx_val = coerce_float(adx_df['ADX_14'].iloc[-1], 0.0) if adx_df is not None and not adx_df.empty else 0.0
        di_plus = coerce_float(adx_df['DMP_14'].iloc[-1], 0.0) if adx_df is not None and not adx_df.empty else 0.0
        di_minus = coerce_float(adx_df['DMN_14'].iloc[-1], 0.0) if adx_df is not None and not adx_df.empty else 0.0

        stoch_df = ta.stoch(df['high'], df['low'], df['close'])
        stoch_k = coerce_float(stoch_df['STOCHk_14_3_3'].iloc[-1], 50.0) if stoch_df is not None and not stoch_df.empty else 50.0
        stoch_d = coerce_float(stoch_df['STOCHd_14_3_3'].iloc[-1], 50.0) if stoch_df is not None and not stoch_df.empty else 50.0
        stochastic_state = classify_stochastic_state(stoch_k)

        sma_str = f"${sma50_val:.2f}" if sma50_val is not None else "N/A"
        sma_status = (
            "Price is above SMA 50" if sma50_val is not None and current_price > sma50_val
            else "Price is below SMA 50" if sma50_val is not None
            else "SMA 50 unavailable"
        )

        div_lookback = min(5, len(df) - 1)
        prev_rsi = coerce_float(
            df['RSI'].iloc[-(div_lookback + 1)] if len(df) > div_lookback else rsi_val,
            rsi_val,
        )
        prev_close = coerce_float(
            df['close'].iloc[-(div_lookback + 1)] if len(df) > div_lookback else current_price,
            current_price,
        )
        rsi_divergence = "None"
        if current_price > prev_close and rsi_val < prev_rsi:
            rsi_divergence = f"Bearish (price higher, RSI lower over {div_lookback} bars - weakening momentum)"
        elif current_price < prev_close and rsi_val > prev_rsi:
            rsi_divergence = f"Bullish (price lower, RSI higher over {div_lookback} bars - building momentum)"

        prev_macd_hist = coerce_float(
            macd['MACDh_12_26_9'].iloc[-2] if len(macd) > 1 else macd_hist,
            macd_hist,
        )
        macd_momentum = "Strengthening" if abs(macd_hist) > abs(prev_macd_hist) else "Weakening"

        # VWAP — institutional reference level for the oil market session
        vwap_val = compute_vwap_value(df)
        vwap_status = "N/A"
        if vwap_val is not None:
            vwap_status = (
                f"${vwap_val:.2f} ("
                f"{'Price ABOVE VWAP (bullish institutional bias)' if current_price > vwap_val else 'Price BELOW VWAP (bearish institutional bias)'}"
                f")"
            )

        # OBV — volume momentum confirmation
        obv_trend = "N/A"
        if 'volume' in df.columns:
            try:
                obv_series = ta.obv(df['close'], df['volume'])
                if obv_series is not None and not obv_series.empty and len(obv_series) >= 10:
                    obv_now = coerce_float(obv_series.iloc[-1], 0.0)
                    obv_prev = coerce_float(obv_series.iloc[-10], obv_now)
                    obv_diff = obv_now - obv_prev
                    if obv_diff > 0:
                        obv_trend = "Rising (volume confirms buying pressure)"
                    elif obv_diff < 0:
                        obv_trend = "Falling (volume confirms selling pressure)"
                    else:
                        obv_trend = "Flat (no volume conviction)"
            except Exception:
                pass

        current_volume = coerce_float(df['volume'].iloc[-1], 0.0) if 'volume' in df.columns else 0.0
        volume_avg = _get_prior_rolling_average(df['volume'] if 'volume' in df.columns else None, VOLATILITY_VOLUME_LOOKBACK, current_volume)
        atr_avg = _get_prior_rolling_average(df['ATR'], VOLATILITY_ATR_LOOKBACK, atr_val)
        regime_snapshot = detect_market_regime({
            'atr': atr_val,
            'atr_avg': atr_avg,
            'bb_width': bb_width,
            'bb_width_avg': bb_width_avg,
            'bb_width_slope': bb_width_slope,
            'volume': current_volume,
            'volume_avg': volume_avg,
            'adx': adx_val,
        })
        adx_status = (
            "Ranging/Choppy - directional entries suppressed"
            if adx_val < ADX_CONFIRMED_TREND_THRESHOLD
            else "Trend strong enough for directional entries"
        )

        summary = (
            f"- RSI (14): {rsi_val:.2f} ({rsi_state.replace('_', ' ').title()})\n"
            f"- RSI Divergence: {rsi_divergence}\n"
            f"- Stochastic (14,3,3): %K={stoch_k:.2f}, %D={stoch_d:.2f} ({stochastic_state.replace('_', ' ').title()})\n"
            f"- EMA Crossover: {'Bullish (EMA9 > EMA21)' if ema9 > ema21 else 'Bearish (EMA9 < EMA21)'} | Gap: ${abs(ema9 - ema21):.4f}\n"
            f"- MACD: {'Bullish' if macd_val > macd_sig else 'Bearish'} | MACD={macd_val:.4f} Signal={macd_sig:.4f} Hist={macd_hist:.4f} ({macd_momentum})\n"
            f"- ADX (Trend Strength): {adx_val:.2f} ({adx_status}) | +DI={di_plus:.2f} -DI={di_minus:.2f}\n"
            f"- VWAP (Institutional Level): {vwap_status}\n"
            f"- OBV (Volume Momentum): {obv_trend}\n"
            f"- SMA 50 (50-bar MA): {sma_str} ({sma_status})\n"
            f"- Volatility (ATR 14): ${atr_val:.4f}\n"
            f"- Bollinger Band Width: {bb_width:.2f}% | Avg {bb_width_avg:.2f}% | Ratio x{regime_snapshot['bb_width_ratio']:.2f}\n"
            f"- Market Regime: {regime_snapshot['market_regime']} ({regime_snapshot['reason']})\n"
            f"- Bollinger Bands: {bb_status} (Lower ${bbl:.2f} | Mid ${bbm:.2f} | Upper ${bbu:.2f})"
        )
        return summary
    except Exception as e:
        logger.error(f"TA Error: {e}")
        return "Technical signals currently unavailable."


# ------------------------------------------------------------------ #
#  Structured rule-input dict (consumed by decision_maker)
# ------------------------------------------------------------------ #

def build_market_rule_inputs(df):
    """Compute a flat dict of all indicator values for rule evaluation.

    Returns ``None`` when the DataFrame is too short or otherwise
    unusable. Sub-25 ADX prints are marked as a shared ``RANGING`` regime so
    downstream score/output layers can suppress fresh directional trades.
    """
    try:
        if df is None or len(df) < MIN_TA_BARS:
            logger.warning(
                f"Not enough bars for rule inputs: "
                f"{0 if df is None else len(df)}/{MIN_TA_BARS}"
            )
            return None

        current_price = coerce_float(df['close'].iloc[-1], 0.0)
        if current_price <= 0:
            return None

        rsi_series = ta.rsi(df['close'], length=14)
        ema9_series = ta.ema(df['close'], length=9)
        ema21_series = ta.ema(df['close'], length=21)
        macd_df = ta.macd(df['close'])
        atr_series = ta.atr(df['high'], df['low'], df['close'], length=14)
        bbands = ta.bbands(df['close'], length=20, std=2)
        sma50_series = ta.sma(df['close'], length=50)
        adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
        stoch_df = ta.stoch(df['high'], df['low'], df['close'])

        if (macd_df is None or macd_df.empty or bbands is None or bbands.empty
            or adx_df is None or adx_df.empty or stoch_df is None or stoch_df.empty):
            return None

        rsi_val = coerce_float(rsi_series.iloc[-1], 50.0)
        prev_rsi = coerce_float(rsi_series.iloc[-2] if len(rsi_series) > 1 else rsi_val, rsi_val)
        ema9 = coerce_float(ema9_series.iloc[-1], current_price)
        ema21 = coerce_float(ema21_series.iloc[-1], current_price)
        prev_ema9 = coerce_float(ema9_series.iloc[-2] if len(ema9_series) > 1 else ema9, ema9)
        prev_ema21 = coerce_float(ema21_series.iloc[-2] if len(ema21_series) > 1 else ema21, ema21)
        ema_gap = ema9 - ema21
        prev_ema_gap = prev_ema9 - prev_ema21

        macd_val = coerce_float(macd_df['MACD_12_26_9'].iloc[-1], 0.0)
        macd_sig = coerce_float(macd_df['MACDs_12_26_9'].iloc[-1], 0.0)
        macd_hist = coerce_float(macd_df['MACDh_12_26_9'].iloc[-1], 0.0)
        prev_macd_hist = coerce_float(macd_df['MACDh_12_26_9'].iloc[-2] if len(macd_df) > 1 else macd_hist, macd_hist)
        macd_hist_slope = macd_hist - prev_macd_hist
        prev_macd_diff = prev_ema_gap if len(macd_df) < 2 else coerce_float(macd_df['MACD_12_26_9'].iloc[-2], 0.0) - coerce_float(macd_df['MACDs_12_26_9'].iloc[-2], 0.0)
        macd_diff = macd_val - macd_sig

        atr_val = coerce_float(atr_series.iloc[-1], 0.0)
        atr_avg = _get_prior_rolling_average(atr_series, VOLATILITY_ATR_LOOKBACK, atr_val)
        sma50_val = coerce_float(sma50_series.iloc[-1], 0.0)
        adx_val = coerce_float(adx_df['ADX_14'].iloc[-1], 0.0)
        prev_adx = coerce_float(adx_df['ADX_14'].iloc[-2] if len(adx_df) > 1 else adx_val, adx_val)
        adx_slope = adx_val - prev_adx
        di_plus = coerce_float(adx_df['DMP_14'].iloc[-1], 0.0)
        di_minus = coerce_float(adx_df['DMN_14'].iloc[-1], 0.0)
        stoch_k = coerce_float(stoch_df['STOCHk_14_3_3'].iloc[-1], 50.0)
        stoch_d = coerce_float(stoch_df['STOCHd_14_3_3'].iloc[-1], 50.0)
        bollinger_lower = coerce_float(bbands['BBL_20_2.0'].iloc[-1], current_price)
        bollinger_mid = coerce_float(bbands['BBM_20_2.0'].iloc[-1], current_price)
        bollinger_upper = coerce_float(bbands['BBU_20_2.0'].iloc[-1], current_price)
        bb_width_series = compute_bollinger_band_width_series(bbands)
        bb_width = coerce_float(bb_width_series.iloc[-1], 0.0) if bb_width_series is not None and not bb_width_series.empty else 0.0
        bb_width_avg = _get_prior_rolling_average(bb_width_series, VOLATILITY_BBW_LOOKBACK, bb_width)
        prev_bb_width = coerce_float(
            bb_width_series.iloc[-2] if bb_width_series is not None and len(bb_width_series) > 1 else bb_width,
            bb_width,
        )
        bb_width_slope = bb_width - prev_bb_width
        current_volume = coerce_float(df['volume'].iloc[-1], 0.0) if 'volume' in df.columns else 0.0
        volume_avg = _get_prior_rolling_average(df['volume'] if 'volume' in df.columns else None, VOLATILITY_VOLUME_LOOKBACK, current_volume)

        prev_close = coerce_float(df['close'].iloc[-2] if len(df) > 1 else current_price, current_price)
        price_slope = current_price - prev_close

        ema_signal = "BULLISH" if ema_gap > 0 else "BEARISH" if ema_gap < 0 else "NEUTRAL"
        ema_cross_flipped = (ema_gap > 0 and prev_ema_gap <= 0) or (ema_gap < 0 and prev_ema_gap >= 0)
        macd_signal = "BULLISH" if macd_diff > 0 else "BEARISH" if macd_diff < 0 else "NEUTRAL"
        macd_cross_flipped = (macd_diff > 0 and prev_macd_diff <= 0) or (macd_diff < 0 and prev_macd_diff >= 0)
        price_vs_sma50 = "ABOVE" if sma50_val > 0 and current_price > sma50_val else "BELOW" if sma50_val > 0 else "UNKNOWN"
        stochastic_state = classify_stochastic_state(stoch_k)
        rsi_state = classify_rsi_state(rsi_val)

        # 5-bar lookback for RSI divergence detection (reduces noise vs 1-bar)
        div_lookback = min(5, len(df) - 1)
        div_prev_close = coerce_float(df['close'].iloc[-(div_lookback + 1)] if len(df) > div_lookback else current_price, current_price)
        div_prev_rsi = coerce_float(rsi_series.iloc[-(div_lookback + 1)] if len(rsi_series) > div_lookback else rsi_val, rsi_val)
        div_price_change = current_price - div_prev_close
        div_rsi_change = rsi_val - div_prev_rsi

        rsi_divergence_flag = False
        rsi_divergence_direction = "NONE"
        if div_price_change > 0 and div_rsi_change < 0:
            rsi_divergence_flag = True
            rsi_divergence_direction = "BEARISH"
        elif div_price_change < 0 and div_rsi_change > 0:
            rsi_divergence_flag = True
            rsi_divergence_direction = "BULLISH"

        # VWAP — institutional reference for the oil market session
        vwap_val = compute_vwap_value(df)

        # OBV slope over last 10 bars
        obv_slope = 0.0
        if 'volume' in df.columns:
            try:
                obv_series = ta.obv(df['close'], df['volume'])
                if obv_series is not None and not obv_series.empty and len(obv_series) >= 10:
                    obv_slope = coerce_float(obv_series.iloc[-1], 0.0) - coerce_float(obv_series.iloc[-10], 0.0)
            except Exception:
                pass

        macd_momentum_state = "STRENGTHENING" if abs(macd_hist) > abs(prev_macd_hist) else "WEAKENING"
        trend_regime = "NO_TREND"
        if adx_val < ADX_MICRO_TREND_THRESHOLD:
            trend_regime = "NO_TREND"
        elif adx_val < ADX_CONFIRMED_TREND_THRESHOLD:
            trend_regime = "EMERGING_TREND"
        else:
            trend_regime = "CONFIRMED_TREND"

        regime_snapshot = detect_market_regime({
            'atr': atr_val,
            'atr_avg': atr_avg,
            'bb_width': bb_width,
            'bb_width_avg': bb_width_avg,
            'bb_width_slope': bb_width_slope,
            'volume': current_volume,
            'volume_avg': volume_avg,
            'adx': adx_val,
        })
        band_touch_buffer = max(atr_val * 0.1, current_price * 0.0005) if current_price > 0 else 0.0

        return {
            "price": round(current_price, 4),
            "prev_close": round(prev_close, 4),
            "price_slope": round(price_slope, 4),
            "rsi": round(rsi_val, 4),
            "rsi_state": rsi_state,
            "rsi_prev": round(prev_rsi, 4),
            "rsi_divergence_flag": rsi_divergence_flag,
            "rsi_divergence_direction": rsi_divergence_direction,
            "ema9": round(ema9, 4),
            "ema21": round(ema21, 4),
            "ema_gap": round(ema_gap, 4),
            "ema_signal": ema_signal,
            "ema_cross_flipped": ema_cross_flipped,
            "macd": round(macd_val, 4),
            "macd_signal_line": round(macd_sig, 4),
            "macd_hist": round(macd_hist, 4),
            "macd_hist_prev": round(prev_macd_hist, 4),
            "macd_hist_slope": round(macd_hist_slope, 4),
            "macd_signal": macd_signal,
            "macd_cross_flipped": macd_cross_flipped,
            "macd_momentum_state": macd_momentum_state,
            "atr": round(atr_val, 4),
            "atr_avg": round(atr_avg, 4),
            "atr_ratio": regime_snapshot['atr_ratio'],
            "sma50": round(sma50_val, 4) if sma50_val > 0 else 0.0,
            "price_vs_sma50": price_vs_sma50,
            "adx": round(adx_val, 4),
            "adx_prev": round(prev_adx, 4),
            "adx_slope": round(adx_slope, 4),
            "di_plus": round(di_plus, 4),
            "di_minus": round(di_minus, 4),
            "trend_regime": trend_regime,
            "stoch_k": round(stoch_k, 4),
            "stoch_d": round(stoch_d, 4),
            "stochastic_state": stochastic_state,
            "bollinger_lower": round(bollinger_lower, 4),
            "bollinger_mid": round(bollinger_mid, 4),
            "bollinger_upper": round(bollinger_upper, 4),
            "bb_width": round(bb_width, 4),
            "bb_width_avg": round(bb_width_avg, 4),
            "bb_width_slope": round(bb_width_slope, 4),
            "bb_width_ratio": regime_snapshot['bb_width_ratio'],
            "vwap": round(vwap_val, 4) if vwap_val is not None else None,
            "price_vs_vwap": "ABOVE" if vwap_val is not None and current_price > vwap_val else "BELOW" if vwap_val is not None else "UNKNOWN",
            "volume": round(current_volume, 2),
            "volume_avg": round(volume_avg, 2),
            "volume_ratio": regime_snapshot['volume_ratio'],
            "obv_slope": round(obv_slope, 2),
            "obv_signal": "BULLISH" if obv_slope > 0 else "BEARISH" if obv_slope < 0 else "NEUTRAL",
            "market_regime": regime_snapshot['market_regime'],
            "market_regime_reason": regime_snapshot['reason'],
            "ranging_filter_active": regime_snapshot['market_regime'] == MARKET_REGIME_RANGING,
            "price_touches_lower_band": bool(bollinger_lower > 0 and current_price <= (bollinger_lower + band_touch_buffer)),
            "price_touches_upper_band": bool(bollinger_upper > 0 and current_price >= (bollinger_upper - band_touch_buffer)),
        }
    except Exception as e:
        logger.error(f"Market rule input build failed: {e}")
        return None


# ------------------------------------------------------------------ #
#  Higher-timeframe (15-min) trend context
# ------------------------------------------------------------------ #

def compute_higher_tf_context(df_htf):
    """Compute key indicators on 15-minute bars for higher-timeframe trend context."""
    try:
        if df_htf is None or len(df_htf) < 30:
            return None

        current_price = coerce_float(df_htf['close'].iloc[-1], 0.0)
        if current_price <= 0:
            return None

        rsi = ta.rsi(df_htf['close'], length=14)
        rsi_val = coerce_float(rsi.iloc[-1], 50.0) if rsi is not None and not rsi.empty else 50.0

        ema9 = ta.ema(df_htf['close'], length=9)
        ema21 = ta.ema(df_htf['close'], length=21)
        ema9_val = coerce_float(ema9.iloc[-1], current_price) if ema9 is not None and not ema9.empty else current_price
        ema21_val = coerce_float(ema21.iloc[-1], current_price) if ema21 is not None and not ema21.empty else current_price

        macd_df = ta.macd(df_htf['close'])
        if macd_df is None or macd_df.empty:
            return None
        macd_val = coerce_float(macd_df['MACD_12_26_9'].iloc[-1], 0.0)
        macd_sig = coerce_float(macd_df['MACDs_12_26_9'].iloc[-1], 0.0)

        sma50 = ta.sma(df_htf['close'], length=50)
        sma50_val = coerce_float(sma50.iloc[-1], 0.0) if sma50 is not None and not sma50.empty else 0.0

        adx_df = ta.adx(df_htf['high'], df_htf['low'], df_htf['close'], length=14)
        adx_val = coerce_float(adx_df['ADX_14'].iloc[-1], 0.0) if adx_df is not None and not adx_df.empty else 0.0
        di_plus = coerce_float(adx_df['DMP_14'].iloc[-1], 0.0) if adx_df is not None and not adx_df.empty else 0.0
        di_minus = coerce_float(adx_df['DMN_14'].iloc[-1], 0.0) if adx_df is not None and not adx_df.empty else 0.0

        ema_signal = "BULLISH" if ema9_val > ema21_val else "BEARISH"
        macd_signal = "BULLISH" if macd_val > macd_sig else "BEARISH"
        price_vs_sma50 = "ABOVE" if sma50_val > 0 and current_price > sma50_val else "BELOW" if sma50_val > 0 else "UNKNOWN"
        trend_regime = (
            "NO_TREND" if adx_val < ADX_MICRO_TREND_THRESHOLD
            else "EMERGING_TREND" if adx_val < ADX_CONFIRMED_TREND_THRESHOLD
            else "CONFIRMED_TREND"
        )

        return {
            "rsi": round(rsi_val, 2),
            "ema_signal": ema_signal,
            "macd_signal": macd_signal,
            "adx": round(adx_val, 2),
            "di_plus": round(di_plus, 2),
            "di_minus": round(di_minus, 2),
            "price_vs_sma50": price_vs_sma50,
            "trend_regime": trend_regime,
        }
    except Exception as e:
        logger.error(f"Higher TF analysis error: {e}")
        return None


# ------------------------------------------------------------------ #
#  Rule-snapshot formatting (compact one-liner for logs)
# ------------------------------------------------------------------ #

def format_rule_snapshot(rule_inputs, sentiment_snapshot):
    """Build a compact one-line snapshot for log / diagnostic output."""
    vwap_str = f"VWAP={rule_inputs.get('price_vs_vwap', 'N/A')}" if rule_inputs.get('vwap') else "VWAP=N/A"
    obv_str = f"OBV={rule_inputs.get('obv_signal', 'N/A')}"
    regime_str = f"MarketRegime={rule_inputs.get('market_regime', MARKET_REGIME_NORMAL)}"
    htf = rule_inputs.get("htf")
    htf_str = (
        f"HTF_EMA={htf.get('ema_signal', 'N/A')} HTF_MACD={htf.get('macd_signal', 'N/A')}"
        if htf else "HTF=N/A"
    )
    return (
        f"ADX={rule_inputs['adx']:.2f} | ADX_Slope={rule_inputs['adx_slope']:+.4f} | Regime={rule_inputs['trend_regime']} | "
        f"EMA_Cross={rule_inputs['ema_signal']} | MACD_Signal={rule_inputs['macd_signal']} | "
        f"MACD_Hist_Slope={rule_inputs['macd_hist_slope']:+.4f} | RSI={rule_inputs['rsi']:.2f} | "
        f"RSI_Divergence_Flag={rule_inputs['rsi_divergence_flag']} ({rule_inputs['rsi_divergence_direction']}) | "
        f"Price_vs_SMA50={rule_inputs['price_vs_sma50']} | StochK={rule_inputs['stoch_k']:.2f} | "
        f"{vwap_str} | {obv_str} | {regime_str} | {htf_str} | "
        f"Sentiment_Score={sentiment_snapshot['score']} ({sentiment_snapshot['bias']}) | "
        f"Macro_Shock={sentiment_snapshot['macro_shock']} | Roll_Date_Active={sentiment_snapshot['roll_date_active']}"
    )

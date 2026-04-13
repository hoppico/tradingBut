"""
utilities — Cross-cutting pure-utility functions.

These helper functions are used by virtually every other module in the
package.  They have **no** dependencies on other ``src`` modules and
therefore sit at the very bottom of the import graph.
"""

import html
import math


# ------------------------------------------------------------------ #
#  Numeric coercion
# ------------------------------------------------------------------ #

def coerce_float(value, fallback=0.0):
    """Safely convert *value* to ``float``.

    Returns *fallback* when *value* is ``None``, non-numeric, ``NaN``
    or ``±Inf``.
    """
    try:
        numeric_value = float(value)
        return numeric_value if math.isfinite(numeric_value) else fallback
    except Exception:
        return fallback


# ------------------------------------------------------------------ #
#  Telegram HTML escaping
# ------------------------------------------------------------------ #

def escape_telegram_html(value):
    """Escape ``<``, ``>``, ``&`` for Telegram HTML parse mode."""
    return html.escape(str(value), quote=False)

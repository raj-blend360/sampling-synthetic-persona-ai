"""
shared/bracket_parser.py — Income bracket string parser.

Single public function:
  parse_bracket(s, open_bracket_cap) -> (lower: float, upper: float)

Handles the bracket formats present in the Epsilon ADV_TGT_INCOME_30 column
and in user-supplied income range strings.  Returns a (lower, upper) tuple
of floats.  Never raises — returns (0.0, open_bracket_cap) as fallback
with a logged WARNING.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# ── Normalisation helpers ─────────────────────────────────────────────────────

def _parse_money(s: str) -> float:
    """Convert '$100,000', '$100K', '100000', '$100 000' etc. to float."""
    s = s.strip().lstrip("$").replace(",", "").replace(" ", "")
    if s.upper().endswith("K"):
        return float(s[:-1]) * 1_000
    if s.upper().endswith("M"):
        return float(s[:-1]) * 1_000_000
    return float(s)


# Patterns for the various income bracket string formats found in Epsilon
_RANGE_RE = re.compile(
    r"^\s*\$?\s*(?P<lo>[\d,\. ]+[kKmM]?)"   # lower bound: $50,000 or $ 0
    r"\s*[-–]\s*"                              # separator: dash or en-dash
    r"\$?\s*(?P<hi>[\d,\. ]+[kKmM]?)\s*$",   # upper bound
    re.IGNORECASE,
)

_GT_RE = re.compile(
    r"^\s*(>|>=|more\s+than|over)\s*\$?\s*(?P<v>[\d,\. ]+[kKmM]?)\s*$",
    re.IGNORECASE,
)

_LT_RE = re.compile(
    r"^\s*(<|<=|less\s+than|under|below)\s*\$?\s*(?P<v>[\d,\. ]+[kKmM]?)\s*$",
    re.IGNORECASE,
)

# "$250,000 or More" / "$250K or more"
_OR_MORE_RE = re.compile(
    r"^\s*\$?\s*(?P<v>[\d,\. ]+[kKmM]?)\s+or\s+more\s*$",
    re.IGNORECASE,
)

# "Under $25,000"
_UNDER_RE = re.compile(
    r"^\s*under\s+\$?\s*(?P<v>[\d,\. ]+[kKmM]?)\s*$",
    re.IGNORECASE,
)

# "$ 0 - $ 14,999"  (Epsilon uses a space after $)
_EPSILON_ZERO_RE = re.compile(
    r"^\s*\$\s*0\s*[-–]\s*\$?\s*(?P<hi>[\d,\. ]+[kKmM]?)\s*$",
    re.IGNORECASE,
)


def parse_bracket(s: str, open_bracket_cap: float = 50_000.0) -> tuple[float, float]:
    """
    Parse an income bracket string and return (lower, upper) as floats.

    Supported formats:
      "$100,000-$149,999"       → (100000.0, 149999.0)
      "$100K-$200K"             → (100000.0, 200000.0)
      "$200,000 - 249,999"      → (200000.0, 249999.0)   (missing $ on upper)
      "$ 0 - $ 14,999"          → (0.0, 14999.0)
      ">$250,000"               → (250000.0, 250000.0 + open_bracket_cap)
      ">$250K"                  → (250000.0, 250000.0 + open_bracket_cap)
      "$250,000 or More"        → (250000.0, 250000.0 + open_bracket_cap)
      "<$25,000"                → (0.0, 25000.0)
      "Under $25,000"           → (0.0, 25000.0)

    Returns (0.0, open_bracket_cap) and logs a WARNING on parse failure.
    """
    if not s or not isinstance(s, str):
        logger.warning("parse_bracket: empty or non-string input %r — using fallback", s)
        return 0.0, open_bracket_cap

    text = s.strip()

    # "or more" pattern
    m = _OR_MORE_RE.match(text)
    if m:
        v = _parse_money(m.group("v"))
        return v, v + open_bracket_cap

    # "Under $X" pattern
    m = _UNDER_RE.match(text)
    if m:
        v = _parse_money(m.group("v"))
        return 0.0, v

    # "$ 0 - $ X" Epsilon zero-based bracket
    m = _EPSILON_ZERO_RE.match(text)
    if m:
        hi = _parse_money(m.group("hi"))
        return 0.0, hi

    # Standard range "$X - $Y" or "$X - Y"
    m = _RANGE_RE.match(text)
    if m:
        try:
            lo = _parse_money(m.group("lo"))
            hi = _parse_money(m.group("hi"))
            return lo, hi
        except ValueError:
            pass

    # Greater-than patterns
    m = _GT_RE.match(text)
    if m:
        v = _parse_money(m.group("v"))
        return v, v + open_bracket_cap

    # Less-than patterns
    m = _LT_RE.match(text)
    if m:
        v = _parse_money(m.group("v"))
        return 0.0, v

    # Last-ditch: if it looks like a plain number treat it as midpoint ±0
    try:
        v = _parse_money(text)
        return v, v
    except ValueError:
        pass

    logger.warning(
        "parse_bracket: unrecognised format %r — using fallback (0, %g)",
        s, open_bracket_cap,
    )
    return 0.0, open_bracket_cap


def bracket_midpoint(s: str, open_bracket_cap: float = 50_000.0) -> float:
    """Return the midpoint of a bracket string. Used when jitter is disabled."""
    lo, hi = parse_bracket(s, open_bracket_cap)
    return (lo + hi) / 2.0

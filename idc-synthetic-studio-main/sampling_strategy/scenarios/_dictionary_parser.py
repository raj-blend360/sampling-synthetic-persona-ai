"""
scenarios/_dictionary_parser.py — Epsilon data dictionary reader (S3 internal).

Verbatim port of scenario3/utils/dictionary_parser.py.
Internal to scenario3.py — not shared with S1/S2.

Public API:
  get_dictionary(xlsx_path: str | Path) -> dict
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CACHE: dict[str, dict] = {}


def _infer_data_type(col_name: str, values: dict) -> str:
    """Infer data type from column name and value codes."""
    name_upper = col_name.upper()

    if set(values.keys()) <= {"Present", "Blank", "present", "blank", ""}:
        return "numeric"

    descriptions = " ".join(str(v) for v in values.values()).lower()
    if any(tok in descriptions for tok in ["$", "income", "salary", "dollar"]):
        return "categorical_bracket"

    numeric_patterns = [
        "AGE", "YEAR", "NUM_", "NUMBER_", "SCORE", "INDEX",
        "AMOUNT", "VALUE", "RATE", "PCT", "RATIO", "QUINT",
        "LATITUDE", "LONGITUDE",
    ]
    if any(pat in name_upper for pat in numeric_patterns):
        return "numeric"

    return "categorical"


def get_dictionary(xlsx_path: str | Path) -> dict[str, dict[str, Any]]:
    """
    Parse the Epsilon data dictionary xlsx and return a lookup dict.

    Structure returned:
      {
        "INDIVIDUAL_EXACT_AGE": {
          "description": "Individual Exact Age - No Restricted Source (Enhanced)",
          "data_type": "numeric",
          "value_codes": {"Present": "Present", "Blank": "Blank"}
        },
        ...
      }
    """
    key = str(xlsx_path)
    if key in _CACHE:
        return _CACHE[key]

    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("openpyxl is required: pip install openpyxl") from exc

    path = Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(f"Data dictionary not found: {path}")

    logger.info("Parsing Epsilon data dictionary: %s", path)

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    ws = wb.active

    dictionary: dict[str, dict] = {}
    current_col: str | None = None
    current_desc: str = ""
    current_values: dict[str, str] = {}

    def _flush():
        if current_col:
            dictionary[current_col] = {
                "description": current_desc,
                "data_type": _infer_data_type(current_col, current_values),
                "value_codes": dict(current_values),
            }

    for row in ws.iter_rows(values_only=True):
        snowflake_name = str(row[0]).strip() if row[0] is not None else ""
        field_desc = str(row[3]).strip() if row[3] is not None else ""
        value_code = row[9]
        value_desc = row[10]

        if snowflake_name and snowflake_name not in ("", "Snowflake Name"):
            _flush()
            current_col = snowflake_name
            current_desc = field_desc if field_desc else snowflake_name
            current_values = {}
            if value_desc is not None and str(value_desc).strip():
                vd = str(value_desc).strip()
                current_values[vd] = vd
        else:
            if current_col and value_desc is not None and str(value_desc).strip():
                vd = str(value_desc).strip()
                current_values[vd] = vd

    _flush()
    wb.close()

    logger.info("Dictionary loaded: %d columns parsed", len(dictionary))
    _CACHE[key] = dictionary
    return dictionary

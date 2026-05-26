"""
scenarios/scenario1.py — Scenario 1: individual-level CRM → band join → one skeleton per record.

Port of scenario1/pipeline.py and all its steps, rewritten to use shared modules.
All business logic preserved; only imports and output calls changed.

Public API:
  run(cfg, config_path, args, output_dir) -> None
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from shared.bracket_parser import bracket_midpoint
from shared.config_loader import load_config, update_config
from shared.epsilon_loader import load_for_scenario1
from shared.epsilon_source import load_epsilon_dataframe
from shared.logger import get_logger
from shared.skeleton_writer import write_skeletons

logger = logging.getLogger(__name__)

TOTAL_STEPS = 5


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 — Schema Negotiation (structural scan + LLM semantic map)
# ══════════════════════════════════════════════════════════════════════════════

_DATE_FMTS = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"]
_CURRENCY_RE = re.compile(
    r"^\s*\$?[\d,]+(\.\d+)?\s*$|^\s*\$?[\d,]+[kK]\s*$", re.IGNORECASE
)
_BAND_RE = re.compile(
    r"^\s*\$?[\d,]+[kK]?\s*[-–]\s*\$?[\d,]+[kK]?\s*$", re.IGNORECASE
)
_TODAY = date.today()


def _parse_date(val: str) -> bool:
    for fmt in _DATE_FMTS:
        try:
            datetime.strptime(str(val).strip(), fmt)
            return True
        except ValueError:
            continue
    return False


def _infer_semantic_type(series: pd.Series) -> str:
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return "free_text"
    try:
        pd.to_numeric(non_null)
        return "numeric"
    except (ValueError, TypeError):
        pass
    if all(_parse_date(v) for v in non_null.head(50)):
        return "date"
    if non_null.map(lambda v: bool(_CURRENCY_RE.match(v))).all():
        return "currency_string"
    unique_non_null = non_null.unique()
    if len(unique_non_null) == 2:
        return "binary"
    if len(unique_non_null) <= 20:
        return "low_cardinality_categorical"
    has_comma = non_null.str.contains(",", na=False)
    if has_comma.any():
        multi = non_null[has_comma].map(lambda v: len(v.split(",")) > 1)
        if multi.mean() >= 0.3:
            return "multi_value_string"
    if non_null.map(lambda v: bool(_BAND_RE.match(v))).all():
        return "banded_numeric"
    return "free_text"


def _candidate_transform(sem_type: str, series: pd.Series) -> str | None:
    if sem_type == "date":
        return "date_to_age"
    if sem_type == "currency_string":
        return "currency_to_int"
    if sem_type == "banded_numeric":
        return "band_to_midpoint"
    if sem_type == "binary":
        non_null = series.dropna()
        try:
            pd.to_numeric(non_null)
        except (ValueError, TypeError):
            return "binary_encode"
        return None
    if sem_type == "numeric":
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if not numeric.empty and numeric.mean() > 24 and numeric.max() <= 240:
            return "months_to_years"
    return None


def structural_scan(df: pd.DataFrame) -> list[dict]:
    report = []
    id_keywords = {"id", "key", "code", "num", "no", "ref", "uuid"}
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        missing_pct = round(series.isna().mean(), 4)
        unique_count = int(series.nunique(dropna=True))
        sample_values = non_null.astype(str).head(3).tolist()
        sem_type = _infer_semantic_type(series)
        transform = _candidate_transform(sem_type, series)
        looks_like_id = unique_count == len(df) and any(kw in col.lower() for kw in id_keywords)
        report.append({
            "col_name": col,
            "pandas_dtype": str(series.dtype),
            "inferred_semantic_type": sem_type,
            "missing_pct": missing_pct,
            "sample_values": sample_values,
            "unique_count": unique_count,
            "looks_like_id": looks_like_id,
            "candidate_transform": transform,
        })
    return report


def _date_to_age(val: Any) -> int | float:
    s = str(val).strip()
    for fmt in _DATE_FMTS:
        try:
            d = datetime.strptime(s, fmt).date()
            return int((_TODAY - d).days / 365.25)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date: {val!r}")


def _currency_to_int(val: Any) -> int:
    s = str(val).strip().replace("$", "").replace(",", "").strip()
    if s.lower().endswith("k"):
        return int(float(s[:-1]) * 1000)
    return int(float(s))


def _months_to_years(val: Any) -> float:
    return round(float(val) / 12, 1)


def _s1_band_to_midpoint(val: Any) -> int:
    s = str(val).strip()
    cleaned = re.sub(r"[$,]", "", s)
    parts = re.split(r"[-–]", cleaned)
    if len(parts) != 2:
        raise ValueError(f"Cannot parse band: {val!r}")
    def parse_bound(b: str) -> float:
        b = b.strip()
        if b.lower().endswith("k"):
            return float(b[:-1]) * 1000
        return float(b)
    lo, hi = parse_bound(parts[0]), parse_bound(parts[1])
    return int((lo + hi) / 2)


def _binary_encode(val: Any, sorted_vals: list) -> int:
    return sorted_vals.index(str(val).strip())


_TRANSFORM_FNS = {
    "date_to_age": _date_to_age,
    "currency_to_int": _currency_to_int,
    "months_to_years": _months_to_years,
    "band_to_midpoint": _s1_band_to_midpoint,
}


def apply_transforms(df: pd.DataFrame, confirmed_mapping: dict) -> pd.DataFrame:
    result = df.copy()
    rename_map: dict[str, str] = {}
    transform_map: dict[str, str] = {}
    needed_source_cols: set[str] = set()

    for internal_name, spec in confirmed_mapping.items():
        if isinstance(spec, dict):
            source_col = spec["source_col"]
            transform = spec.get("transform")
        else:
            source_col = spec
            transform = None
        if source_col is None:
            continue
        rename_map[source_col] = internal_name
        needed_source_cols.add(source_col)
        if transform:
            transform_map[source_col] = transform

    for source_col, transform_name in transform_map.items():
        if source_col not in result.columns:
            logger.warning("Source column '%s' not found — skipping transform", source_col)
            continue
        if transform_name == "binary_encode":
            non_null_vals = result[source_col].dropna().astype(str).str.strip().unique()
            sorted_vals = sorted(non_null_vals)
            def _apply_binary(val, sv=sorted_vals):
                try:
                    return _binary_encode(val, sv)
                except Exception as exc:
                    logger.warning("binary_encode failed for value %r: %s", val, exc)
                    return np.nan
            result[source_col] = result[source_col].map(_apply_binary)
        elif transform_name in _TRANSFORM_FNS:
            fn = _TRANSFORM_FNS[transform_name]
            def _safe_apply(val, _fn=fn, _col=source_col, _tr=transform_name):
                if pd.isna(val):
                    return np.nan
                try:
                    return _fn(val)
                except Exception as exc:
                    logger.warning("Transform '%s' failed on '%s' value %r: %s", _tr, _col, val, exc)
                    return np.nan
            result[source_col] = result[source_col].map(_safe_apply)
        else:
            logger.warning("Unknown transform '%s' — skipping", transform_name)

    cols_to_rename = {sc: rn for sc, rn in rename_map.items() if sc in result.columns}
    result = result.rename(columns=cols_to_rename)
    keep_cols = [n for n in confirmed_mapping if n in result.columns]
    return result[keep_cols]



def _build_s1_prompt(df: pd.DataFrame, scan_report: list, cfg: dict) -> str:
    # Build candidate list from cfg["epsilon"]["join_features"] — never hardcoded
    join_features = cfg["epsilon"].get("join_features", [])
    epsilon_join_candidates = {
        jf["col"]: f"{jf['role']} join feature — {jf['type']} type, transform={jf.get('transform','direct')}"
        for jf in join_features
    }

    all_epsilon_cols: list[str] = [jf["col"] for jf in join_features]
    for group_cols in cfg["epsilon"].get("payload_columns", {}).values():
        all_epsilon_cols.extend(group_cols)

    sample_rows = cfg["schema_negotiation"]["sample_rows"]
    sample_data = df.head(sample_rows).to_dict(orient="records")

    field_descriptions: dict = cfg.get("schema_negotiation", {}).get("field_descriptions", {})

    prompt = f"""You are a data integration specialist. Map a CRM CSV schema to internal field names for a persona sampling pipeline.

## Internal fields and their semantics
{json.dumps(field_descriptions, indent=2)}

## Available Epsilon join feature columns (configured by user)
{json.dumps(epsilon_join_candidates, indent=2)}

## All available Epsilon payload columns
{json.dumps(all_epsilon_cols, indent=2)}

## CRM column scan report
{json.dumps(scan_report, indent=2)}

## Sample CRM rows ({sample_rows} rows)
{json.dumps(sample_data, indent=2)}

## Your task
1. Map each internal field to the best CRM column (or null if absent).
2. Choose the transform for each mapped column if needed.
Note: epsilon.join_features are already configured — do NOT suggest join_features in your response.

## Required output format
Return ONLY a JSON object — no markdown, no preamble, no explanation.

{{
  "crm_mappings": [
    {{
      "internal_field": "age",
      "source_column": "column_name_or_null",
      "transform": "transform_name_or_null",
      "confidence": 0.97,
      "reasoning": "one sentence"
    }}
  ],
  "unmapped_required_fields": [],
  "warnings": []
}}

Valid transform values: date_to_age, currency_to_int, months_to_years, band_to_midpoint, binary_encode, null
"""
    return prompt


def _call_llm(prompt: str, cfg: dict) -> str:
    provider = cfg["llm"]["provider"]
    model = cfg["llm"]["model"]
    max_tokens = cfg["llm"]["max_tokens"]
    temperature = cfg["llm"]["temperature"]

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set in environment")
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]
    elif provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment")
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    else:
        raise ValueError(f"Unsupported LLM provider: {provider!r}. Use 'anthropic' or 'openai'.")


def _parse_llm_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        inner = []
        for line in lines[1:]:
            if line.strip().startswith("```"):
                break
            inner.append(line)
        text = "\n".join(inner).strip()
    return json.loads(text)


def semantic_map(df: pd.DataFrame, scan_report: list, cfg: dict, config_path: Path) -> dict:
    required_fields = cfg["schema_negotiation"]["required_fields"]
    confidence_threshold = cfg["schema_negotiation"]["confidence_threshold"]
    output_dir = config_path.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    report_path = output_dir / "schema_negotiation_report.txt"

    print("  Calling LLM for schema negotiation...")
    prompt = _build_s1_prompt(df, scan_report, cfg)

    try:
        raw_text = _call_llm(prompt, cfg)
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM API call failed: {exc}") from exc

    try:
        llm_result = _parse_llm_response(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"LLM returned unparseable JSON: {exc}\n\nRaw response:\n{raw_text[:500]}"
        ) from exc

    unmapped_required = llm_result.get("unmapped_required_fields", [])
    missing_required = [f for f in required_fields if f in unmapped_required]
    if missing_required:
        raise ValueError(
            f"Required CRM fields could not be mapped: {missing_required}. "
            "Pipeline cannot proceed without these fields."
        )

    confirmed_mapping: dict[str, Any] = {}
    report_lines: list[str] = ["Schema Negotiation Report — Scenario 1", "=" * 40, ""]
    low_confidence_flags: list[str] = []

    for mapping in llm_result.get("crm_mappings", []):
        internal = mapping["internal_field"]
        source = mapping.get("source_column")
        transform = mapping.get("transform")
        confidence = mapping.get("confidence", 1.0)
        reasoning = mapping.get("reasoning", "")

        if source is None:
            report_lines.append(f"  {internal:<20} -> [not in CRM]  conf: {confidence:.2f}  | {reasoning}")
            continue

        if transform:
            confirmed_mapping[internal] = {"source_col": source, "transform": transform}
        else:
            confirmed_mapping[internal] = source

        flag = ""
        if confidence < confidence_threshold:
            flag = " [REVIEW NEEDED]"
            msg = f"Low confidence mapping: {internal} -> {source} (conf={confidence:.2f})"
            logger.warning(msg)
            low_confidence_flags.append(msg)
            print(f"  [REVIEW NEEDED] {internal} -> {source}  conf={confidence:.2f}")

        report_lines.append(
            f"  {internal:<20} -> {source:<30} transform={str(transform):<20} "
            f"conf: {confidence:.2f}{flag}  | {reasoning}"
        )

    if low_confidence_flags:
        report_lines += ["", "Low Confidence Flags:", ""] + [f"  - {f}" for f in low_confidence_flags]
    if llm_result.get("warnings"):
        report_lines += ["", "LLM Warnings:", ""] + [f"  - {w}" for w in llm_result["warnings"]]

    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"  Schema negotiation report written to {report_path}")

    # Find id column if not in mapping
    if "id" not in confirmed_mapping:
        for col_info in scan_report:
            if col_info.get("looks_like_id"):
                confirmed_mapping["id"] = col_info["col_name"]
                break

    # Write back to cfg["s1"]["crm_columns"] — do NOT touch epsilon.join_features
    update_config({"s1": {"crm_columns": confirmed_mapping}}, config_path)

    return confirmed_mapping


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 — CRM Profile
# ══════════════════════════════════════════════════════════════════════════════

def _dtype_class(series: pd.Series) -> str:
    try:
        pd.to_numeric(series.dropna())
        return "numeric"
    except (ValueError, TypeError):
        return "categorical"


def _compute_stats(series: pd.Series, dtype_class: str) -> dict:
    if dtype_class == "numeric":
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return {}
        return {
            "min": float(numeric.min()),
            "max": float(numeric.max()),
            "mean": round(float(numeric.mean()), 2),
            "p25": float(numeric.quantile(0.25)),
            "p75": float(numeric.quantile(0.75)),
        }
    else:
        top5 = series.dropna().value_counts().head(5)
        return {str(k): int(v) for k, v in top5.items()}


def _determine_action(col: str, missing_pct: float) -> str:
    if col == "digital_usage":
        return "epsilon_join"
    if col == "products":
        return "binarise"
    if missing_pct >= 0.8:
        return "drop"
    return "include"


def profile_crm(df: pd.DataFrame, cfg: dict) -> dict:
    required_fields: list[str] = cfg["schema_negotiation"]["required_fields"]
    profile: dict[str, dict] = {}
    rows = []

    for col in df.columns:
        if col == "id":
            continue
        series = df[col]
        missing_pct = round(series.isna().mean(), 4)
        dtype_class = _dtype_class(series)
        action = _determine_action(col, missing_pct)
        stats = _compute_stats(series, dtype_class)
        profile[col] = {"dtype": dtype_class, "missing_pct": missing_pct, "stats": stats, "action": action}
        rows.append((col, dtype_class, f"{missing_pct*100:.1f}%", action))

    errors: list[str] = []
    for field in required_fields:
        if field not in profile:
            errors.append(f"Required field '{field}' is absent from the DataFrame")
        elif profile[field]["action"] == "drop":
            errors.append(f"Required field '{field}' has too many missing values (action=drop)")
    if errors:
        raise ValueError("CRM profile validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

    print("\n  CRM Column Profile:")
    print(f"  {'Column':<20} {'Type':<14} {'Missing':<10} {'Action'}")
    print("  " + "-" * 60)
    for col, dtype_class, miss, action in rows:
        print(f"  {col:<20} {dtype_class:<14} {miss:<10} {action}")
    print()
    return profile


# ══════════════════════════════════════════════════════════════════════════════
# Step 3 — Epsilon Trim
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_crm(df: pd.DataFrame, profile: dict) -> pd.DataFrame:
    result = df.copy()
    keep = [col for col, info in profile.items() if info["action"] in ("include", "binarise", "epsilon_join")]
    keep_with_id = (["id"] if "id" in result.columns else []) + keep
    result = result[[c for c in keep_with_id if c in result.columns]]

    cols_to_drop = []
    new_cols: dict[str, pd.Series] = {}

    for col, info in profile.items():
        if col not in result.columns:
            continue
        action = info["action"]
        dtype_class = info["dtype"]

        if action == "include":
            if dtype_class == "numeric":
                numeric = pd.to_numeric(result[col], errors="coerce")
                result[col] = numeric.fillna(numeric.median())
            elif dtype_class == "categorical":
                unique_vals = sorted(result[col].dropna().astype(str).unique())
                mapping = {v: i for i, v in enumerate(unique_vals)}
                result[col] = result[col].astype(str).map(mapping)
                result[col] = pd.to_numeric(result[col], errors="coerce").fillna(-1)
        elif action == "binarise":
            all_products: set[str] = set()
            for val in result[col].dropna():
                for p in str(val).split(","):
                    p = p.strip()
                    if p:
                        all_products.add(p)
            for prod in sorted(all_products):
                col_name = "has_" + prod.lower().replace(" ", "_").replace("-", "_")
                new_cols[col_name] = result[col].apply(
                    lambda v, p=prod: (
                        1 if pd.notna(v) and p in [x.strip() for x in str(v).split(",")] else 0
                    )
                )
            cols_to_drop.append(col)
        elif action == "epsilon_join":
            cols_to_drop.append(col)

    for col_name, series in new_cols.items():
        result[col_name] = series

    if "id" in result.columns:
        cols_to_drop.append("id")
    result = result.drop(columns=[c for c in cols_to_drop if c in result.columns])
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Step 4 — Band Join
# ══════════════════════════════════════════════════════════════════════════════

def _parse_gender_scalar(v) -> str | None:
    """Normalize a single gender value to 'M' / 'F' / None."""
    try:
        f = float(v)
        if f == 1.0:
            return "M"
        if f == 2.0:
            return "F"
    except (ValueError, TypeError):
        pass
    vs = str(v).strip().lower() if v is not None else ""
    if vs in ("male", "m", "1"):
        return "M"
    if vs in ("female", "f", "2"):
        return "F"
    return None


def _prepare_epsilon_s1(epsilon_df: pd.DataFrame, join_features: list[dict]) -> pd.DataFrame:
    """Apply epsilon transforms to join-feature columns. Returns a copy."""
    eps = epsilon_df.copy()
    for jf in join_features:
        eps_col = jf["col"]
        transform = jf.get("transform", "direct")
        if transform == "band_to_midpoint" and eps_col in eps.columns:
            numeric = eps[eps_col].map(
                lambda v: bracket_midpoint(str(v)) if pd.notna(v) else None
            )
            med = numeric.median()
            n_fail = int(numeric.isna().sum())
            if n_fail:
                logger.warning(
                    "band_to_midpoint: %d values not parsed in '%s' — filled with median %.0f",
                    n_fail, eps_col, med,
                )
            eps[eps_col] = numeric.fillna(med)
        elif transform not in ("direct", "band_to_midpoint", None):
            logger.warning("Unsupported transform '%s' on column '%s' — skipping", transform, eps_col)
    return eps


def _build_mask_s1(
    crm_record: pd.Series,
    epsilon_df: pd.DataFrame,
    join_features: list[dict],
    widen_factor: float = 1.0,
) -> pd.Series:
    """Build boolean AND mask over epsilon_df for one CRM record using join_features config."""
    mask = pd.Series(True, index=epsilon_df.index)

    for jf in join_features:
        crm_col = jf["role"]   # internal CRM column name
        eps_col = jf["col"]    # Epsilon column name
        jf_type = jf.get("type", "numeric")
        tolerance = jf.get("tolerance", {})

        if eps_col not in epsilon_df.columns:
            logger.warning("Join feature Epsilon column '%s' not found — skipping", eps_col)
            continue

        crm_val = crm_record.get(crm_col) if hasattr(crm_record, "get") else None
        if crm_val is None:
            crm_val = crm_record[crm_col] if crm_col in crm_record.index else None
        if crm_val is None:
            logger.warning("CRM feature '%s' missing — skipping filter for this feature", crm_col)
            continue
        if not isinstance(crm_val, str) and pd.isna(crm_val):
            logger.warning("CRM feature '%s' is null — skipping filter", crm_col)
            continue

        eps_series = epsilon_df[eps_col]

        if jf_type == "nominal":
            # Normalize both sides for gender; direct match otherwise
            if jf.get("role") == "gender":
                eps_norm = eps_series.apply(_parse_gender_scalar)
                crm_norm = _parse_gender_scalar(crm_val)
                if crm_norm is not None:
                    mask &= eps_norm == crm_norm
            else:
                mask &= eps_series.astype(str) == str(crm_val)

        elif jf_type in ("numeric", "ordinal"):
            try:
                crm_numeric = float(crm_val)
            except (ValueError, TypeError):
                continue

            if "absolute" in tolerance:
                tol_val = float(tolerance["absolute"]) * widen_factor
                mask &= eps_series.between(crm_numeric - tol_val, crm_numeric + tol_val)
            elif "percentage" in tolerance:
                tol_frac = float(tolerance["percentage"]) * widen_factor
                mask &= eps_series.between(
                    crm_numeric * (1.0 - tol_frac), crm_numeric * (1.0 + tol_frac)
                )
            else:
                logger.warning("No tolerance spec (absolute/percentage) for feature '%s' — skipping", crm_col)
        else:
            logger.warning("Unknown join feature type '%s' — skipping", jf_type)

    return mask


def _band_join_single(
    crm_record: pd.Series,
    epsilon_df: pd.DataFrame,
    cfg: dict,
    rng: np.random.RandomState,
    crm_record_id: str = "?",
) -> tuple[pd.Series | None, int, bool, bool]:
    join_features: list[dict] = cfg["epsilon"]["join_features"]
    min_pool_size: int = int(cfg["band_join"].get("min_pool_size", 50))
    tolerance_widened = False

    mask = _build_mask_s1(crm_record, epsilon_df, join_features)
    pool = epsilon_df[mask]
    pool_size = len(pool)

    if pool_size == 0:
        logger.warning(
            "No Epsilon records found for CRM record %s. Widening tolerance by 20%%.",
            crm_record_id,
        )
        mask = _build_mask_s1(crm_record, epsilon_df, join_features, widen_factor=1.2)
        pool = epsilon_df[mask]
        pool_size = len(pool)

        if pool_size == 0:
            logger.error("Still no records after widening for CRM record %s — skipping.", crm_record_id)
            return None, 0, True, False

        tolerance_widened = True

    replacement_sampling = pool_size < min_pool_size
    if replacement_sampling:
        logger.warning(
            "Thin pool for CRM record %s: only %d Epsilon records matched.",
            crm_record_id, pool_size,
        )

    chosen_idx = rng.choice(pool.index, replace=replacement_sampling)
    return epsilon_df.loc[chosen_idx], pool_size, tolerance_widened, replacement_sampling


def band_join(crm_df: pd.DataFrame, epsilon_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    For each CRM record, filter Epsilon using configured band tolerances and draw one
    matching record. Iterates cfg["epsilon"]["join_features"] dynamically — no hardcoded cols.
    """
    join_features: list[dict] = cfg["epsilon"]["join_features"]
    payload_groups: dict[str, list] = cfg["epsilon"].get("payload_columns", {})
    random_state: int = int(cfg["sampling"]["random_state"])

    all_payload_cols: list[str] = [col for group_cols in payload_groups.values() for col in group_cols]
    payload_cols_present = [c for c in all_payload_cols if c in epsilon_df.columns]

    print(f"  Preparing Epsilon transforms ({len(epsilon_df):,} rows)...")
    epsilon_ready = _prepare_epsilon_s1(epsilon_df, join_features)

    rng = np.random.RandomState(random_state)
    result_rows: list[dict] = []
    skipped_count = 0
    thin_pool_count = 0
    widened_count = 0
    pool_sizes: list[int] = []

    print(f"  Running band join ({len(crm_df):,} CRM records)...")
    for i, (_, crm_row) in enumerate(crm_df.iterrows()):
        id_val = crm_row.get("id", None) if "id" in crm_row.index else None
        crm_record_id = str(id_val) if id_val is not None and not pd.isna(id_val) else f"C{i + 1:04d}"

        eps_record, pool_size, tolerance_widened, replacement_sampling = _band_join_single(
            crm_row, epsilon_ready, cfg, rng, crm_record_id
        )

        if eps_record is None:
            skipped_count += 1
            continue

        pool_sizes.append(pool_size)
        if tolerance_widened:
            widened_count += 1
        if replacement_sampling:
            thin_pool_count += 1

        row_data = crm_row.to_dict()
        for col in payload_cols_present:
            row_data[f"eps_{col}"] = eps_record[col] if col in eps_record.index else None

        row_data["eps_band_pool_size"] = pool_size
        row_data["eps_tolerance_widened"] = tolerance_widened
        row_data["eps_replacement_sampling"] = replacement_sampling

        result_rows.append(row_data)

    if skipped_count:
        logger.warning("Skipped %d CRM records — no Epsilon match found", skipped_count)

    result = pd.DataFrame(result_rows)
    result.attrs["band_join_stats"] = {
        "total_processed": len(result_rows),
        "skipped_records": skipped_count,
        "thin_pool_count": thin_pool_count,
        "widened_count": widened_count,
        "avg_pool_size": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
        "min_pool_size": int(np.min(pool_sizes)) if pool_sizes else 0,
        "max_pool_size": int(np.max(pool_sizes)) if pool_sizes else 0,
    }
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Step 5 — Emit Skeletons (records builder + write_skeletons)
# ══════════════════════════════════════════════════════════════════════════════

def _build_records_s1(enriched_df: pd.DataFrame, cfg: dict, schema_mode: str) -> list[dict]:
    crm_columns: dict = cfg["s1"]["crm_columns"]
    payload_groups: dict[str, list] = cfg["epsilon"].get("payload_columns", {})
    join_features: list[dict] = cfg["epsilon"].get("join_features", [])
    join_feature_roles = [jf["role"] for jf in join_features]

    records: list[dict] = []
    for _, row in enriched_df.iterrows():
        # Build demographic
        demographic: dict = {}
        for internal_name in crm_columns:
            if internal_name in ("id", "digital_usage"):
                continue
            if internal_name not in row.index:
                continue
            val = row[internal_name]
            if pd.isna(val):
                continue
            if internal_name == "products":
                products_list = [p.strip() for p in str(val).split(",") if p.strip()]
                if products_list:
                    demographic["products"] = products_list
            elif internal_name == "income":
                try:
                    demographic["income"] = int(float(val))
                except (ValueError, TypeError):
                    demographic["income"] = val
            elif internal_name == "age":
                try:
                    demographic["age"] = int(float(val))
                except (ValueError, TypeError):
                    demographic["age"] = val
            elif internal_name == "tenure":
                try:
                    demographic["tenure_yr"] = round(float(val), 1)
                except (ValueError, TypeError):
                    demographic["tenure_yr"] = val
            else:
                demographic[internal_name] = val

        # Build epsilon_raw from eps_ prefixed columns
        epsilon_raw: dict = {}
        for group_name, group_cols in payload_groups.items():
            group_data: dict = {}
            for col in group_cols:
                eps_key = f"eps_{col}"
                if eps_key not in row.index:
                    continue
                val = row[eps_key]
                if pd.isna(val):
                    continue
                try:
                    float_val = float(val)
                    int_val = int(float_val)
                    group_data[col] = int_val if float_val == int_val else float_val
                except (ValueError, TypeError):
                    group_data[col] = val
            if group_data:
                epsilon_raw[group_name] = group_data

        provenance = {
            "demographic_source": "first_party_crm",
            "epsilon_source": "third_party_epsilon",
            "join_method": "band_filter",
            "join_features": join_feature_roles,
            "schema_mode": schema_mode,
            "ipf_weight": None,
            "band_pool_size": int(row["eps_band_pool_size"])
                if "eps_band_pool_size" in row.index and not pd.isna(row.get("eps_band_pool_size"))
                else None,
            "replacement_sampling": bool(row["eps_replacement_sampling"])
                if "eps_replacement_sampling" in row.index
                else False,
            "income_jitter_applied": False,
        }

        records.append({
            "segment_id": "crm_record",
            "provenance": provenance,
            "demographic": demographic,
            "epsilon_raw": epsilon_raw,
        })
    return records


# ══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def run(cfg: dict, config_path: Path, args: argparse.Namespace, output_dir: Path) -> None:
    """Execute the full Scenario 1 pipeline. Called by main.py router."""
    log = get_logger("S1")

    print(f"\nLoading CRM:     {args.crm}")
    crm_raw = pd.read_csv(args.crm)
    print(f"  Shape: {crm_raw.shape[0]} rows x {crm_raw.shape[1]} columns")

    print(f"\nLoading Epsilon: {args.epsilon}")
    epsilon_raw = load_epsilon_dataframe(args.epsilon, args.epsilon_snowflake_table)
    print(f"  Shape: {epsilon_raw.shape[0]} rows x {epsilon_raw.shape[1]} columns")

    schema_mode = "config_confirmed"

    # Step 1 — Schema negotiation
    if not getattr(args, "skip_schema_negotiation", False):
        log.stage(1, TOTAL_STEPS, "Schema negotiation")
        scan_report = structural_scan(crm_raw)
        print(f"  Scanned {len(scan_report)} columns")
        confirmed_mapping = semantic_map(crm_raw, scan_report, cfg, config_path)
        cfg = load_config(config_path)
        print("  Schema confirmed and written to config.yaml.")
        print("  Re-run with --skip-schema-negotiation for future runs with this client.")
        schema_mode = "llm_mapped"
    else:
        log.info("Schema negotiation skipped — using cached config")
        confirmed_mapping = cfg["s1"].get("crm_columns", {})

    # Apply transforms
    crm_transformed = apply_transforms(crm_raw, confirmed_mapping)
    crm_for_skeleton = crm_transformed.copy()
    print(f"  Columns after transform: {list(crm_transformed.columns)}")

    # Step 2 — CRM profile
    log.stage(2, TOTAL_STEPS, "CRM profile")
    column_profile = profile_crm(crm_transformed, cfg)

    # Step 3 — Epsilon trim
    log.stage(3, TOTAL_STEPS, "Epsilon trim")
    epsilon_trimmed = load_for_scenario1(epsilon_raw, cfg, crm_transformed)
    log.info(
        f"Epsilon panel: {len(epsilon_raw):,} rows loaded, trimmed to {len(epsilon_trimmed):,} matching CRM demographic range"
    )

    # Preprocess CRM (for potential KNN / future use — kept from original)
    crm_preprocessed = preprocess_crm(crm_transformed, column_profile)
    print(f"  Preprocessed shape: {crm_preprocessed.shape}")

    # Step 4 — Band join
    log.stage(4, TOTAL_STEPS, "Band join")
    enriched_df = band_join(crm_for_skeleton, epsilon_trimmed, cfg)
    print(f"  Enriched shape: {enriched_df.shape}")

    # Step 5 — Emit skeletons
    log.stage(5, TOTAL_STEPS, "Emit skeletons")
    records = _build_records_s1(enriched_df, cfg, schema_mode)
    jsonl_path, csv_path = write_skeletons(records, "S1", output_dir, cfg)

    log.success(f"{len(records)} skeletons written → {jsonl_path}")
    print(f"\nPipeline complete. Skeletons written to {output_dir}")

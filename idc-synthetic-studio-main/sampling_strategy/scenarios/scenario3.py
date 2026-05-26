"""
scenarios/scenario3.py — Scenario 3 pipeline (port of scenario3/).

Port of scenario3/pipeline.py + all steps, rewritten to use shared modules.
LLM results are written to cfg["s3"]["hard_filters"] and cfg["s3"]["soft_targets"].

Public API:
  run(cfg, config_path, args, output_dir) -> None
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from shared.epsilon_source import load_epsilon_dataframe
import requests

logger = logging.getLogger(__name__)


# ── Step 1 — Schema Negotiation: Part A — Query + Dictionary Scan ─────────────

_SIGNAL_KEYWORDS: dict[str, list[str]] = {
    "age": ["young", "old", "senior", "junior", "age", "years", "year",
            "millennial", "boomer", "gen-x", "genx", "generation",
            "25", "30", "35", "40", "45", "50", "55", "60", "65"],
    "income": ["income", "salary", "earning", "earn", "wage", "pay",
               "$50k", "$75k", "$100k", "$120k", "$150k", "$200k",
               "50k", "75k", "100k", "120k", "150k", "200k",
               "affluent", "wealth", "rich", "financial"],
    "digital": ["digital", "online", "mobile", "app", "internet", "web",
                "smartphone", "phone", "tablet", "tech", "technology",
                "social media", "facebook", "instagram", "twitter"],
    "financial_product": ["savings", "saving", "investment", "invest",
                           "mortgage", "loan", "credit", "401k", "wealth",
                           "retirement", "banking", "bank", "fund",
                           "insurance", "brokerage", "broker", "ira"],
    "demographic": ["gender", "male", "female", "man", "woman", "married",
                     "single", "divorced", "family", "household", "children",
                     "kids", "parent"],
    "geographic": ["urban", "rural", "suburban", "city", "metro",
                    "town", "village", "region", "zip", "state"],
    "lifestyle": ["professional", "executive", "manager", "retired",
                   "student", "blue-collar", "white-collar", "entrepreneur",
                   "freelance", "employed", "career"],
}

_MIN_MATCH_SCORE = 0.3


def _tokenise_query(query: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9$]+", query.lower()) if t]


def _extract_concepts(query: str) -> dict[str, list[str]]:
    tokens = set(_tokenise_query(query))
    concepts: dict[str, list[str]] = {}
    for concept, keywords in _SIGNAL_KEYWORDS.items():
        hits = [kw for kw in keywords if kw in tokens or any(kw in tok for tok in tokens)]
        if hits:
            concepts[concept] = hits
    return concepts


def _score_column(desc: str, concept_keywords: list[str]) -> float:
    desc_lower = desc.lower()
    hits = sum(1 for kw in concept_keywords if kw in desc_lower)
    return round(hits / max(len(concept_keywords), 1), 4)


def run_scan(cfg: dict, dictionary: dict, output_dir: Path) -> list[dict]:
    query_raw: str = cfg.get("query", {}).get("raw", "")
    if not query_raw:
        logger.warning("Step 0a: query.raw is empty in config.yaml")

    concepts = _extract_concepts(query_raw)
    if not concepts:
        logger.warning("Step 0a: No concept signals detected in query: %r", query_raw)

    scan_report: list[dict] = []
    for concept, matched_tokens in concepts.items():
        candidates: list[dict] = []
        for col_name, col_info in dictionary.items():
            desc = col_info.get("description", "")
            score = _score_column(desc, matched_tokens)
            if score > 0:
                candidates.append({"epsilon_col": col_name, "description": desc, "match_score": score})
        candidates.sort(key=lambda x: x["match_score"], reverse=True)
        top_candidates = candidates[:10]
        unmapped = not any(c["match_score"] >= _MIN_MATCH_SCORE for c in candidates)
        scan_report.append({
            "concept": concept,
            "matched_query_tokens": matched_tokens,
            "candidate_columns": top_candidates,
            "unmapped": unmapped,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "schema_negotiation_report.txt"
    lines: list[str] = [
        "Scenario 3 — Schema Negotiation Report", "=" * 60, "",
        f"Query: {query_raw}", "",
        "Step 0a — Query Scan", "-" * 60,
        f"{'Concept':<22} {'Top Candidate Column':<35} {'Score':>6}  {'Mapped?'}",
        "-" * 80,
    ]
    for entry in scan_report:
        concept = entry["concept"]
        candidates = entry["candidate_columns"]
        if candidates and not entry["unmapped"]:
            top = candidates[0]
            col = top["epsilon_col"][:34]
            score = f"{top['match_score']:.2f}"
            mapped = "Yes"
        else:
            col = "(none above threshold)"
            score = "—"
            mapped = "No"
        lines.append(f"{concept:<22} {col:<35} {score:>6}  {mapped}")
    lines += ["", ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return scan_report


# ── Step 1 — Schema Negotiation: Part B — LLM Constraint Extraction ───────────

def _build_dict_excerpt(scan_report: list[dict], dictionary: dict) -> dict:
    excerpt: dict = {}
    for entry in scan_report:
        for cand in entry["candidate_columns"][:5]:
            col = cand["epsilon_col"]
            if col in dictionary and col not in excerpt:
                col_info = dictionary[col]
                vc = col_info.get("value_codes", {})
                excerpt[col] = {
                    "description": col_info["description"],
                    "data_type": col_info["data_type"],
                    "value_codes_sample": dict(list(vc.items())[:20]),
                }
    return excerpt


def _build_s3_prompt(query_raw: str, scan_report: list[dict], dict_excerpt: dict) -> str:
    scan_summary = []
    for entry in scan_report:
        scan_summary.append({
            "concept": entry["concept"],
            "matched_tokens": entry["matched_query_tokens"],
            "top_candidates": [
                {"col": c["epsilon_col"], "desc": c["description"], "score": c["match_score"]}
                for c in entry["candidate_columns"][:5]
            ],
            "unmapped": entry["unmapped"],
        })

    return f"""You are a data integration specialist for a demographic sampling pipeline.

## User Query
"{query_raw}"

## Step 0a Scan Results
{json.dumps(scan_summary, indent=2)}

## Relevant Epsilon Column Dictionary Excerpts
{json.dumps(dict_excerpt, indent=2)}

## Your Task
Extract structured constraints from the user query. Return ONLY a JSON object:

{{
  "hard_filters": {{
    "<internal_name>": {{
      "epsilon_col": "<EPSILON_COLUMN_NAME>",
      "type": "range|exact|lower_bound|upper_bound",
      "lower": <number or null>,
      "upper": <number or null>,
      "value": "<string or null>",
      "confidence": <0.0-1.0>
    }}
  }},
  "soft_targets": {{
    "age_mean": <number or null>,
    "income_mean": <number or null>
  }},
  "payload_columns": {{
    "digital_behaviour": ["MT_MOBILE_BANKING_USERS"],
    "financial_behaviour": [],
    "lifestyle": [],
    "wealth_signals": [],
    "propensity_scores": []
  }},
  "query_narrative": "<free text summary of target audience>",
  "unmapped_concepts": []
}}

Rules:
- hard_filters must only reference Epsilon columns that exist in the dictionary excerpt
- For income use ADV_TGT_INCOME_30 as epsilon_col, lower/upper as NUMERIC midpoint values
- For age use INDIVIDUAL_EXACT_AGE as epsilon_col, lower/upper as numeric ages
- Set confidence 1.0=certain, 0.5=uncertain
"""


def _call_llm(prompt: str, cfg: dict) -> str:
    provider = cfg["llm"]["provider"]
    model = cfg["llm"]["model"]
    max_tokens = int(cfg["llm"].get("max_tokens", 2048))
    temperature = float(cfg["llm"].get("temperature", 0.2))
    if provider == "anthropic":
        api_key = __import__("os").environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set in environment")
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": model, "max_tokens": max_tokens, "temperature": temperature,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=90,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]
    elif provider == "openai":
        api_key = __import__("os").environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment")
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "max_tokens": max_tokens, "temperature": temperature,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=90,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    else:
        raise ValueError(f"Unsupported LLM provider: {provider!r}. Use 'anthropic' or 'openai'.")


def _parse_llm_json(text: str) -> dict:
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


def run_negotiate(
    cfg: dict,
    scan_report: list[dict],
    dictionary: dict,
    config_path: Path,
    output_dir: Path,
) -> dict:
    from shared.config_loader import update_config

    query_raw: str = cfg.get("query", {}).get("raw", "")
    confidence_threshold: float = cfg.get("schema_negotiation", {}).get("confidence_threshold", 0.85)

    print("  Building dictionary excerpt for prompt...")
    dict_excerpt = _build_dict_excerpt(scan_report, dictionary)
    print(f"  Dictionary excerpt: {len(dict_excerpt)} columns")

    prompt = _build_s3_prompt(query_raw, scan_report, dict_excerpt)
    print("  Calling LLM for constraint extraction...")

    try:
        raw_text = _call_llm(prompt, cfg)
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM API call failed: {exc}") from exc

    try:
        result = _parse_llm_json(raw_text)
    except Exception as exc:
        raise RuntimeError(
            f"LLM returned unparseable JSON: {exc}\n\nRaw response (first 500 chars):\n{raw_text[:500]}"
        ) from exc

    for name, flt in result.get("hard_filters", {}).items():
        conf = flt.get("confidence", 1.0)
        if conf < confidence_threshold:
            msg = (f"  [REVIEW NEEDED] hard_filter '{name}' ({flt.get('epsilon_col')}) "
                   f"— confidence {conf:.2f} below threshold {confidence_threshold}")
            print(msg)
            logger.warning(msg)

    # Write to s3 namespace (not root)
    updates = {
        "s3": {
            "hard_filters": result.get("hard_filters", {}),
            "soft_targets": result.get("soft_targets", {}),
        },
        "epsilon": {
            "payload_columns": result.get("payload_columns", {}),
        },
        "query": {
            "raw": query_raw,
            "query_narrative": result.get("query_narrative", ""),
            "unmapped_concepts": result.get("unmapped_concepts", []),
        },
    }
    update_config(updates, config_path)
    print(f"  Config updated: {config_path}")

    # Append to report
    report_path = output_dir / "schema_negotiation_report.txt"
    lines: list[str] = ["Step 0b — LLM Extraction", "-" * 60]
    for name, flt in result.get("hard_filters", {}).items():
        col = flt.get("epsilon_col", "?")
        ftype = flt.get("type", "?")
        lo = flt.get("lower")
        hi = flt.get("upper")
        conf = flt.get("confidence", 1.0)
        flag = "  [REVIEW NEEDED]" if conf < confidence_threshold else ""
        bound_str = f"lower={lo}, upper={hi}" if ftype in ("range", "lower_bound", "upper_bound") else f"value={flt.get('value')}"
        lines.append(f"Hard filter : {name} → {col}\n              [type: {ftype}, {bound_str}, confidence: {conf:.2f}]{flag}")
    soft = result.get("soft_targets", {})
    if soft.get("age_mean") is not None:
        lines.append(f"Soft target : age_mean = {soft['age_mean']}")
    if soft.get("income_mean") is not None:
        lines.append(f"Soft target : income_mean = {soft['income_mean']}")
    unmapped = result.get("unmapped_concepts", [])
    if unmapped:
        lines.append(f"Unmapped concepts : {', '.join(unmapped)}")
    narrative = result.get("query_narrative", "")
    if narrative:
        lines.append(f'Query narrative   : "{narrative}"')
    lines.append("")
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    report_path.write_text(existing + "\n".join(lines) + "\n", encoding="utf-8")

    return result


# ── Step 2 — Band Filter ──────────────────────────────────────────────────────

def _widen_bounds(flt: dict, multiplier: float) -> tuple[float | None, float | None]:
    ftype = flt.get("type")
    if ftype == "exact":
        return None, None
    lo = flt.get("lower")
    hi = flt.get("upper")
    if ftype == "range" and lo is not None and hi is not None:
        midpoint = (lo + hi) / 2.0
        half_range = (hi - lo) / 2.0
        return midpoint - half_range * multiplier, midpoint + half_range * multiplier
    if ftype == "lower_bound" and lo is not None:
        return lo - lo * (multiplier - 1.0) / 2.0, None
    if ftype == "upper_bound" and hi is not None:
        return None, hi + hi * (multiplier - 1.0) / 2.0
    return lo, hi


def _apply_income_numeric_s3(epsilon_df: pd.DataFrame, income_col: str, open_bracket_cap: float) -> pd.DataFrame:
    from shared.bracket_parser import bracket_midpoint
    if income_col not in epsilon_df.columns:
        logger.warning("Step 1: income column '%s' not found in Epsilon — income filter skipped", income_col)
        return epsilon_df

    def _to_numeric(val):
        if pd.isna(val) or str(val).strip() == "":
            return np.nan
        return bracket_midpoint(str(val), open_bracket_cap)

    epsilon_df = epsilon_df.copy()
    epsilon_df["income_numeric"] = epsilon_df[income_col].apply(_to_numeric)
    return epsilon_df


def _find_income_col_s3(hard_filters: dict) -> str | None:
    for flt in hard_filters.values():
        col = flt.get("epsilon_col", "")
        if "INCOME" in col.upper() or "ADV_TGT" in col.upper():
            return col
    return None


def _find_age_col_s3(pool_df: pd.DataFrame, cfg: dict) -> str | None:
    age_jf = next(
        (jf for jf in cfg.get("epsilon", {}).get("join_features", []) if jf.get("role") == "age"), None
    )
    if age_jf:
        return age_jf["col"] if age_jf["col"] in pool_df.columns else None
    logger.warning("_find_age_col_s3: no 'age' role found in join_features")
    return None


def _jf_fallback_filter(epsilon_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Fallback demographic filter using join_features + soft_targets when hard_filters yield nothing."""
    join_features: list[dict] = cfg.get("epsilon", {}).get("join_features", [])
    soft_targets: dict = cfg.get("s3", {}).get("soft_targets") or cfg.get("soft_targets", {})
    multiplier: float = cfg.get("band_join", {}).get("soft_constraint_multiplier", 1.5)
    open_bracket_cap: float = float(
        cfg.get("band_join", {}).get("income_jitter", {}).get("open_bracket_cap", 50_000)
    )

    result = epsilon_df.copy()
    for jf in join_features:
        if jf.get("type") != "numeric":
            continue
        eps_col = jf["col"]
        role = jf["role"]
        transform = jf.get("transform", "direct")
        tolerance = jf.get("tolerance", {})

        if eps_col not in result.columns:
            continue

        if transform == "band_to_midpoint":
            from shared.bracket_parser import bracket_midpoint as _bm
            eps_numeric = result[eps_col].map(
                lambda v: _bm(str(v), open_bracket_cap) if pd.notna(v) else np.nan
            )
        else:
            eps_numeric = pd.to_numeric(result[eps_col], errors="coerce")

        if eps_numeric.isna().all():
            continue

        mean_key = f"{role}_mean"
        center = soft_targets.get(mean_key)
        if center is None:
            continue

        if "absolute" in tolerance:
            tol = float(tolerance["absolute"]) * multiplier
            lo, hi = float(center) - tol, float(center) + tol
        elif "percentage" in tolerance:
            tol = float(tolerance["percentage"]) * multiplier
            lo = float(center) * (1.0 - tol)
            hi = float(center) * (1.0 + tol)
        else:
            continue

        before = len(result)
        candidate = result[eps_numeric.between(lo, hi)].reset_index(drop=True)
        if candidate.empty:
            logger.warning(
                "JF fallback: filter on '%s' [%.0f-%.0f] would empty pool — skipping", eps_col, lo, hi
            )
            continue
        result = candidate
        logger.info("JF fallback filtered '%s' [%.0f-%.0f]: %d -> %d rows", eps_col, lo, hi, before, len(result))

    return result


def run_band_filter(epsilon_df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    hard_filters: dict = cfg.get("s3", {}).get("hard_filters") or cfg.get("hard_filters", {})
    band_cfg: dict = cfg.get("band_join", {})
    multiplier: float = band_cfg.get("soft_constraint_multiplier", 1.5)
    min_pool_size: int = band_cfg.get("min_pool_size", 50)
    jitter_cfg = band_cfg.get("income_jitter", {})
    open_bracket_cap: float = float(jitter_cfg.get("open_bracket_cap", 50_000))
    confidence_threshold: float = cfg.get("schema_negotiation", {}).get("confidence_threshold", 0.85)

    if not hard_filters:
        logger.warning("Step 1: hard_filters is empty — no filters applied")

    # Split filters by confidence — only high-confidence ones restrict the pool
    high_conf_filters: dict = {}
    for filter_name, flt in hard_filters.items():
        conf = flt.get("confidence", 1.0)
        if conf < confidence_threshold:
            col = flt.get("epsilon_col", "?")
            msg = f"[S3] Skipping low-confidence filter: {filter_name} ({col}) — confidence {conf:.2f}"
            print(f"  {msg}")
            logger.warning(msg)
        else:
            high_conf_filters[filter_name] = flt

    income_col = _find_income_col_s3(hard_filters)
    if income_col:
        epsilon_df = _apply_income_numeric_s3(epsilon_df, income_col, open_bracket_cap)
    elif "income_numeric" not in epsilon_df.columns:
        income_jf = next(
            (jf for jf in cfg.get("epsilon", {}).get("join_features", []) if jf.get("role") == "income"), None
        )
        if income_jf and income_jf["col"] in epsilon_df.columns:
            epsilon_df = _apply_income_numeric_s3(epsilon_df, income_jf["col"], open_bracket_cap)
        elif not income_jf:
            logger.warning("run_band_filter: no income role found in join_features — income_numeric column not added")

    mask = pd.Series(True, index=epsilon_df.index)
    original_bounds: dict = {}
    widened_bounds: dict = {}

    for filter_name, flt in high_conf_filters.items():
        epsilon_col = flt.get("epsilon_col")
        ftype = flt.get("type")
        if not epsilon_col:
            logger.warning("Step 1: filter '%s' has no epsilon_col — skipped", filter_name)
            continue

        is_income_filter = (epsilon_col == income_col) and income_col is not None
        filter_col = "income_numeric" if is_income_filter else epsilon_col

        if filter_col not in epsilon_df.columns:
            logger.warning("Step 1: column '%s' not found in Epsilon — filter '%s' skipped", filter_col, filter_name)
            continue

        lo_orig = flt.get("lower")
        hi_orig = flt.get("upper")
        original_bounds[filter_name] = {"lower": lo_orig, "upper": hi_orig}

        if ftype == "exact":
            val = flt.get("value")
            mask &= epsilon_df[filter_col] == val
            widened_bounds[filter_name] = {"lower": None, "upper": None, "value": val}
            continue

        new_lo, new_hi = _widen_bounds(flt, multiplier)
        widened_bounds[filter_name] = {"lower": new_lo, "upper": new_hi}

        series = pd.to_numeric(epsilon_df[filter_col], errors="coerce")
        if ftype == "range":
            if new_lo is not None and new_hi is not None:
                mask &= series.between(new_lo, new_hi)
        elif ftype == "lower_bound":
            if new_lo is not None:
                mask &= series >= new_lo
        elif ftype == "upper_bound":
            if new_hi is not None:
                mask &= series <= new_hi

    pool_df = epsilon_df[mask].copy()

    # Fallback: if no high-confidence filters or pool is empty, use join_features demographic filter
    if not high_conf_filters or len(pool_df) == 0:
        msg = "[S3] Fallback: using join_features for demographic filtering"
        print(f"  {msg}")
        logger.warning(msg)
        pool_df = _jf_fallback_filter(epsilon_df, cfg)
        original_bounds = {}
        widened_bounds = {}

    # Drop records with missing age if age_mean soft target is active
    age_col = _find_age_col_s3(pool_df, cfg)
    soft_targets: dict = cfg.get("s3", {}).get("soft_targets") or cfg.get("soft_targets", {})
    if soft_targets.get("age_mean") is not None and age_col:
        before = len(pool_df)
        age_mask = pd.to_numeric(pool_df[age_col], errors="coerce").notna()
        pool_df = pool_df[age_mask].copy()
        dropped = before - len(pool_df)
        if dropped > 0:
            logger.info("Step 1: dropped %d records with missing %s", dropped, age_col)

    pool_size = len(pool_df)
    thin_pool_warning = False
    replacement_sampling = False

    if pool_size == 0:
        raise RuntimeError(
            "No Epsilon records matched the extracted filters. "
            "Widen the query in config.yaml or check the Epsilon file covers this demographic."
        )
    elif 0 < pool_size < min_pool_size:
        replacement_sampling = True
        thin_pool_warning = True
        logger.warning("Thin pool: only %d Epsilon records matched.", pool_size)
        print(f"  WARNING: Thin pool — only {pool_size} Epsilon records matched. Sampling with replacement.")
    else:
        print(f"  Pool size: {pool_size} records")

    filter_meta = {
        "original_bounds": original_bounds,
        "widened_bounds": widened_bounds,
        "pool_size": pool_size,
        "replacement_sampling": replacement_sampling,
        "thin_pool_warning": thin_pool_warning,
        "income_col": income_col,
    }
    return pool_df, filter_meta


# ── Step 3 — IPF Reweighting ──────────────────────────────────────────────────

def _scale_to_mean_s3(weights: np.ndarray, values: np.ndarray, target: float, n_binary_search: int = 60) -> np.ndarray:
    valid = np.isfinite(values) & (weights > 0)
    if valid.sum() < 2:
        return weights
    v = values[valid]
    w = weights[valid]
    v_min, v_max = v.min(), v.max()
    v_range = v_max - v_min
    if v_range < 1e-8:
        return weights
    v_norm = (v - v_min) / v_range
    t_norm = (target - v_min) / v_range
    if abs(np.average(v_norm, weights=w) - t_norm) < 1e-8:
        return weights
    lo, hi = -10.0, 10.0
    for _ in range(n_binary_search):
        mid = (lo + hi) / 2.0
        tilt = np.exp(mid * v_norm)
        new_w = w * tilt
        wm = np.sum(new_w * v_norm) / np.sum(new_w)
        if wm < t_norm:
            lo = mid
        else:
            hi = mid
    lam = (lo + hi) / 2.0
    result = weights.copy()
    full_v_norm = np.where(valid, (values - v_min) / v_range, 0.0)
    tilt_full = np.where(valid, np.exp(lam * full_v_norm), 1.0)
    return result * tilt_full


def run_ipf_s3(pool_df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    ipf_cfg: dict = cfg.get("ipf", {})
    max_iterations: int = int(ipf_cfg.get("max_iterations", 100))
    convergence_threshold: float = float(ipf_cfg.get("convergence_threshold", 0.001))
    max_weight_ratio: float = float(ipf_cfg.get("max_weight_ratio", 10.0))
    thin_warn_pct: float = float(ipf_cfg.get("thin_data_warning_threshold", 0.05))

    soft_targets: dict = cfg.get("s3", {}).get("soft_targets") or cfg.get("soft_targets", {})
    age_mean_target = soft_targets.get("age_mean")
    income_mean_target = soft_targets.get("income_mean")

    age_col = _find_age_col_s3(pool_df, cfg)
    income_col = "income_numeric" if "income_numeric" in pool_df.columns else None

    weights = np.ones(len(pool_df), dtype=float)
    targets_skipped: list[str] = []
    converged = False
    iterations = 0

    active_targets: list[tuple[str, str | None, float]] = []
    if age_mean_target is not None:
        if age_col and age_col in pool_df.columns:
            active_targets.append(("age_mean", age_col, float(age_mean_target)))
        else:
            logger.warning("IPF: age column not found — skipping age_mean target")
            targets_skipped.append("age_mean")
    else:
        targets_skipped.append("age_mean")

    if income_mean_target is not None:
        if income_col and income_col in pool_df.columns:
            active_targets.append(("income_mean", income_col, float(income_mean_target)))
        else:
            logger.warning("IPF: income_numeric column not found — skipping income_mean target")
            targets_skipped.append("income_mean")
    else:
        targets_skipped.append("income_mean")

    if not active_targets:
        weighted_df = pool_df.copy()
        weighted_df["ipf_weight"] = 1.0
        return weighted_df, {
            "iterations": 0, "converged": True,
            "weight_min": 1.0, "weight_max": 1.0,
            "weight_concentration_warning": False,
            "targets_skipped": targets_skipped,
        }

    for iteration in range(max_iterations):
        prev_weights = weights.copy()
        for _target_name, col, target_val in active_targets:
            values = pd.to_numeric(pool_df[col], errors="coerce").values.astype(float)
            weights = _scale_to_mean_s3(weights, values, target_val)
            mean_w = weights.mean()
            if mean_w > 1e-12:
                cap = max_weight_ratio * mean_w
                weights = np.minimum(weights, cap)
                weights = weights / weights.mean()
        max_change = np.max(np.abs(weights - prev_weights))
        iterations = iteration + 1
        if max_change < convergence_threshold:
            converged = True
            break

    if not converged:
        logger.warning("IPF did not converge after %d iterations", max_iterations)

    n_top = max(1, int(len(weights) * thin_warn_pct))
    sorted_w = np.sort(weights)[::-1]
    top_share = sorted_w[:n_top].sum() / weights.sum() if weights.sum() > 0 else 0.0
    weight_concentration_warning = top_share > 0.5

    weighted_df = pool_df.copy()
    weighted_df["ipf_weight"] = weights
    return weighted_df, {
        "iterations": iterations,
        "converged": converged,
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "weight_concentration_warning": weight_concentration_warning,
        "targets_skipped": targets_skipped,
    }


# ── Step 4 — Sample + Diversity Check: Part A — Income Jitter + Sampling ─────

def _apply_income_jitter_s3(pool_df: pd.DataFrame, income_col: str | None, jitter_cfg: dict, rng: np.random.Generator) -> pd.Series:
    from shared.bracket_parser import parse_bracket, bracket_midpoint
    enabled: bool = jitter_cfg.get("enabled", True)
    rounding: int = int(jitter_cfg.get("rounding", 1000))
    open_bracket_cap: float = float(jitter_cfg.get("open_bracket_cap", 50_000))

    if not income_col or income_col not in pool_df.columns:
        logger.warning("Step 3: income column '%s' not found — income set to NaN", income_col)
        return pd.Series(np.nan, index=pool_df.index)

    incomes: list[float] = []
    for val in pool_df[income_col]:
        s = str(val) if pd.notna(val) else ""
        if not s or s == "nan":
            incomes.append(np.nan)
            continue
        try:
            lo, hi = parse_bracket(s, open_bracket_cap)
        except Exception:
            lo = hi = bracket_midpoint(s, open_bracket_cap)
        if enabled:
            raw = rng.uniform(lo, hi)
            rounded = round(raw / rounding) * rounding
            rounded = max(lo, min(hi, float(rounded)))
            incomes.append(rounded)
        else:
            incomes.append((lo + hi) / 2.0)

    return pd.Series(incomes, index=pool_df.index, name="income_jittered")


def _find_income_bracket_col_s3(df: pd.DataFrame, cfg: dict) -> str | None:
    hard_filters: dict = cfg.get("s3", {}).get("hard_filters") or cfg.get("hard_filters", {})
    for flt in hard_filters.values():
        col = flt.get("epsilon_col", "")
        if "INCOME" in col.upper() and col in df.columns:
            return col
    income_jf = next(
        (jf for jf in cfg.get("epsilon", {}).get("join_features", []) if jf.get("role") == "income"), None
    )
    if income_jf:
        return income_jf["col"] if income_jf["col"] in df.columns else None
    logger.warning("_find_income_bracket_col_s3: no 'income' role found in join_features")
    return None


def _find_age_col_sampler(df: pd.DataFrame, cfg: dict) -> str | None:
    hard_filters: dict = cfg.get("s3", {}).get("hard_filters") or cfg.get("hard_filters", {})
    for flt in hard_filters.values():
        col = flt.get("epsilon_col", "")
        if "AGE" in col.upper() and col in df.columns:
            return col
    age_jf = next(
        (jf for jf in cfg.get("epsilon", {}).get("join_features", []) if jf.get("role") == "age"), None
    )
    if age_jf:
        return age_jf["col"] if age_jf["col"] in df.columns else None
    logger.warning("_find_age_col_sampler: no 'age' role found in join_features")
    return None


def _find_gender_col(df: pd.DataFrame) -> str | None:
    for candidate in ("GENDER", "gender", "GENDER_CODE"):
        if candidate in df.columns:
            return candidate
    return None


def _normalise_gender(values) -> list[str]:
    result = []
    for v in values:
        s = str(v).strip().upper() if pd.notna(v) else ""
        if s in ("1", "M", "MALE", "1.0"):
            result.append("M")
        elif s in ("2", "F", "FEMALE", "2.0"):
            result.append("F")
        else:
            result.append("")
    return result


def run_sampler(weighted_df: pd.DataFrame, n: int, cfg: dict, rng: np.random.Generator, filter_meta: dict) -> tuple[pd.DataFrame, dict]:
    band_cfg: dict = cfg.get("band_join", {})
    jitter_cfg: dict = band_cfg.get("income_jitter", {})
    income_bracket_col = _find_income_bracket_col_s3(weighted_df, cfg)

    pool_size = len(weighted_df)
    replacement_sampling = filter_meta.get("replacement_sampling", False) or (pool_size < n)
    if pool_size < n and not filter_meta.get("replacement_sampling", False):
        replacement_sampling = True
        logger.warning("Pool size (%d) < N (%d). Sampling with replacement.", pool_size, n)
        print(f"  WARNING: Pool size ({pool_size}) < N ({n}). Sampling with replacement.")

    weights = weighted_df["ipf_weight"].values.copy()
    w_sum = weights.sum()
    probs = weights / w_sum if w_sum > 0 else np.ones(pool_size) / pool_size

    income_jitter_applied = jitter_cfg.get("enabled", True) and income_bracket_col is not None
    if income_bracket_col:
        income_series = _apply_income_jitter_s3(weighted_df, income_bracket_col, jitter_cfg, rng)
    else:
        income_series = weighted_df.get("income_numeric", pd.Series(np.nan, index=weighted_df.index))

    sampled_indices = rng.choice(len(weighted_df), size=n, replace=replacement_sampling, p=probs)
    sampled_df = weighted_df.iloc[sampled_indices].copy()
    sampled_df["income"] = income_series.values[sampled_indices]

    age_col = _find_age_col_sampler(weighted_df, cfg)
    if age_col and age_col in weighted_df.columns:
        sampled_df["age"] = pd.to_numeric(weighted_df[age_col].values[sampled_indices], errors="coerce")
    else:
        sampled_df["age"] = np.nan

    gender_col = _find_gender_col(weighted_df)
    if gender_col and gender_col in weighted_df.columns:
        sampled_df["gender"] = _normalise_gender(weighted_df[gender_col].values[sampled_indices])
    else:
        sampled_df["gender"] = ""

    sampled_df["_epsilon_source_idx"] = weighted_df.index.values[sampled_indices]
    persona_ids = [f"P-{i+1:04d}" for i in range(n)]
    sampled_df.insert(0, "persona_id", persona_ids)

    income_vals = sampled_df["income"].dropna()
    sampler_meta = {
        "pool_size": pool_size,
        "replacement_sampling": replacement_sampling,
        "income_jitter_applied": income_jitter_applied,
        "income_min": float(income_vals.min()) if len(income_vals) > 0 else 0.0,
        "income_max": float(income_vals.max()) if len(income_vals) > 0 else 0.0,
        "income_unique_values": int(income_vals.nunique()),
        "income_col": income_bracket_col or filter_meta.get("income_col") or "",
        "age_col": age_col or "",
    }
    return sampled_df, sampler_meta


# ── Step 4 — Sample + Diversity Check: Part B — Diversity Check ───────────────

def run_diversity_check(sampled_df: pd.DataFrame, n: int, cfg: dict) -> dict:
    diversity_cfg: dict = cfg.get("diversity", {})
    min_unique_ratio: float = float(diversity_cfg.get("min_unique_ratio", 0.70))
    warn_on_duplicate: bool = bool(diversity_cfg.get("warn_on_duplicate_source", True))

    if "_epsilon_source_idx" in sampled_df.columns:
        unique_source_count = int(sampled_df["_epsilon_source_idx"].nunique())
    else:
        unique_source_count = n

    unique_ratio = unique_source_count / n if n > 0 else 1.0
    diversity_warning = unique_ratio < min_unique_ratio

    if diversity_warning and warn_on_duplicate:
        logger.warning(
            "Low persona diversity: %d unique source records across %d personas (%.0f%%, threshold: %.0f%%)",
            unique_source_count, n, unique_ratio * 100, min_unique_ratio * 100,
        )
        print(f"  WARNING: Low persona diversity: {unique_source_count} unique / {n} personas ({unique_ratio:.0%}). "
              f"Threshold: {min_unique_ratio:.0%}.")

    age_std = float(pd.to_numeric(sampled_df["age"], errors="coerce").std()) if "age" in sampled_df.columns else 0.0
    if np.isnan(age_std):
        age_std = 0.0
    income_std = float(pd.to_numeric(sampled_df["income"], errors="coerce").std()) if "income" in sampled_df.columns else 0.0
    if np.isnan(income_std):
        income_std = 0.0

    gender_distribution: dict[str, float] = {"M": 0.0, "F": 0.0}
    if "gender" in sampled_df.columns and n > 0:
        vc = sampled_df["gender"].value_counts()
        gender_distribution["M"] = round(vc.get("M", 0) / n, 4)
        gender_distribution["F"] = round(vc.get("F", 0) / n, 4)

    return {
        "unique_source_count": unique_source_count,
        "unique_ratio": round(unique_ratio, 4),
        "age_std": round(age_std, 2),
        "income_std": round(income_std, 2),
        "gender_distribution": gender_distribution,
        "diversity_warning": diversity_warning,
    }


# ── Step 5 — Emit Skeletons ───────────────────────────────────────────────────
# Records builder: sampled_df → write_skeletons format

def _build_records_s3(sampled_df: pd.DataFrame, cfg: dict, filter_meta: dict, sampler_meta: dict, schema_mode: str) -> list[dict]:
    payload_columns: dict = cfg.get("epsilon", {}).get("payload_columns", {})
    join_features = cfg.get("epsilon", {}).get("join_features", [])
    join_feature_roles = [jf["role"] for jf in join_features]
    pool_size = filter_meta.get("pool_size", 0)

    records: list[dict] = []
    for _, row in sampled_df.iterrows():
        demographic: dict = {}
        for field in ("age", "income", "gender"):
            val = row.get(field)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                demographic[field] = val

        epsilon_raw: dict = {}
        for group_name, cols in payload_columns.items():
            group_data: dict = {}
            for col in cols:
                if col in sampled_df.columns:
                    val = row.get(col)
                    group_data[col] = None if (val is None or (isinstance(val, float) and np.isnan(val))) else val
            epsilon_raw[group_name] = group_data

        provenance = {
            "demographic_source": "third_party_fitted",
            "epsilon_source": "third_party_epsilon",
            "join_method": "band_filter",
            "join_features": join_feature_roles,
            "schema_mode": schema_mode,
            "ipf_weight": float(row.get("ipf_weight", 1.0)),
            "band_pool_size": pool_size,
            "replacement_sampling": bool(sampler_meta.get("replacement_sampling", False)),
            "income_jitter_applied": bool(sampler_meta.get("income_jitter_applied", False)),
        }

        records.append({
            "segment_id": "S3",
            "provenance": provenance,
            "demographic": demographic,
            "epsilon_raw": epsilon_raw,
        })
    return records


# ── Main run() ────────────────────────────────────────────────────────────────

def run(cfg: dict, config_path: Path, args, output_dir: Path) -> None:
    import sys
    from shared.config_loader import load_config
    from shared.logger import get_logger
    from shared.skeleton_writer import write_skeletons

    log = get_logger("S3")

    epsilon_df = load_epsilon_dataframe(args.epsilon, args.epsilon_snowflake_table)
    log.info(f"Epsilon loaded: {epsilon_df.shape[0]} rows × {epsilon_df.shape[1]} columns")

    rng = np.random.default_rng(cfg.get("sampling", {}).get("random_state", 42))

    # ── Step 1/5: Schema negotiation ─────────────────────────────────────────
    log.stage(1, 5, "Schema negotiation (scan + LLM constraint extraction)")

    if not getattr(args, "skip_schema_negotiation", False):
        from scenarios._dictionary_parser import get_dictionary
        dictionary = get_dictionary(args.dictionary)
        log.info(f"Parsed {len(dictionary)} columns from dictionary")

        scan_report = run_scan(cfg, dictionary, output_dir)
        log.info(f"Detected {len(scan_report)} concept signals")

        run_negotiate(cfg, scan_report, dictionary, config_path, output_dir)
        cfg = load_config(config_path)
        schema_mode = "negotiated"

        hf = cfg.get("s3", {}).get("hard_filters") or cfg.get("hard_filters", {})
        pc = cfg.get("epsilon", {}).get("payload_columns", {})
        log.info(f"Extracted {len(hf)} hard filters, {sum(len(v) for v in pc.values())} payload columns")
        unmapped = cfg.get("query", {}).get("unmapped_concepts", [])
        if unmapped:
            log.warning(f"Unmapped concepts: {', '.join(unmapped)}")
    else:
        hard_filters = cfg.get("s3", {}).get("hard_filters") or cfg.get("hard_filters", {})
        if not hard_filters:
            print("ERROR: hard_filters is empty. Run without --skip-schema-negotiation first.", file=sys.stderr)
            raise SystemExit(1)
        schema_mode = "skipped (cached)"
        log.info("Schema negotiation skipped — using cached config")
        log.info(f"Hard filters: {list(hard_filters.keys())}")

    # ── Step 2/5: Band filter ─────────────────────────────────────────────────
    log.stage(2, 5, "Band filter")

    pool_df, filter_meta = run_band_filter(epsilon_df, cfg)
    log.info(f"Pool size: {filter_meta['pool_size']}")

    # ── Step 3/5: IPF reweighting ─────────────────────────────────────────────
    log.stage(3, 5, "IPF reweighting")

    weighted_df, ipf_meta = run_ipf_s3(pool_df, cfg)
    log.info(f"Converged: {ipf_meta['converged']}  "
             f"Iterations: {ipf_meta['iterations']}  "
             f"Weight range: {ipf_meta['weight_min']:.3f}×–{ipf_meta['weight_max']:.3f}×")
    if ipf_meta.get("weight_concentration_warning"):
        log.warning("Weight concentration detected — see run_report.txt")

    # ── Step 4/5: Sample + diversity check ───────────────────────────────────
    log.stage(4, 5, f"Sample {args.n} personas + diversity check")

    sampled_df, sampler_meta = run_sampler(weighted_df, args.n, cfg, rng, filter_meta)
    log.info(f"Sampled {len(sampled_df)} personas")

    diversity_meta = run_diversity_check(sampled_df, args.n, cfg)
    log.info(f"Unique source ratio: {diversity_meta['unique_ratio']:.0%}  "
             f"Age std: {diversity_meta['age_std']:.1f} yrs  "
             f"Income std: ${int(diversity_meta['income_std']):,}")

    # ── Step 5/5: Emit skeletons ──────────────────────────────────────────────
    log.stage(5, 5, "Emit skeleton records")

    records = _build_records_s3(sampled_df, cfg, filter_meta, sampler_meta, schema_mode)
    jsonl_path, csv_path = write_skeletons(records, "S3", output_dir, cfg)

    log.success(f"Done — {len(records)} skeletons written to {output_dir}")
    log.info(f"JSONL: {jsonl_path}")
    log.info(f"CSV:   {csv_path}")

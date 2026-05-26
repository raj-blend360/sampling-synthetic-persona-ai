"""
scenarios/scenario2.py — Scenario 2 pipeline (port of scenario2/).

Port of scenario2/pipeline.py + all steps, rewritten to use shared modules.
All Epsilon column references are config-driven via cfg["epsilon"]["join_features"].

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
import requests

logger = logging.getLogger(__name__)


# ── Helpers: join_features lookups ───────────────────────────────────────────

def _jf_by_role(cfg: dict, role: str) -> dict | None:
    for jf in cfg.get("epsilon", {}).get("join_features", []):
        if jf.get("role") == role:
            return jf
    return None


def _jf_col(cfg: dict, role: str, fallback: str = "") -> str:
    jf = _jf_by_role(cfg, role)
    return jf["col"] if jf else fallback


def _jf_tol(cfg: dict, role: str) -> dict:
    jf = _jf_by_role(cfg, role)
    return jf.get("tolerance", {}) if jf else {}


# ── N allocation ──────────────────────────────────────────────────────────────

def _compute_allocations(segments: list[dict], total_n: int) -> dict[str, int]:
    allocations = {s["segment_id"]: round(total_n * s["share_pct"]) for s in segments}
    diff = total_n - sum(allocations.values())
    if diff != 0:
        largest = max(allocations, key=allocations.get)
        allocations[largest] += diff
    return allocations


# ── Step 1 — Schema Negotiation (structural scan + LLM semantic map) ──────────

_DATE_FMTS = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"]
_CURRENCY_RANGE_RE = re.compile(
    r"^\s*[><=]?\s*\$[\d,]+[kKmM]?"
    r"|^\s*\$[\d,]+[kKmM]?\s*[-–]\s*\$[\d,]+[kKmM]?"
    r"|^\s*\$[\d,]+[kKmM]?\s*$",
    re.IGNORECASE,
)


def _infer_semantic_type(series: pd.Series) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "free_text"
    as_str = non_null.astype(str).str.strip()
    try:
        pd.to_numeric(non_null)
        return "numeric"
    except (ValueError, TypeError):
        pass
    if as_str.str.contains("%").any():
        return "percentage"
    from datetime import datetime
    def _is_date(v):
        for fmt in _DATE_FMTS:
            try:
                datetime.strptime(v, fmt)
                return True
            except ValueError:
                pass
        return False
    if as_str.head(20).map(_is_date).all():
        return "date"
    if as_str.map(lambda v: bool(_CURRENCY_RANGE_RE.match(v))).mean() >= 0.5:
        return "currency_or_range"
    unique_count = non_null.nunique()
    if unique_count == 2:
        return "binary"
    if unique_count <= 10:
        return "low_cardinality_categorical"
    return "free_text"


def _infer_candidate_role(col_name: str, sem_type: str, series: pd.Series, df_len: int) -> str:
    name = col_name.lower()
    unique_count = series.nunique(dropna=True)
    if any(kw in name for kw in ("id", "code", "key")) and unique_count == df_len:
        return "segment_id"
    if any(kw in name for kw in ("age", "yrs", "year")):
        return "age_constraint"
    if any(kw in name for kw in ("income", "salary", "earn", "revenue")):
        return "income_constraint"
    if any(kw in name for kw in ("share", "pct", "percent", "proportion", "weight")) and sem_type in ("numeric", "percentage"):
        return "allocation"
    if any(kw in name for kw in ("name", "label", "segment", "group", "tier")) and sem_type == "low_cardinality_categorical":
        return "label"
    if any(kw in name for kw in ("gender", "sex")):
        return "ipf_constraint"
    if any(kw in name for kw in ("education", "edu", "degree")):
        return "ipf_constraint"
    return "passthrough"


def structural_scan(df: pd.DataFrame) -> list[dict]:
    report = []
    id_keywords = {"id", "code", "key", "segment", "seg"}
    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        missing_pct = round(series.isna().mean(), 4)
        unique_count = int(series.nunique(dropna=True))
        sample_values = non_null.astype(str).head(4).tolist()
        sem_type = _infer_semantic_type(series)
        candidate_role = _infer_candidate_role(col, sem_type, series, len(df))
        looks_like_id = unique_count == len(df) and any(kw in col.lower() for kw in id_keywords)
        report.append({
            "col_name": col,
            "pandas_dtype": str(series.dtype),
            "inferred_semantic_type": sem_type,
            "missing_pct": missing_pct,
            "sample_values": sample_values,
            "unique_count": unique_count,
            "looks_like_id": looks_like_id,
            "candidate_role": candidate_role,
        })
    return report


def apply_spec_mapping(df: pd.DataFrame, confirmed_mapping: dict) -> pd.DataFrame:
    rename: dict[str, str] = {}
    keep_internal: list[str] = []
    simple_roles = {
        "segment_id": "segment_id",
        "label": "label",
        "age_constraint": "age_value",
        "income_constraint": "income_value",
        "allocation": "share_pct",
    }
    for role, internal_name in simple_roles.items():
        entry = confirmed_mapping.get(role)
        src = entry.get("source_col") if isinstance(entry, dict) else entry
        if src and src in df.columns:
            rename[src] = internal_name
            keep_internal.append(internal_name)
        elif src:
            logger.warning("Mapped source column '%s' not found in spec DataFrame", src)
    for ipf_entry in confirmed_mapping.get("ipf_constraints", []):
        src = ipf_entry.get("source_col")
        internal = ipf_entry.get("internal_name", src)
        dest = f"ipf_{internal}"
        if src and src in df.columns:
            rename[src] = dest
            keep_internal.append(dest)
    for pt_entry in confirmed_mapping.get("passthrough", []):
        src = pt_entry.get("source_col")
        internal = pt_entry.get("internal_name", src)
        dest = f"pass_{internal}"
        if src and src in df.columns:
            rename[src] = dest
            keep_internal.append(dest)
    result = df.rename(columns=rename)
    return result[[c for c in keep_internal if c in result.columns]]


_ROLE_DESCRIPTIONS = {
    "segment_id": "Short identifier per segment row (A, B, C…). Required.",
    "label": "Human-readable segment name (e.g. 'Mass Affluent'). Required.",
    "age_constraint": "Age demographic constraint — either a single average value (e.g. 44) or a range (e.g. '35-55'). Required.",
    "income_constraint": "Income demographic constraint — a bracket string like '$100K-$200K', '>$250K', '<$50K', or a single value like '$145K'. Required.",
    "allocation": "Share of total N for this segment — numeric 0-100 or fraction. Must sum to 100. Required.",
    "ipf_constraint": "An additional demographic dimension to reweight in IPF (optional). Example: gender distribution 'F:60%/M:40%'.",
    "passthrough": "Column copied to skeleton output as metadata — no IPF involvement (optional).",
}


def _build_s2_prompt(df: pd.DataFrame, scan_report: list, cfg: dict) -> str:
    join_features = cfg.get("epsilon", {}).get("join_features", [])
    epsilon_filter_cols = {jf["col"]: f"{jf['role'].title()} ({jf.get('type', '')})" for jf in join_features}
    all_epsilon_cols = [jf["col"] for jf in join_features]
    for group_cols in cfg["epsilon"].get("payload_columns", {}).values():
        all_epsilon_cols.extend(group_cols)
    all_epsilon_cols = list(dict.fromkeys(all_epsilon_cols))

    sample_rows = cfg.get("schema_negotiation", {}).get("sample_rows", 5)
    sample_data = df.head(sample_rows).to_dict(orient="records")

    return f"""You are a data integration specialist mapping a segment spec CSV to internal roles for a demographic sampling pipeline.

## Internal roles the pipeline recognises
{json.dumps(_ROLE_DESCRIPTIONS, indent=2)}

## Key Epsilon columns available for ipf_constraint matching
{json.dumps(epsilon_filter_cols, indent=2)}

## All available Epsilon columns (for epsilon_col suggestions)
{json.dumps(all_epsilon_cols, indent=2)}

## Spec column scan report
{json.dumps(scan_report, indent=2)}

## Sample spec rows ({sample_rows} rows)
{json.dumps(sample_data, indent=2)}

## Your task
Map each spec column to its internal role. Required roles that MUST be mapped: segment_id, label, age_constraint, income_constraint, allocation.

Return ONLY a JSON object:

{{
  "mappings": [
    {{
      "internal_role": "segment_id",
      "source_col": "column_name",
      "constraint_type": null,
      "epsilon_col": null,
      "internal_name": null,
      "confidence": 0.99,
      "reasoning": "one sentence"
    }}
  ],
  "unmapped_required_roles": [],
  "warnings": []
}}
"""


def _call_llm(prompt: str, cfg: dict) -> str:
    provider = cfg["llm"]["provider"]
    model = cfg["llm"]["model"]
    max_tokens = int(cfg["llm"].get("max_tokens", 1024))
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
            timeout=60,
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


def _build_spec_columns(mappings: list[dict]) -> dict:
    spec_columns: dict = {}
    ipf_list: list[dict] = []
    passthrough_list: list[dict] = []
    simple_roles = {"segment_id", "label", "age_constraint", "income_constraint", "allocation"}
    for m in mappings:
        role = m["internal_role"]
        src = m.get("source_col")
        ct = m.get("constraint_type")
        ec = m.get("epsilon_col")
        iname = m.get("internal_name")
        if role in simple_roles:
            spec_columns[role] = {"source_col": src, "constraint_type": ct, "epsilon_col": ec}
        elif role == "ipf_constraint":
            ipf_list.append({"source_col": src, "constraint_type": ct, "epsilon_col": ec,
                              "internal_name": iname or (src or "unnamed").replace(" ", "_").lower()})
        elif role == "passthrough":
            passthrough_list.append({"source_col": src, "internal_name": iname or (src or "unnamed")})
    spec_columns["ipf_constraints"] = ipf_list
    spec_columns["passthrough"] = passthrough_list
    return spec_columns


def semantic_map(df: pd.DataFrame, scan_report: list, cfg: dict, config_path: Path) -> dict:
    from shared.config_loader import update_config

    required_roles: list[str] = cfg.get("schema_negotiation", {}).get(
        "required_roles", ["segment_id", "label", "age_constraint", "income_constraint", "allocation"]
    )
    confidence_threshold: float = cfg.get("schema_negotiation", {}).get("confidence_threshold", 0.75)

    output_dir = config_path.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    report_path = output_dir / "schema_negotiation_report.txt"

    print("  Calling LLM for schema negotiation...")
    prompt = _build_s2_prompt(df, scan_report, cfg)

    try:
        raw_text = _call_llm(prompt, cfg)
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM API call failed: {exc}") from exc

    try:
        llm_result = _parse_llm_response(raw_text)
    except Exception as exc:
        raise RuntimeError(f"LLM returned unparseable JSON: {exc}\n\nRaw response:\n{raw_text[:500]}") from exc

    unmapped = llm_result.get("unmapped_required_roles", [])
    missing = [r for r in required_roles if r in unmapped]
    if missing:
        raise ValueError(f"Required spec roles could not be mapped: {missing}.")

    report_lines: list[str] = ["Schema Negotiation Report — Scenario 2 Spec", "=" * 50, ""]
    low_conf: list[str] = []
    for m in llm_result.get("mappings", []):
        role = m["internal_role"]
        src = m.get("source_col", "?")
        ct = m.get("constraint_type", "")
        conf = m.get("confidence", 1.0)
        reasoning = m.get("reasoning", "")
        flag = ""
        if conf < confidence_threshold:
            flag = " [REVIEW NEEDED]"
            msg = f"Low confidence: {role} -> {src} (conf={conf:.2f})"
            logger.warning(msg)
            low_conf.append(msg)
            print(f"  [REVIEW NEEDED] {role} -> {src}  conf={conf:.2f}")
        ct_str = f"  ({ct})" if ct else ""
        report_lines.append(f"  {role:<22} -> {str(src):<25} {ct_str:<18} conf: {conf:.2f}{flag}  | {reasoning}")
    if low_conf:
        report_lines += ["", "Low Confidence Flags:"] + [f"  - {f}" for f in low_conf]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"  Schema negotiation report written to {report_path}")

    confirmed_mapping = _build_spec_columns(llm_result.get("mappings", []))
    update_config({"s2": {"spec_columns": confirmed_mapping}}, config_path)

    return confirmed_mapping


# ── Step 2 — Parse Segment Spec + Prepare Epsilon Panel ───────────────────────

_AMOUNT_MULTIPLIERS = {"k": 1_000, "m": 1_000_000}


def _parse_amount(s: str) -> float:
    s = s.strip().lstrip("$").replace(",", "")
    for suffix, mult in _AMOUNT_MULTIPLIERS.items():
        if s.lower().endswith(suffix):
            return float(s[:-1]) * mult
    return float(s)


def _parse_income_bracket(raw: str, open_bracket_cap: float = 500_000.0) -> dict:
    raw = str(raw).strip()
    m = re.match(r"^>\s*(.+)$", raw)
    if m:
        low = _parse_amount(m.group(1))
        high = min(low * 1.5, open_bracket_cap)
        return {"type": "range", "low": low, "high": high, "confidence": "medium"}
    m = re.match(r"^<\s*(.+)$", raw)
    if m:
        return {"type": "upper_bound", "low": None, "high": _parse_amount(m.group(1)), "confidence": "medium"}
    m = re.match(r"^(.+?)\s*-\s*(.+)$", raw)
    if m:
        try:
            return {"type": "range", "low": _parse_amount(m.group(1)), "high": _parse_amount(m.group(2)), "confidence": "high"}
        except ValueError:
            pass
    try:
        return {"type": "average", "value": _parse_amount(raw), "confidence": "medium"}
    except ValueError:
        pass
    raise ValueError(f"Cannot parse income bracket: {raw!r}")


def _parse_distribution(raw: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for part in re.split(r"[/|,]", str(raw).strip()):
        part = part.strip()
        m = re.match(r"^(\w+)\s*:\s*([\d.]+)\s*%?$", part)
        if m:
            result[m.group(1)] = float(m.group(2)) / 100.0
    return result


def parse_spec(df: pd.DataFrame, confirmed_mapping: dict, cfg: dict) -> list[dict]:
    age_mapping = confirmed_mapping.get("age_constraint", {})
    age_type = age_mapping.get("constraint_type", "average") if isinstance(age_mapping, dict) else "average"

    open_bracket_cap: float = float(cfg.get("band_join", {}).get("open_bracket_cap", 500_000))

    if "share_pct" not in df.columns:
        raise ValueError("Mapped spec must contain a 'share_pct' column — check confirmed_mapping")
    total_share = df["share_pct"].astype(float).sum()
    if abs(total_share - 100) > 1:
        raise ValueError(f"share_pct values sum to {total_share:.1f} — must sum to 100 (+-1 tolerance)")

    ipf_entries = confirmed_mapping.get("ipf_constraints", [])
    passthrough_entries = confirmed_mapping.get("passthrough", [])
    segments: list[dict] = []

    for _, row in df.iterrows():
        seg_id = str(row["segment_id"])
        label = str(row["label"])
        share_pct = float(row["share_pct"]) / 100.0

        age_val = row["age_value"]
        if age_type == "average":
            age_constraint = {"type": "average", "value": int(float(age_val)), "confidence": "medium"}
        elif age_type == "range":
            s = str(age_val).strip()
            parts = re.split(r"\s*-\s*", s)
            if len(parts) != 2:
                raise ValueError(f"Segment {seg_id!r}: Cannot parse age range: {age_val!r}")
            age_constraint = {"type": "range", "low": int(float(parts[0])), "high": int(float(parts[1])), "confidence": "high"}
        elif age_type == "single_value":
            slack = int(cfg.get("band_join", {}).get("age_single_value_slack", 10))
            age_mid = int(float(age_val))
            age_constraint = {"type": "range", "low": age_mid - slack, "high": age_mid + slack, "confidence": "medium"}
        else:
            raise ValueError(f"Unknown age constraint_type: {age_type!r}")

        try:
            income_constraint = _parse_income_bracket(row["income_value"], open_bracket_cap=open_bracket_cap)
        except ValueError as exc:
            raise ValueError(f"Segment {seg_id!r}: {exc}") from exc

        ipf_constraints: list[dict] = []
        for entry in ipf_entries:
            iname = entry.get("internal_name", "")
            col = f"ipf_{iname}"
            if col not in df.columns:
                continue
            raw_val = row[col]
            ct = entry.get("constraint_type", "passthrough")
            ec = entry.get("epsilon_col")
            constraint: dict = {"internal_name": iname, "epsilon_col": ec, "constraint_type": ct}
            if ct == "distribution":
                constraint["distribution"] = _parse_distribution(str(raw_val))
            elif ct == "average":
                try:
                    constraint["value"] = float(raw_val)
                except (ValueError, TypeError):
                    constraint["value"] = None
            elif ct == "range":
                parts = re.split(r"\s*-\s*", str(raw_val).strip())
                if len(parts) == 2:
                    try:
                        constraint["low"] = float(parts[0])
                        constraint["high"] = float(parts[1])
                    except (ValueError, TypeError):
                        constraint["low"] = constraint["high"] = None
            ipf_constraints.append(constraint)

        passthrough: dict[str, str] = {}
        for entry in passthrough_entries:
            iname = entry.get("internal_name", "")
            col = f"pass_{iname}"
            if col in df.columns:
                passthrough[iname] = str(row[col])

        segments.append({
            "segment_id": seg_id,
            "label": label,
            "share_pct": share_pct,
            "age_constraint": age_constraint,
            "income_constraint": income_constraint,
            "ipf_constraints": ipf_constraints,
            "passthrough": passthrough,
        })

    age_tol_abs = _jf_tol(cfg, "age").get("absolute", 5)
    print(f"\n  {'Seg':<5} {'Label':<22} {'Age constraint':<32} {'Income constraint':<35} {'Share'}")
    print("  " + "-" * 100)
    for s in segments:
        ac = s["age_constraint"]
        ic = s["income_constraint"]
        if ac["type"] == "average":
            age_str = f"avg={ac['value']} (+-{age_tol_abs}yr)"
        else:
            age_str = f"range=[{ac['low']},{ac['high']}]"
        if ic["type"] == "range":
            inc_str = f"range=[${ic['low']:,.0f}-${ic['high']:,.0f}]"
        elif ic["type"] == "lower_bound":
            inc_str = f">= ${ic['low']:,.0f}"
        elif ic["type"] == "upper_bound":
            inc_str = f"<= ${ic['high']:,.0f}"
        else:
            inc_str = f"avg=${ic['value']:,.0f}"
        print(f"  {s['segment_id']:<5} {s['label']:<22} {age_str:<32} {inc_str:<35} {s['share_pct']*100:.0f}%")

    return segments


# ── Step 3 — IPF Reweighting per Segment ──────────────────────────────────────

def _scale_to_mean(weights: np.ndarray, values: np.ndarray, target: float, n_binary_search: int = 60) -> np.ndarray:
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
    current_mean_norm = np.average(v_norm, weights=w)
    if abs(current_mean_norm - t_norm) < 1e-8:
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


def _scale_to_proportion(weights: np.ndarray, in_range: np.ndarray, target_pct: float = 0.80) -> np.ndarray:
    in_range_w = weights[in_range].sum()
    total_w = weights.sum()
    if total_w < 1e-12:
        return weights
    if in_range_w / total_w >= target_pct:
        return weights
    out_range_w = total_w - in_range_w
    if in_range_w < 1e-12:
        return weights
    denom = (1.0 - target_pct) * in_range_w
    if denom < 1e-12:
        return weights
    scale_factor = target_pct * out_range_w / denom
    result = weights.copy()
    result[in_range] *= scale_factor
    return result / result.mean()


def _build_pool_s2(epsilon_df: pd.DataFrame, segment: dict, cfg: dict) -> pd.DataFrame:
    age_col = _jf_col(cfg, "age", "")
    if not age_col:
        logger.warning("No 'age' role found in join_features — skipping age filter")
    age_tol = _jf_tol(cfg, "age")
    inc_tol = _jf_tol(cfg, "income")

    mask = pd.Series(True, index=epsilon_df.index)

    ac = segment["age_constraint"]
    if age_col:
        ages = pd.to_numeric(epsilon_df[age_col], errors="coerce")
        if ac["type"] == "average":
            win = age_tol.get("absolute", 5)
            mask &= (ages >= ac["value"] - win) & (ages <= ac["value"] + win)
        elif ac["type"] == "range":
            slack = age_tol.get("range_slack", 2)
            mask &= (ages >= ac["low"] - slack) & (ages <= ac["high"] + slack)

    ic = segment["income_constraint"]
    income = epsilon_df["income_numeric"]
    slack_pct = inc_tol.get("range_slack_pct", 0.10)
    if ic["type"] == "range":
        mask &= (income >= ic["low"] * (1 - slack_pct)) & (income <= ic["high"] * (1 + slack_pct))
    elif ic["type"] == "lower_bound":
        mask &= income >= ic["low"] * (1 - slack_pct)
    elif ic["type"] == "upper_bound":
        mask &= income <= ic["high"] * (1 + slack_pct)
    elif ic["type"] == "average":
        pct = inc_tol.get("percentage", 0.20)
        mask &= (income >= ic["value"] * (1 - pct)) & (income <= ic["value"] * (1 + pct))

    return epsilon_df[mask].copy().reset_index(drop=True)


def run_ipf_s2(epsilon_df: pd.DataFrame, segment: dict, cfg: dict) -> pd.DataFrame:
    age_col = _jf_col(cfg, "age", "")
    if not age_col:
        logger.warning("No 'age' role found in join_features — skipping age filter")
    gender_col = _jf_col(cfg, "gender", "")
    if not gender_col:
        logger.warning("No 'gender' role found in join_features — skipping gender filter")
    ipf_cfg = cfg.get("ipf", {})
    max_iter: int = ipf_cfg.get("max_iterations", 100)
    conv_threshold: float = ipf_cfg.get("convergence_threshold", 0.001)
    max_ratio: float = ipf_cfg.get("max_weight_ratio", 10.0)
    min_pool_size: int = cfg.get("band_join", {}).get("min_pool_size", 50)
    thin_warn_pct: float = ipf_cfg.get("thin_data_warning_threshold", 0.05)

    pool = _build_pool_s2(epsilon_df, segment, cfg)

    if len(pool) == 0:
        raise RuntimeError(
            f"Segment '{segment['label']}' ({segment['segment_id']}): "
            f"Epsilon pool is empty after demographic filtering."
        )

    is_thin = len(pool) < min_pool_size
    if is_thin:
        logger.warning(
            "[THIN DATA] Segment %s: only %d records in pool (min_pool_size=%d)",
            segment["segment_id"], len(pool), min_pool_size,
        )

    ages = pd.to_numeric(pool[age_col], errors="coerce").values.astype(float) if age_col else np.full(len(pool), np.nan)
    incomes = pool["income_numeric"].values.astype(float)

    weights = np.ones(len(pool), dtype=float)
    converged = False
    final_iter = 0
    ac = segment["age_constraint"]
    ic = segment["income_constraint"]

    for iteration in range(max_iter):
        prev_weights = weights.copy()

        if age_col:
            if ac["type"] == "average":
                weights = _scale_to_mean(weights, ages, float(ac["value"]))
            elif ac["type"] == "range":
                in_age = (ages >= ac["low"]) & (ages <= ac["high"])
                weights = _scale_to_proportion(weights, in_age)

        if ic["type"] in ("range", "lower_bound", "upper_bound"):
            if ic["type"] == "range":
                in_inc = (incomes >= ic["low"]) & (incomes <= ic["high"])
            elif ic["type"] == "lower_bound":
                in_inc = incomes >= ic["low"]
            else:
                in_inc = incomes <= ic["high"]
            in_inc = in_inc & np.isfinite(incomes)
            weights = _scale_to_proportion(weights, in_inc)
        elif ic["type"] == "average":
            weights = _scale_to_mean(weights, incomes, float(ic["value"]))

        for ipc in segment.get("ipf_constraints", []):
            ct = ipc.get("constraint_type")
            ec = ipc.get("epsilon_col", "")

            if ct == "distribution":
                dist = ipc.get("distribution", {})
                if not dist:
                    continue
                cat_series = pool["gender_str"] if ec == gender_col else (pool[ec] if ec in pool.columns else None)
                if cat_series is None:
                    continue
                cats = cat_series.values
                if weights.sum() < 1e-12:
                    continue
                for cat, target_pct in dist.items():
                    total_w = weights.sum()
                    if total_w < 1e-12:
                        break
                    in_cat = (cats == cat)
                    cat_w = weights[in_cat].sum()
                    current_pct = cat_w / total_w
                    if abs(current_pct - target_pct) < 1e-6 or cat_w < 1e-12:
                        continue
                    weights[in_cat] *= target_pct / current_pct
                if weights.sum() > 1e-12:
                    weights = weights / weights.mean()
            elif ct == "average":
                val = ipc.get("value")
                if val is None or ec not in pool.columns:
                    continue
                col_vals = pd.to_numeric(pool[ec], errors="coerce").values.astype(float)
                weights = _scale_to_mean(weights, col_vals, float(val))
            elif ct == "range":
                low = ipc.get("low")
                high = ipc.get("high")
                if low is None or high is None or ec not in pool.columns:
                    continue
                col_vals = pd.to_numeric(pool[ec], errors="coerce").values.astype(float)
                in_range = np.isfinite(col_vals) & (col_vals >= low) & (col_vals <= high)
                weights = _scale_to_proportion(weights, in_range)

        mean_w = weights.mean()
        if mean_w > 1e-12:
            cap = max_ratio * mean_w
            n_clipped = int((weights > cap).sum())
            if n_clipped:
                logger.warning("Segment %s: clipped %d weights exceeding %.1f× mean", segment["segment_id"], n_clipped, max_ratio)
                weights = np.minimum(weights, cap)
        if weights.sum() > 1e-12:
            weights = weights / weights.mean()

        final_iter = iteration + 1
        if np.max(np.abs(weights - prev_weights)) < conv_threshold:
            converged = True
            break

    if not converged:
        logger.warning("IPF did not converge for segment %s after %d iterations", segment["segment_id"], max_iter)

    sorted_w = np.sort(weights)[::-1]
    top_5pct_n = max(1, int(np.ceil(thin_warn_pct * len(weights))))
    top_5pct_share = sorted_w[:top_5pct_n].sum() / weights.sum() if weights.sum() > 0 else 0
    if top_5pct_share > 0.50:
        logger.warning("Segment %s: weight concentration — top %d%% carries %.0f%% of weight",
                       segment["segment_id"], int(thin_warn_pct * 100), top_5pct_share * 100)

    pool = pool.copy()
    pool["ipf_weight"] = weights
    pool.attrs["ipf_diagnostics"] = {
        "segment_id": segment["segment_id"],
        "segment_label": segment["label"],
        "pool_size": len(pool),
        "band_pool_size": len(pool),
        "is_thin": is_thin,
        "converged": converged,
        "iterations": final_iter,
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "weight_mean": float(weights.mean()),
    }
    return pool


# sample_segment() — called inside the IPF loop in run() (sub-step of Step 3)

def sample_segment(weighted_df: pd.DataFrame, n: int, segment: dict, cfg: dict, persona_counter: int) -> pd.DataFrame:
    pool_size = len(weighted_df)
    min_pool_size: int = cfg.get("band_join", {}).get("min_pool_size", 50)
    replace = False

    if n > pool_size:
        logger.warning("Segment %s: need %d personas but pool has %d rows — sampling with replacement",
                       segment["segment_id"], n, pool_size)
        replace = True
    if pool_size < min_pool_size:
        replace = True
        logger.warning("[REPLACEMENT SAMPLING] Segment %s: pool %d < min_pool_size %d",
                       segment["segment_id"], pool_size, min_pool_size)

    weights = weighted_df["ipf_weight"].values.astype(float)
    total_w = weights.sum()
    probs = weights / total_w if total_w > 0 else np.ones(pool_size) / pool_size

    rng = np.random.default_rng(cfg["sampling"]["random_state"] + persona_counter)
    chosen_indices = rng.choice(pool_size, size=n, replace=replace, p=probs)
    sampled = weighted_df.iloc[chosen_indices].copy().reset_index(drop=True)

    sampled.insert(0, "persona_id", [f"P-{persona_counter + i + 1:04d}" for i in range(n)])
    sampled.insert(1, "segment_id", segment["segment_id"])
    sampled.insert(2, "segment_label", segment["label"])

    insert_pos = 3
    for key, val in segment.get("passthrough", {}).items():
        col_name = f"pass_{key}"
        if col_name not in sampled.columns:
            sampled.insert(insert_pos, col_name, val)
            insert_pos += 1

    sampled["demographic_source"] = "third_party_fitted"
    sampled["epsilon_source"] = "third_party_epsilon"
    sampled["spec_confidence_age"] = segment["age_constraint"]["confidence"]
    sampled["spec_confidence_income"] = segment["income_constraint"]["confidence"]
    sampled["join_method"] = "band_filter"
    sampled["band_pool_size"] = pool_size
    sampled["replacement_sampling"] = replace
    sampled["income_jitter_applied"] = cfg.get("band_join", {}).get("income_jitter", {}).get("enabled", True)
    return sampled


# ── Step 5 — Emit Skeletons ───────────────────────────────────────────────────
# Records builder — combined DataFrame → write_skeletons format

def _build_records_s2(combined: pd.DataFrame, cfg: dict, schema_mode: str) -> list[dict]:
    join_features = cfg.get("epsilon", {}).get("join_features", [])
    payload_columns: dict = cfg.get("epsilon", {}).get("payload_columns", {})
    age_col = _jf_col(cfg, "age", "")
    if not age_col:
        logger.warning("No 'age' role found in join_features — skipping age filter")
    join_feature_roles = [jf["role"] for jf in join_features]

    records: list[dict] = []
    for _, row in combined.iterrows():
        demographic: dict = {}

        if age_col:
            age_val = row.get(age_col)
            if age_val is not None and pd.notna(age_val):
                try:
                    demographic["age"] = float(age_val)
                except (ValueError, TypeError):
                    pass

        income_val = row.get("income_numeric")
        if income_val is not None and pd.notna(income_val):
            demographic["income"] = float(income_val)

        gender_val = row.get("gender_str", "")
        if gender_val:
            demographic["gender"] = gender_val

        epsilon_raw: dict = {}
        for group_name, cols in payload_columns.items():
            group_data: dict = {}
            for col in cols:
                if col in combined.columns:
                    val = row.get(col)
                    group_data[col] = None if (val is None or pd.isna(val)) else val
            epsilon_raw[group_name] = group_data

        provenance = {
            "demographic_source": row.get("demographic_source", "third_party_fitted"),
            "epsilon_source": row.get("epsilon_source", "third_party_epsilon"),
            "join_method": row.get("join_method", "band_filter"),
            "join_features": join_feature_roles,
            "schema_mode": schema_mode,
            "ipf_weight": float(row.get("ipf_weight", 1.0)),
            "band_pool_size": row.get("band_pool_size"),
            "replacement_sampling": bool(row.get("replacement_sampling", False)),
            "income_jitter_applied": bool(row.get("income_jitter_applied", False)),
        }

        records.append({
            "segment_id": str(row.get("segment_id", "")),
            "provenance": provenance,
            "demographic": demographic,
            "epsilon_raw": epsilon_raw,
        })
    return records


# ── Main run() ────────────────────────────────────────────────────────────────

def run(cfg: dict, config_path: Path, args, output_dir: Path) -> None:
    import sys
    from shared.config_loader import load_config
    from shared.epsilon_loader import load_for_scenario2
    from shared.epsilon_source import load_epsilon_dataframe
    from shared.logger import get_logger
    from shared.skeleton_writer import write_skeletons

    log = get_logger("S2")

    spec_df = pd.read_csv(args.spec)
    log.info(f"Spec loaded: {spec_df.shape[0]} rows × {spec_df.shape[1]} columns")

    epsilon_raw_df = load_epsilon_dataframe(args.epsilon, args.epsilon_snowflake_table)
    log.info(f"Epsilon loaded: {epsilon_raw_df.shape[0]} rows × {epsilon_raw_df.shape[1]} columns")

    # ── Step 1/5: Schema negotiation ─────────────────────────────────────────
    log.stage(1, 5, "Schema negotiation (structural scan + LLM mapping)")

    if not getattr(args, "skip_schema_negotiation", False):
        scan_report = structural_scan(spec_df)
        log.info(f"Scanned {len(scan_report)} spec columns")
        confirmed_mapping = semantic_map(spec_df, scan_report, cfg, config_path)
        cfg = load_config(config_path)
        schema_mode = "negotiated"
        log.info(f"Mapping complete — {len(confirmed_mapping.get('ipf_constraints', []))} ipf_constraints, "
                 f"{len(confirmed_mapping.get('passthrough', []))} passthrough columns")
    else:
        spec_columns = cfg.get("s2", {}).get("spec_columns") or cfg.get("spec_columns")
        if not spec_columns:
            print("ERROR: --skip-schema-negotiation requires s2.spec_columns to be populated in config.yaml. "
                  "Run the pipeline without this flag first.", file=sys.stderr)
            raise SystemExit(1)
        confirmed_mapping = spec_columns
        schema_mode = "pre-configured"
        log.info("Schema negotiation skipped — using cached config")

    spec_df = apply_spec_mapping(spec_df, confirmed_mapping)
    log.info(f"Spec mapped — columns: {list(spec_df.columns)}")

    # ── Step 2/5: Parse spec + trim Epsilon ──────────────────────────────────
    log.stage(2, 5, "Parse segment spec and prepare Epsilon panel")

    segments = parse_spec(spec_df, confirmed_mapping, cfg)
    log.info(f"Parsed {len(segments)} segments")

    jitter_cfg = cfg.get("band_join", {}).get("income_jitter", {})
    jitter_rng = np.random.default_rng(cfg["sampling"]["random_state"]) if jitter_cfg.get("enabled", True) else None
    epsilon_df = load_for_scenario2(epsilon_raw_df, cfg, jitter_rng)
    log.info(f"Epsilon prepared: {epsilon_df.shape[0]} rows × {epsilon_df.shape[1]} columns")

    allocations = _compute_allocations(segments, args.n)
    log.info("N=%d allocated: " % args.n + "  ".join(f"{k}={v}" for k, v in allocations.items()))

    # ── Step 3/5: IPF ────────────────────────────────────────────────────────
    log.stage(3, 5, "IPF reweighting per segment")

    all_personas: list[pd.DataFrame] = []
    persona_counter = 0

    for segment in segments:
        seg_id = segment["segment_id"]
        n_seg = allocations[seg_id]

        weighted_df = run_ipf_s2(epsilon_df, segment, cfg)
        diag = weighted_df.attrs.get("ipf_diagnostics", {})
        log.info(f"Segment {seg_id}: pool={diag.get('pool_size','?')}  "
                 f"converged={diag.get('converged','?')}  iters={diag.get('iterations','?')}")

        # ── Step 4/5: Sample ─────────────────────────────────────────────────
        sampled = sample_segment(weighted_df, n_seg, segment, cfg, persona_counter)
        if len(sampled) > 0 and "replacement_sampling" in sampled.columns:
            diag["replacement_sampling"] = bool(sampled["replacement_sampling"].iloc[0])
        persona_counter += len(sampled)
        all_personas.append(sampled)
        log.info(f"Segment {seg_id}: sampled {len(sampled)} personas")

    log.stage(4, 5, "Combining segment samples (IPF + sample done)")

    combined = pd.concat(all_personas, ignore_index=True)
    log.info(f"Combined: {len(combined)} personas across {len(segments)} segments")

    # ── Step 5/5: Emit skeletons ─────────────────────────────────────────────
    log.stage(5, 5, "Emit skeleton records")

    records = _build_records_s2(combined, cfg, schema_mode)
    jsonl_path, csv_path = write_skeletons(records, "S2", output_dir, cfg)

    log.success(f"Done — {len(records)} skeletons written to {output_dir}")
    log.info(f"JSONL: {jsonl_path}")
    log.info(f"CSV:   {csv_path}")

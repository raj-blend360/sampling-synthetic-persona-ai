"""
shared/epsilon_loader.py — Epsilon panel loading for all three scenarios.

All column references come from cfg["epsilon"] — never hardcoded.

Public API:
  load_for_scenario1(df, cfg, crm_df) -> pd.DataFrame
  load_for_scenario2(df, cfg, rng)    -> pd.DataFrame
  load_for_scenario3(df, cfg, rng)    -> tuple[pd.DataFrame, dict]
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from shared.bracket_parser import parse_bracket, bracket_midpoint

logger = logging.getLogger(__name__)


# ── Shared internal utilities ─────────────────────────────────────────────────

def _keep_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Keep only columns declared in cfg["epsilon"]["join_features"] (by col name)
    and cfg["epsilon"]["payload_columns"] (all groups, all column lists).
    Warns on any configured column absent from df — does not crash.
    Returns a trimmed copy.
    """
    join_features: list[dict] = cfg["epsilon"].get("join_features", [])
    payload_groups: dict[str, list] = cfg["epsilon"].get("payload_columns", {})

    needed: list[str] = []
    for jf in join_features:
        col = jf["col"]
        if col not in needed:
            needed.append(col)
    for group_cols in payload_groups.values():
        for col in group_cols:
            if col not in needed:
                needed.append(col)

    available = set(df.columns)
    keep_cols: list[str] = []
    for col in needed:
        if col in available:
            keep_cols.append(col)
        else:
            logger.warning(
                "Epsilon column '%s' configured but not found in file — skipping", col
            )

    return df[keep_cols].copy()


def _parse_gender(series: pd.Series) -> pd.Series:
    """
    Normalise GENDER column to "M" / "F" / None.
    Handles numeric codes (1.0=M, 2.0=F) and string variants.
    """
    def _parse_one(v):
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

    return series.map(_parse_one)


def _apply_transform(series: pd.Series, transform: str) -> pd.Series:
    """
    Apply a named transform to an Epsilon column for numeric comparison:
      "direct"           — pd.to_numeric coercion
      "band_to_midpoint" — uses bracket_parser.bracket_midpoint
      "binary_encode"    — maps two-value categorical to 0/1
    Returns float Series; unparseable values become NaN.
    """
    if transform == "band_to_midpoint":
        # First try plain numeric coercion — some datasets store income as integers
        as_numeric = pd.to_numeric(series, errors="coerce")
        if as_numeric.notna().mean() >= 0.5:
            return as_numeric
        parsed = series.map(lambda v: bracket_midpoint(str(v)) if pd.notna(v) else np.nan)
        n_parsed = parsed.notna().sum()
        n_total = series.notna().sum()
        if n_parsed == 0:
            logger.warning(
                "band_to_midpoint: could not parse any values — sample: %s",
                series.dropna().astype(str).head(3).tolist(),
            )
            return parsed
        if n_parsed < n_total:
            logger.warning("band_to_midpoint: %d/%d values could not be parsed", n_total - n_parsed, n_total)
        return parsed.fillna(parsed.median())

    if transform == "binary_encode":
        unique_vals = sorted(series.dropna().astype(str).unique())
        if len(unique_vals) == 2:
            return series.astype(str).map({unique_vals[0]: 0.0, unique_vals[1]: 1.0})
        return pd.to_numeric(series, errors="coerce")

    # "direct" or anything else
    return pd.to_numeric(series, errors="coerce")


# ── Scenario 1 ────────────────────────────────────────────────────────────────

def load_for_scenario1(df: pd.DataFrame, cfg: dict, crm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Trim Epsilon to needed columns, then filter rows to the CRM's demographic
    range on each join feature declared in cfg["epsilon"]["join_features"].

    For each join feature with type="numeric":
      - Apply the feature's transform (via _apply_transform)
      - Filter Epsilon rows to [crm_min, crm_max] of the CRM column (role = internal name)
      - If filtering would produce 0 rows, skip that filter with a warning

    """
    join_features: list[dict] = cfg["epsilon"].get("join_features", [])

    result = _keep_columns(df, cfg)
    logger.info("Epsilon S1: %d rows, %d columns before demographic filter", len(result), len(result.columns))
    print(f"  Epsilon panel: {len(result):,} rows before demographic filter")

    for jf in join_features:
        if jf.get("type") != "numeric":
            continue

        eps_col = jf["col"]
        crm_col = jf["role"]  # internal CRM column name after apply_transforms
        transform = jf.get("transform", "direct")

        if eps_col not in result.columns:
            continue
        if crm_col not in crm_df.columns:
            continue

        eps_numeric = _apply_transform(result[eps_col], transform)

        if eps_numeric.isna().all():
            logger.warning(
                "Skipping demographic filter on '%s': all NaN after transform", eps_col
            )
            continue

        crm_numeric = pd.to_numeric(crm_df[crm_col], errors="coerce").dropna()
        if crm_numeric.empty:
            continue

        crm_min, crm_max = crm_numeric.min(), crm_numeric.max()
        before = len(result)
        mask = (eps_numeric >= crm_min) & (eps_numeric <= crm_max)
        candidate = result[mask]

        if candidate.empty:
            logger.warning(
                "Demographic filter on '%s' [%.0f-%.0f] would remove all rows — skipping",
                eps_col, crm_min, crm_max,
            )
            continue

        result = candidate.reset_index(drop=True)
        logger.info(
            "Filtered Epsilon on %s [%.0f-%.0f]: %d -> %d rows",
            eps_col, crm_min, crm_max, before, len(result),
        )

    print(f"  Epsilon panel: {len(result):,} rows after demographic filter")
    return result


# ── Scenario 2 ────────────────────────────────────────────────────────────────

def load_for_scenario2(
    df: pd.DataFrame, cfg: dict, rng: np.random.Generator | None
) -> pd.DataFrame:
    """
    Trim Epsilon to needed columns, then for each numeric join feature:
      - Add a {role}_numeric column using bracket_parser.parse_bracket
      - Apply income jitter within bracket bounds if cfg["band_join"]["income_jitter"]["enabled"]
    Also adds gender_str for the gender join feature.

    Per-segment filtering happens later in the IPF step.

    """
    join_features: list[dict] = cfg["epsilon"].get("join_features", [])
    jitter_cfg = cfg.get("band_join", {}).get("income_jitter", {})
    jitter_enabled: bool = jitter_cfg.get("enabled", True)
    rounding: int = int(jitter_cfg.get("rounding", 1000))
    open_bracket_cap: float = float(jitter_cfg.get("open_bracket_cap", 50_000))

    result = _keep_columns(df, cfg)
    print(f"  Epsilon trimmed: {len(df.columns)} columns -> {len(result.columns)} columns kept")

    for jf in join_features:
        eps_col = jf["col"]
        role = jf["role"]
        transform = jf.get("transform", "direct")
        jf_type = jf.get("type", "numeric")

        if jf_type == "nominal" and role == "gender":
            if eps_col in result.columns:
                result["gender_str"] = _parse_gender(result[eps_col])
            else:
                logger.warning("gender col '%s' not in Epsilon — gender_str will be None", eps_col)
                result["gender_str"] = None
            continue

        if jf_type != "numeric":
            continue

        if eps_col not in result.columns:
            logger.warning(
                "join feature col '%s' not in Epsilon — %s_numeric will be NaN", eps_col, role
            )
            result[f"{role}_numeric"] = np.nan
            continue

        if transform == "band_to_midpoint":
            if jitter_enabled and rng is not None:
                def _jitter(val, _rng=rng, _rnd=rounding, _cap=open_bracket_cap):
                    if pd.isna(val):
                        return None
                    try:
                        lo, hi = parse_bracket(str(val), _cap)
                    except Exception:
                        return bracket_midpoint(str(val), _cap)
                    if lo >= hi:
                        return float(lo)
                    raw = _rng.uniform(lo, hi)
                    rounded = round(raw / _rnd) * _rnd
                    return float(max(lo, min(hi, rounded)))
                parsed = result[eps_col].map(_jitter)
                mode_label = f"jittered (rounding={rounding})"
            else:
                parsed = result[eps_col].map(
                    lambda v: bracket_midpoint(str(v), open_bracket_cap) if pd.notna(v) else np.nan
                )
                mode_label = "midpoint"
        else:
            parsed = pd.to_numeric(result[eps_col], errors="coerce")
            mode_label = "direct"

        n_fail = parsed.isna().sum()
        if n_fail:
            logger.warning(
                "%s_numeric (%s): %d/%d values could not be parsed from '%s'",
                role, mode_label, n_fail, len(parsed), eps_col,
            )
        result[f"{role}_numeric"] = parsed

    # Ensure income_numeric alias for backward compat with IPF step
    income_jf = next((jf for jf in join_features if jf.get("role") == "income"), None)
    if income_jf and "income_numeric" not in result.columns:
        role_col = f"{income_jf['role']}_numeric"
        if role_col in result.columns:
            result["income_numeric"] = result[role_col]

    print(
        f"  income_numeric: {result['income_numeric'].notna().sum():,}/{len(result):,} rows parsed"
        if "income_numeric" in result.columns else "  income_numeric: not available"
    )
    return result


# ── Scenario 3 ────────────────────────────────────────────────────────────────

def load_for_scenario3(
    df: pd.DataFrame, cfg: dict, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict]:
    """
    Apply hard_filters from cfg["s3"]["hard_filters"] to the Epsilon panel,
    widened by cfg["band_join"]["soft_constraint_multiplier"].
    Add income_numeric column using bracket_parser.parse_bracket.

    For each hard filter, resolve which join feature's col and transform to use
    by matching the filter's epsilon_col to join_features entries in cfg["epsilon"].

    Returns (filtered_df, filter_meta).
    """
    hard_filters: dict = cfg.get("s3", {}).get("hard_filters", {})
    band_cfg: dict = cfg.get("band_join", {})
    multiplier: float = band_cfg.get("soft_constraint_multiplier", 1.5)
    min_pool_size: int = band_cfg.get("min_pool_size", 50)
    jitter_cfg = band_cfg.get("income_jitter", {})
    open_bracket_cap: float = float(jitter_cfg.get("open_bracket_cap", 50_000))

    join_features: list[dict] = cfg.get("epsilon", {}).get("join_features", [])

    # Build lookup: epsilon_col -> join_feature entry
    jf_by_col: dict[str, dict] = {jf["col"]: jf for jf in join_features}

    if not hard_filters:
        logger.warning("load_for_scenario3: hard_filters is empty — full Epsilon panel used")

    # Find income column from hard_filters matched to join_features
    income_col = _find_income_col_s3(hard_filters, jf_by_col)

    # Add income_numeric column
    if income_col and income_col in df.columns:
        df = df.copy()
        df["income_numeric"] = df[income_col].map(
            lambda v: bracket_midpoint(str(v), open_bracket_cap) if pd.notna(v) and str(v).strip() else np.nan
        )
    elif "income_numeric" not in df.columns:
        income_jf = next((jf for jf in join_features if jf.get("role") == "income"), None)
        if income_jf:
            fallback_col = income_jf["col"]
            if fallback_col in df.columns:
                df = df.copy()
                df["income_numeric"] = df[fallback_col].map(
                    lambda v: bracket_midpoint(str(v), open_bracket_cap) if pd.notna(v) and str(v).strip() else np.nan
                )
        else:
            logger.warning(
                "load_for_scenario3: no income role found in join_features — income_numeric column not added"
            )

    mask = pd.Series(True, index=df.index)
    original_bounds: dict = {}
    widened_bounds: dict = {}

    for filter_name, flt in hard_filters.items():
        epsilon_col = flt.get("epsilon_col")
        ftype = flt.get("type")

        if not epsilon_col:
            logger.warning("load_for_scenario3: filter '%s' has no epsilon_col — skipped", filter_name)
            continue

        is_income_filter = (epsilon_col == income_col) and income_col is not None
        filter_col = "income_numeric" if is_income_filter else epsilon_col

        if filter_col not in df.columns:
            logger.warning("load_for_scenario3: column '%s' not in Epsilon — filter '%s' skipped", filter_col, filter_name)
            continue

        lo_orig = flt.get("lower")
        hi_orig = flt.get("upper")
        original_bounds[filter_name] = {"lower": lo_orig, "upper": hi_orig}

        if ftype == "exact":
            val = flt.get("value")
            mask &= df[filter_col] == val
            widened_bounds[filter_name] = {"lower": None, "upper": None, "value": val}
            continue

        new_lo, new_hi = _widen_bounds(flt, multiplier)
        widened_bounds[filter_name] = {"lower": new_lo, "upper": new_hi}

        logger.info(
            "load_for_scenario3: %-15s  orig=[%s, %s]  widened=[%s, %s]  col=%s",
            filter_name,
            lo_orig, hi_orig,
            f"{new_lo:.1f}" if new_lo is not None else "—",
            f"{new_hi:.1f}" if new_hi is not None else "—",
            filter_col,
        )

        series = pd.to_numeric(df[filter_col], errors="coerce")

        if ftype == "range":
            if new_lo is not None and new_hi is not None:
                mask &= series.between(new_lo, new_hi)
        elif ftype == "lower_bound":
            if new_lo is not None:
                mask &= series >= new_lo
        elif ftype == "upper_bound":
            if new_hi is not None:
                mask &= series <= new_hi

    pool_df = df[mask].copy()

    # Drop records with missing age if age soft target is set
    soft_targets: dict = cfg.get("s3", {}).get("soft_targets", {})
    age_col = _find_age_col_s3(pool_df, jf_by_col)
    if soft_targets.get("age_mean") is not None and age_col:
        before = len(pool_df)
        age_mask = pd.to_numeric(pool_df[age_col], errors="coerce").notna()
        pool_df = pool_df[age_mask].copy()
        dropped = before - len(pool_df)
        if dropped > 0:
            logger.info(
                "load_for_scenario3: dropped %d records with missing %s (age_mean soft target active)",
                dropped, age_col,
            )

    pool_size = len(pool_df)
    thin_pool_warning = False
    replacement_sampling = False

    if pool_size == 0:
        raise RuntimeError(
            "No Epsilon records matched the extracted filters. "
            "Widen the query in config.yaml or check that the Epsilon file covers this demographic."
        )
    elif 0 < pool_size < min_pool_size:
        replacement_sampling = True
        thin_pool_warning = True
        logger.warning(
            "Thin pool: only %d Epsilon records matched. Sampling will use replacement.", pool_size
        )
        print(
            f"  WARNING: Thin pool — only {pool_size} Epsilon records matched. "
            "Sampling with replacement."
        )
    else:
        logger.info("load_for_scenario3: pool_size=%d", pool_size)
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


def _widen_bounds(flt: dict, multiplier: float) -> tuple[float | None, float | None]:
    """Apply soft_constraint_multiplier to a filter's numeric bounds."""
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
        half = lo * (multiplier - 1.0) / 2.0
        return lo - half, None

    if ftype == "upper_bound" and hi is not None:
        half = hi * (multiplier - 1.0) / 2.0
        return None, hi + half

    return lo, hi


def _find_income_col_s3(hard_filters: dict, jf_by_col: dict) -> str | None:
    """Find the income Epsilon column from hard_filters matched to join_features by role."""
    for flt in hard_filters.values():
        col = flt.get("epsilon_col", "")
        if col in jf_by_col and jf_by_col[col].get("role") == "income":
            return col
    # Fallback: name-based heuristic
    for flt in hard_filters.values():
        col = flt.get("epsilon_col", "")
        if "INCOME" in col.upper() or "ADV_TGT" in col.upper():
            return col
    return None


def _find_age_col_s3(pool_df: pd.DataFrame, jf_by_col: dict) -> str | None:
    """Find the age column from join_features or by name heuristic."""
    for col, jf in jf_by_col.items():
        if jf.get("role") == "age" and col in pool_df.columns:
            return col
    if "INDIVIDUAL_EXACT_AGE" in pool_df.columns:
        return "INDIVIDUAL_EXACT_AGE"
    for col in pool_df.columns:
        if "EXACT_AGE" in col.upper() or col.upper() == "AGE":
            return col
    return None

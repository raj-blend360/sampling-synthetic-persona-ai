"""
shared/skeleton_writer.py — Standard skeleton schema writer.

The only place in the entire codebase that writes to the output directory.

Public API:
  write_skeletons(records, scenario, output_dir, cfg) -> (jsonl_path, csv_path)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

def _build_epsilon_section(epsilon_raw: dict, payload_columns: dict) -> dict:
    """
    Build the grouped epsilon section from epsilon_raw.

    Always includes all groups from payload_columns as keys, even if empty.
    epsilon_raw is keyed by group_name; each value is a dict of col->value.
    """
    eps_section: dict = {}
    for group_name in payload_columns:
        group_data = epsilon_raw.get(group_name, {})
        eps_section[group_name] = {k: v for k, v in group_data.items()} if group_data else {}
    return eps_section


def _compute_missing_fields(demographic: dict, expected_fields: list[str]) -> list[str]:
    """Return expected demographic field names that are absent from the dict."""
    return [f for f in expected_fields if f not in demographic]


def write_skeletons(
    records: list[dict],
    scenario: str,
    output_dir: Path,
    cfg: dict,
) -> tuple[Path, Path]:
    """
    Accepts a list of internal per-persona dicts and writes:
      outputs/skeleton.jsonl  — one JSON object per line
      outputs/skeleton.csv    — flat wide table

    Returns (jsonl_path, csv_path).

    Each dict in `records` must have:
      - segment_id: str
      - provenance: dict (keys matching data_provenance schema)
      - demographic: dict (only present fields)
      - epsilon_raw: dict[group_name -> dict[col -> value]]

    Normalises, assigns persona_ids, stamps scenario + timestamp.
    Derives epsilon group structure from cfg["epsilon"]["payload_columns"].
    """
    output_cfg = cfg.get("output", {})
    jsonl_filename = output_cfg.get("jsonl_filename", "skeleton.jsonl")
    csv_filename = output_cfg.get("csv_filename", "skeleton.csv")
    expected_demo_fields: list[str] = output_cfg.get(
        "expected_demo_fields", ["age", "income", "gender", "education", "tenure_yr", "products"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / jsonl_filename
    csv_path = output_dir / csv_filename

    payload_columns: dict = cfg.get("epsilon", {}).get("payload_columns", {})
    join_features: list[dict] = cfg.get("epsilon", {}).get("join_features", [])
    join_feature_roles = [jf["role"] for jf in join_features]

    generated_at = datetime.now(timezone.utc).isoformat()
    skeletons: list[dict] = []

    for i, record in enumerate(records):
        persona_id = f"P-{i + 1:04d}"

        demographic = record.get("demographic", {})
        epsilon_raw = record.get("epsilon_raw", {})
        provenance_in = record.get("provenance", {})

        # Build data_provenance — merge caller-supplied provenance with config-derived fields
        data_provenance = {
            "demographic_source": provenance_in.get("demographic_source", "unknown"),
            "epsilon_source": provenance_in.get("epsilon_source", "third_party_epsilon"),
            "join_method": provenance_in.get("join_method", "band_filter"),
            "join_features": provenance_in.get("join_features", join_feature_roles),
            "schema_mode": provenance_in.get("schema_mode", "unknown"),
            "ipf_weight": provenance_in.get("ipf_weight"),
            "band_pool_size": provenance_in.get("band_pool_size"),
            "replacement_sampling": provenance_in.get("replacement_sampling", False),
            "income_jitter_applied": provenance_in.get("income_jitter_applied", False),
        }

        epsilon_section = _build_epsilon_section(epsilon_raw, payload_columns)
        missing_fields = _compute_missing_fields(demographic, expected_demo_fields)

        skeleton = {
            "persona_id": persona_id,
            "scenario": scenario,
            "segment_id": record.get("segment_id", ""),
            "data_provenance": data_provenance,
            "demographic": demographic,
            "epsilon": epsilon_section,
            "missing_fields": missing_fields,
            "generated_at": generated_at,
        }
        skeletons.append(skeleton)

    # ── Write skeleton.jsonl ──────────────────────────────────────────────────
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for skeleton in skeletons:
            fh.write(json.dumps(skeleton) + "\n")

    logger.info("skeleton.jsonl written: %s (%d records)", jsonl_path, len(skeletons))

    # ── Write skeleton.csv ────────────────────────────────────────────────────
    csv_rows: list[dict] = []
    for skeleton in skeletons:
        row: dict = {
            "persona_id": skeleton["persona_id"],
            "scenario": skeleton["scenario"],
            "segment_id": skeleton["segment_id"],
        }

        # Provenance — flat
        prov = skeleton["data_provenance"]
        row["demographic_source"] = prov.get("demographic_source", "")
        row["epsilon_source"] = prov.get("epsilon_source", "")
        row["join_method"] = prov.get("join_method", "")
        row["join_features"] = "|".join(prov.get("join_features") or [])
        row["schema_mode"] = prov.get("schema_mode", "")
        row["ipf_weight"] = prov.get("ipf_weight")
        row["band_pool_size"] = prov.get("band_pool_size")
        row["replacement_sampling"] = prov.get("replacement_sampling")
        row["income_jitter_applied"] = prov.get("income_jitter_applied")

        # Demographic — demo_{field}
        for field, val in skeleton["demographic"].items():
            if field == "products" and isinstance(val, list):
                row[f"demo_{field}"] = "|".join(val)
            else:
                row[f"demo_{field}"] = val

        # Epsilon — eps_{group}_{col}
        for group_name, group_data in skeleton["epsilon"].items():
            if isinstance(group_data, dict):
                for col, val in group_data.items():
                    row[f"eps_{group_name}_{col}"] = val

        row["missing_fields"] = "|".join(skeleton.get("missing_fields", []))
        row["generated_at"] = skeleton["generated_at"]

        csv_rows.append(row)

    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8")
    logger.info("skeleton.csv written: %s (%d rows)", csv_path, len(csv_rows))

    return jsonl_path, csv_path

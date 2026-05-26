# Synthetic Studio — Unified Sampling Pipeline

`sampling_strategy` is the unified entry point for all three Synthetic Studio sampling scenarios. 
## Three Scenarios

| Scenario | Client Input | Method | Output |
|----------|--------------|--------|--------|
| **S1** | Individual-level CRM data | Band join against Epsilon | One skeleton per CRM record |
| **S2** | Aggregate segment specs | IPF reweighting per segment | N personas distributed across segments |
| **S3** | Free-text target description | LLM-extracted constraints + band filter + IPF | N personas from filtered Epsilon pool |

## Setup

```bash
cd sampling_strategy
pip install -r requirements.txt
cp .env.example .env
# Edit .env — set LLM_PROVIDER and LLM_MODEL, and your API keys
```

## Configuration

`config.yaml` is the only file you need to edit. The key settings are:

- **`scenario:`** — Set to `s1`, `s2`, or `s3` to control which pipeline runs
- **`llm:`** — LLM provider and model (shared across all scenarios)
- **`epsilon.join_features:`** — Epsilon columns that define the join dimensions
- **`epsilon.payload_columns:`** — Epsilon columns that appear in the skeleton output
- **`band_join:`** — Tolerance and filtering parameters (shared)
- **`ipf:`** — IPF reweighting configuration (shared)
- **`query.raw:`** — (S3 only) Free-text description of the target audience; consumed by Step 1 LLM extraction
- **Scenario namespaces:** `s1.crm_columns`, `s2.spec_columns`, `s3.hard_filters` are LLM write-back caches — populated automatically on first run, not user-edited

### Configuring Join Features

The `epsilon.join_features` list controls which Epsilon columns are used for matching and how they're interpreted. Each join feature has:

- **`col`** — Epsilon column name (e.g., `INDIVIDUAL_EXACT_AGE`)
- **`role`** — Semantic name for this dimension (e.g., `age`, `income`, `gender`)
- **`type`** — Data type: `numeric`, `nominal`, or `ordinal`
- **`transform`** — How to convert the Epsilon value: `direct`, `band_to_midpoint`, or `binary_encode`
- **`tolerance`** — Matching window parameters (e.g., `absolute: 5` for ±5 year age bands)

**Example:** To swap gender for education as a join dimension, replace:

```yaml
epsilon:
  join_features:
    - col: INDIVIDUAL_EXACT_AGE
      role: age
      type: numeric
      transform: direct
      tolerance:
        absolute: 5
        range_slack: 2

    - col: ADV_TGT_INCOME_30
      role: income
      type: numeric
      transform: band_to_midpoint
      tolerance:
        percentage: 0.15
        range_slack_pct: 0.05

    # Replace this:
    # - col: GENDER
    #   role: gender
    #   ...

    # With this:
    - col: ADV_HH_EDU_ENH
      role: education
      type: ordinal
      transform: direct
      tolerance:
        percentage: 0.10
```

**No code changes required.** The pipeline will automatically use the new join features.

### Configuring Payload Columns

The `epsilon.payload_columns` dict controls which Epsilon columns appear in the skeleton output. These are grouped by purpose (digital behavior, financial products, lifestyle, etc.) for clarity in Phase 2.

**Example:** To add an insurance product group:

```yaml
epsilon:
  payload_columns:
    digital_behaviour:
      - MT_MOBILE_BANKING_USERS
      - MT_WEEKLY_ONLINE_BANKERS

    insurance:                                # ← New group
      - MT_MULTI_POLICY_INSURANCE_OWNERS
      - MT_AUTO_INSURANCE_AGENT_SOLD
      - MT_HOMEOWNERS_INSURANCE_PROBABLE

    financial_behaviour:
      - MT_DEBIT_CARD_USER
      - MT_REWARDS_CARD_CASH_BACK_USER
      # ... etc
```

**No code changes required.** The new columns will automatically appear in `skeleton.jsonl` and `skeleton.csv`.

## Running

Input file paths are always supplied via CLI flags — they are not stored in `config.yaml`. The
`--config` flag defaults to `config.yaml` alongside `main.py` and can be omitted if using the
default location.

**Scenario 1 — CRM band join:**
```bash
# First run — triggers LLM schema negotiation
python main.py --crm data/crm_export.csv --epsilon data/epsilon_panel.csv

# Repeat runs with same client — skip LLM, use cached s1.crm_columns from config.yaml
python main.py --crm data/crm_export.csv --epsilon data/epsilon_panel.csv \
  --skip-schema-negotiation
```

**Scenario 2 — Segment spec IPF:**
```bash
# First run
python main.py --spec data/segment_spec.csv --epsilon data/epsilon_panel.csv --n 100

# Repeat runs
python main.py --spec data/segment_spec.csv --epsilon data/epsilon_panel.csv --n 100 \
  --skip-schema-negotiation
```

**Scenario 3 — Free-text query:**
```bash
# First run — LLM reads query.raw from config.yaml and the Epsilon dictionary
python main.py --epsilon data/epsilon_panel.csv --dictionary data/epsilon_dictionary.xlsx --n 50

# Repeat runs
python main.py --epsilon data/epsilon_panel.csv --dictionary data/epsilon_dictionary.xlsx --n 50 \
  --skip-schema-negotiation
```

**Using a non-default config file:**
```bash
python main.py --config path/to/other_config.yaml --crm data/crm.csv --epsilon data/eps.csv
```


### Epsilon Source Options (CSV or Snowflake)

You can now provide Epsilon input using either:
- `--epsilon <path/to/file.csv>`
- `--epsilon-snowflake-table <DB.SCHEMA.TABLE>`

Use **exactly one** of these flags per run.

When using Snowflake, credentials/config must come from environment variables (best practice):

```bash
export SNOWFLAKE_ACCOUNT=...
export SNOWFLAKE_USER=...
export SNOWFLAKE_PASSWORD=...
export SNOWFLAKE_WAREHOUSE=...
export SNOWFLAKE_DATABASE=...
export SNOWFLAKE_SCHEMA=...
# Optional
export SNOWFLAKE_ROLE=...
```

Example:
```bash
python main.py --epsilon-snowflake-table PROD_DB.MART.EPSILON_PANEL --dictionary data/epsilon_dictionary.xlsx --n 50
```

## Understanding the Output

Two files are always written to `outputs/`:

- **`skeleton.jsonl`** — Primary output for Phase 2. One JSON object per persona. Each line is a complete skeleton record.
- **`skeleton.csv`** — Flat wide table for spreadsheet inspection and analytics.

### Skeleton Record Schema

```json
{
  "persona_id": "P-0001",
  "scenario": "S1",
  "segment_id": "CRM_12345",
  "data_provenance": {
    "demographic_source": "third_party_fitted",
    "epsilon_source": "third_party_epsilon",
    "join_method": "band_filter",
    "join_features": ["age", "income", "gender"],
    "schema_mode": "negotiated",
    "ipf_weight": 1.237500,
    "band_pool_size": 487,
    "replacement_sampling": false,
    "income_jitter_applied": true
  },
  "demographic": {
    "age": 42,
    "income": 127500,
    "gender": "F"
  },
  "epsilon": {
    "digital_behaviour": {
      "MT_MOBILE_BANKING_USERS": "Present",
      "MT_WEEKLY_ONLINE_BANKERS": "Blank"
    },
    "financial_behaviour": {
      "MT_DEBIT_CARD_USER": "Yes",
      "MT_REWARDS_CARD_CASH_BACK_USER": "Yes"
    },
    "wealth_signals": {
      "WEALTH_RESOURCES": "Upper",
      "NET_WORTH_TIERS": "$500K-$999K"
    }
  },
  "missing_fields": ["education", "tenure_yr", "products"],
  "generated_at": "2025-12-15T14:32:51Z"
}
```

### Sections Explained

- **`demographic`** — Factual demographic attributes from CRM (S1) or Epsilon (S2/S3). Immutable facts that Phase 2 will not override.

- **`epsilon`** — Behavioral and lifestyle overlays from the Epsilon panel, grouped by purpose (digital_behaviour, wealth_signals, etc.) as declared in `config.yaml` under `epsilon.payload_columns`. Provides background context for Phase 2 enrichment.

- **`data_provenance`** — Complete record of:
  - Where each attribute came from (CRM, Epsilon, fitted/IPF-reweighted)
  - Which join features were active (age, income, gender, etc.)
  - Whether the record was IPF-weighted and with what weight
  - Pool size and sampling method (replacement or not)
  - Whether income jitter was applied
  - Schema mode (negotiated vs. pre-configured)
  - **Phase 2 uses this to distinguish factual attributes from inferred ones.**

- **`missing_fields`** — Demographic fields absent from the skeleton that Phase 2 will generate. Typically: education, tenure, product ownership, lifestyle codes, etc.

- **`generated_at`** — UTC timestamp when the skeleton was created.

## What Happens at Each Step

### Scenario 1 — CRM Band Join

```
[S1 | Step 1/5] Schema negotiation — maps CRM columns to internal field names (LLM, first run only)
[S1 | Step 2/5] CRM profile — builds per-column distribution summary for tolerance calibration
[S1 | Step 3/5] Epsilon trim — filters Epsilon panel to CRM demographic range via join_features
[S1 | Step 4/5] Band join — matches each CRM record to Epsilon records within tolerance bands
[S1 | Step 5/5] Emit skeletons — writes skeleton.jsonl and skeleton.csv
```

### Scenario 2 — Segment Spec IPF

```
[S2 | Step 1/5] Schema negotiation — maps segment spec columns to internal roles (LLM, first run only)
[S2 | Step 2/5] Parse segment spec — reads proportions and constraints per segment; prepares Epsilon panel (numeric columns from join_features)
[S2 | Step 3/5] IPF reweighting per segment — filters Epsilon to each segment's demographic window, then runs IPF + sampling
[S2 | Step 4/5] Combining segment samples — concatenates all per-segment samples into final combined DataFrame
[S2 | Step 5/5] Emit skeletons — writes skeleton.jsonl and skeleton.csv
```

### Scenario 3 — Free-Text Query

```
[S3 | Step 1/5] Schema negotiation — LLM reads query + Epsilon dictionary, extracts hard_filters (first run only)
[S3 | Step 2/5] Band filter — filters Epsilon to records matching hard_filters; widens bounds by soft_constraint_multiplier
[S3 | Step 3/5] IPF reweighting — weights Epsilon toward soft_targets (age_mean, income_mean)
[S3 | Step 4/5] Sample + diversity check — draws N personas, checks unique source ratio and diversity metrics
[S3 | Step 5/5] Emit skeletons — writes skeleton.jsonl and skeleton.csv
```

## First Run vs Repeat Runs

**First run:**
- Schema negotiation step (0b) calls the LLM once
- LLM results (column mappings, constraints) are written back to `config.yaml` under the scenario namespace
  - S1: `cfg["s1"]["crm_columns"]`
  - S2: `cfg["s2"]["spec_columns"]`
  - S3: `cfg["s3"]["hard_filters"]` + `cfg["s3"]["soft_targets"]`
- Adds a report to `outputs/schema_negotiation_report.txt`

**Repeat runs with same client:**
- Pass `--skip-schema-negotiation` to bypass the LLM call
- Step 1 still logs but exits immediately after loading the cached mapping from `config.yaml`; the pipeline then proceeds with steps 2–5 unchanged

**New client or changed column names:**
- Run without `--skip-schema-negotiation` to re-negotiate
- LLM will re-map columns and overwrite the cached results

## Output Goes to Phase 2

`skeleton.jsonl` is the handoff artifact to Synthetic Studio Phase 2 (LLM enrichment pipeline).

Phase 2 reads each skeleton and:
1. **Uses `missing_fields`** to know which demographic/behavioral fields to generate (education, products, etc.)
2. **Uses `data_provenance`** to distinguish:
   - Factual attributes (never overridden, used as constraints)
   - Inferred attributes (filled in with consistency-checked values)
   - IPF-weighted records (used to guide population realism)
3. **Uses `epsilon`** group as behavioral cues that guide:
   - Personality traits and communication style
   - Financial engagement and risk profile
   - Lifestyle and product interests
   - Backstory plausibility

The `demographic` section is always factual and never modified by Phase 2. The `epsilon` section provides semantic grounding for the enrichment.

---

## Implementation Notes

**Preserve all business logic exactly.** Do not simplify or optimize when porting — the goal is consolidation, not refactoring. If the original step has edge case handling, keep it.

**`bracket_parser` is the single source of truth for income parsing.** Replace every local `_band_midpoint`, `_parse_bound`, or `parse_income_bracket_bounds` with:
```python
from shared.bracket_parser import parse_bracket, bracket_midpoint
```

**`config_loader` handles all YAML I/O.** No inline `yaml.safe_load` / `yaml.dump` anywhere in `scenarios/` — always:
```python
from shared.config_loader import load_config, save_config, update_config
```

**`skeleton_writer` is the only place that writes to `outputs/`.** No `pd.to_csv` or `json.dumps` to output paths in `scenarios/` — always call:
```python
from shared.skeleton_writer import write_skeletons
```

**All stage output goes through `shared.logger`.** No bare `print()` for progress in `scenarios/` — use:
```python
from shared.logger import get_logger
log = get_logger("S1")  # or S2, S3
log.stage(step, total, "message")
log.info("message")
log.warning("message")
log.success("message")
```

**No hardcoded Epsilon column names in pipeline logic.** Every reference to a specific Epsilon column (`INDIVIDUAL_EXACT_AGE`, `ADV_TGT_INCOME_30`, `GENDER`, etc.) must be resolved at runtime from:
- `cfg["epsilon"]["join_features"]` — for join columns
- `cfg["epsilon"]["payload_columns"]` — for output columns

The pipeline must work correctly if the user changes these lists in `config.yaml`.

**The `scenario` key in config is the single routing switch.** `main.py` reads it and dispatches to the correct scenario module. Scenario modules do not know about each other.

**Config is scenario-namespaced.** Scenario-specific settings live under `cfg["s1"]`, `cfg["s2"]`, `cfg["s3"]`. Shared settings live under `cfg["epsilon"]`, `cfg["band_join"]`, `cfg["ipf"]`, `cfg["llm"]`.

**`outputs/skeleton.jsonl` is always the output filename**, regardless of scenario. Never write to scenario-specific filenames.

**Step 0b writes back to config under the scenario namespace:**
- S1 writes to `cfg["s1"]["crm_columns"]`
- S2 writes to `cfg["s2"]["spec_columns"]`
- S3 writes to `cfg["s3"]["hard_filters"]` and `cfg["s3"]["soft_targets"]`

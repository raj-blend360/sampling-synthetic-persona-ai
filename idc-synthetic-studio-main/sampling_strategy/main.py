"""
Synthetic Studio — Unified Sampling Pipeline Entry Point

Routes to the correct scenario (S1, S2, or S3) based on config.yaml's `scenario:` key.

Usage:
  S1 — CRM band-join:
    python main.py --crm crm_data.csv --epsilon epsilon_panel.csv
                  [--skip-schema-negotiation] [--config config.yaml]

  S2 — Segment spec IPF:
    python main.py --spec segment_spec.csv --epsilon epsilon_panel.csv --n 100
                  [--skip-schema-negotiation] [--config config.yaml]

  S3 — Free-text query:
    python main.py --epsilon epsilon_panel.csv --dictionary epsilon_data_dictionary.xlsx --n 50
                  [--skip-schema-negotiation] [--config config.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from shared.config_loader import load_config
from shared.logger import setup_logging


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Synthetic Studio — Unified Sampling Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "S1: python main.py --crm crm.csv --epsilon epsilon.csv\n"
            "S2: python main.py --spec spec.csv --epsilon epsilon.csv --n 100\n"
            "S3: python main.py --epsilon epsilon.csv --dictionary dict.xlsx --n 50\n"
        ),
    )
    parser.add_argument("--config", default=None, metavar="CONFIG_FILE",
                        help="Path to config.yaml (default: config.yaml alongside main.py)")
    parser.add_argument("--output-dir", default=None, metavar="DIR",
                        help="Output directory (default: outputs/ alongside main.py)")
    # S1
    parser.add_argument("--crm", metavar="CRM_FILE", help="[S1] CRM CSV file")
    # S2
    parser.add_argument("--spec", metavar="SPEC_FILE", help="[S2] Segment spec CSV file")
    parser.add_argument("--n", type=int, metavar="N", help="[S2/S3] Total number of personas to generate")
    # S3
    parser.add_argument("--dictionary", metavar="DICT_FILE", help="[S3] Epsilon data dictionary xlsx file")
    # Common
    parser.add_argument("--epsilon", metavar="EPSILON_FILE", help="Epsilon panel CSV file (all scenarios)")
    parser.add_argument("--epsilon-snowflake-table", metavar="DB.SCHEMA.TABLE",
                        help="Snowflake table to use as Epsilon input (all scenarios)")
    parser.add_argument("--skip-schema-negotiation", action="store_true",
                        help="Skip LLM schema negotiation and use cached config")
    return parser.parse_args(argv)


def _validate_s1(args: argparse.Namespace) -> None:
    missing = []
    if not args.crm:
        missing.append("--crm")
    if not args.epsilon and not args.epsilon_snowflake_table:
        missing.append("--epsilon or --epsilon-snowflake-table")
    if missing:
        print(f"ERROR: Scenario 1 requires: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)


def _validate_s2(args: argparse.Namespace) -> None:
    missing = []
    if not args.spec:
        missing.append("--spec")
    if not args.epsilon and not args.epsilon_snowflake_table:
        missing.append("--epsilon or --epsilon-snowflake-table")
    if not args.n:
        missing.append("--n")
    if missing:
        print(f"ERROR: Scenario 2 requires: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    if args.n <= 0:
        print(f"ERROR: --n must be a positive integer, got {args.n}", file=sys.stderr)
        sys.exit(1)


def _validate_s3(args: argparse.Namespace) -> None:
    missing = []
    if not args.epsilon and not args.epsilon_snowflake_table:
        missing.append("--epsilon or --epsilon-snowflake-table")
    if not args.dictionary:
        missing.append("--dictionary")
    if not args.n:
        missing.append("--n")
    if missing:
        print(f"ERROR: Scenario 3 requires: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    if args.n <= 0:
        print(f"ERROR: --n must be a positive integer, got {args.n}", file=sys.stderr)
        sys.exit(1)


def main(argv=None) -> None:
    setup_logging()
    args = _parse_args(argv)

    script_dir = Path(__file__).parent
    config_path = Path(args.config) if args.config else script_dir / "config.yaml"

    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(config_path)

    scenario: str = str(cfg.get("scenario", "")).lower()
    if scenario not in ("s1", "s2", "s3"):
        print(
            f"ERROR: config.yaml must set scenario: to 's1', 's2', or 's3'. Got: {scenario!r}",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else script_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Synthetic Studio — Scenario {scenario.upper()}")
    print(f"Config:     {config_path}")
    print(f"Output dir: {output_dir}")

    if scenario == "s1":
        _validate_s1(args)
        from scenarios.scenario1 import run
        run(cfg, config_path, args, output_dir)

    elif scenario == "s2":
        _validate_s2(args)
        from scenarios.scenario2 import run
        run(cfg, config_path, args, output_dir)

    elif scenario == "s3":
        _validate_s3(args)
        from scenarios.scenario3 import run
        run(cfg, config_path, args, output_dir)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        import logging
        logging.getLogger("main").exception("Unhandled exception")
        print(f"\nUnexpected error: {exc}", file=sys.stderr)
        sys.exit(1)

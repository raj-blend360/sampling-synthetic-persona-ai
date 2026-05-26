"""
shared/epsilon_source.py — Load Epsilon panel from CSV or Snowflake.
"""

from __future__ import annotations

import os

import pandas as pd


def _require_env(var_name: str) -> str:
    value = os.getenv(var_name)
    if not value:
        raise ValueError(f"Missing required environment variable: {var_name}")
    return value


def load_epsilon_dataframe(epsilon_csv_path: str | None, epsilon_snowflake_table: str | None) -> pd.DataFrame:
    """
    Load Epsilon data from either:
      - CSV path via --epsilon
      - Snowflake table via --epsilon-snowflake-table

    Snowflake credentials/config must be provided via environment variables:
      SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD,
      SNOWFLAKE_WAREHOUSE, SNOWFLAKE_DATABASE, SNOWFLAKE_SCHEMA
    Optional: SNOWFLAKE_ROLE
    """
    if bool(epsilon_csv_path) == bool(epsilon_snowflake_table):
        raise ValueError("Provide exactly one source: --epsilon OR --epsilon-snowflake-table")

    if epsilon_csv_path:
        return pd.read_csv(epsilon_csv_path, low_memory=False)

    try:
        import snowflake.connector
    except ImportError as exc:
        raise RuntimeError(
            "snowflake-connector-python is required for --epsilon-snowflake-table. "
            "Install dependencies from requirements.txt."
        ) from exc

    conn_kwargs = {
        "account": _require_env("SNOWFLAKE_ACCOUNT"),
        "user": _require_env("SNOWFLAKE_USER"),
        "password": _require_env("SNOWFLAKE_PASSWORD"),
        "warehouse": _require_env("SNOWFLAKE_WAREHOUSE"),
        "database": _require_env("SNOWFLAKE_DATABASE"),
        "schema": _require_env("SNOWFLAKE_SCHEMA"),
    }
    role = os.getenv("SNOWFLAKE_ROLE")
    if role:
        conn_kwargs["role"] = role

    conn = snowflake.connector.connect(**conn_kwargs)
    try:
        query = f"SELECT * FROM {epsilon_snowflake_table}"
        return pd.read_sql(query, conn)
    finally:
        conn.close()


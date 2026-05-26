"""
shared/logger.py — Structured stage logger for Synthetic Studio pipelines.

Public API:
  get_logger(scenario: str) -> StageLogger
  setup_logging() -> None

StageLogger methods:
  .stage(step: int, total: int, message: str) -> None
  .info(message: str) -> None
  .warning(message: str) -> None
  .success(message: str) -> None
"""

from __future__ import annotations

import logging
import sys


def setup_logging() -> None:
    """Configure the root Python logger at INFO level to stderr."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s  %(name)s  %(message)s",
        stream=sys.stderr,
    )


class StageLogger:
    """Structured stage logger for a single scenario run."""

    def __init__(self, scenario: str) -> None:
        self._scenario = scenario.upper()
        self._python_logger = logging.getLogger(f"pipeline.{scenario.lower()}")

    def stage(self, step: int, total: int, message: str) -> None:
        """Print a step-level progress line."""
        print(f"[{self._scenario} | Step {step}/{total}] {message}")
        self._python_logger.info("Step %d/%d  %s", step, total, message)

    def info(self, message: str) -> None:
        """Print an informational line."""
        print(f"[{self._scenario}] {message}")
        self._python_logger.info(message)

    def warning(self, message: str) -> None:
        """Print a warning line."""
        print(f"[{self._scenario} WARNING] {message}")
        self._python_logger.warning(message)

    def success(self, message: str) -> None:
        """Print a success/completion line."""
        print(f"[{self._scenario} ✓] {message}")
        self._python_logger.info(message)


def get_logger(scenario: str) -> StageLogger:
    """Return a StageLogger for the given scenario label (e.g. 'S1')."""
    return StageLogger(scenario)

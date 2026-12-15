"""Convenience wrapper so the experiment runs from a fresh checkout.

Usage:
    python scripts/run_experiment.py --seed 42 --rows 1200
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ticket_leakage.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

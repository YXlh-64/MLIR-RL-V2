#!/usr/bin/env python3
"""Legacy CLI compatibility shim for fresh, checked checkpoint evaluation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.eval.legacy_evaluation import main


if __name__ == '__main__':
    sys.exit(main())

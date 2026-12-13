"""Evaluation entry point (spec §4, §9): a thin wrapper over ``lattice_scorer.evaluation``.

Usage (from the ``lattice_scorer`` directory)::

    uv run python eval.py [--config configs/eval.yaml] [--mode neural-free] --out-dir DIR [--mozc-dir data/mozc]
"""

import sys

from lattice_scorer.evaluation import main

if __name__ == "__main__":
    sys.exit(main())

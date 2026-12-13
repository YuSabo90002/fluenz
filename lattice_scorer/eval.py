"""Evaluation entry point (spec §4, §9): a thin wrapper over ``lattice_scorer.evaluation``.

Usage (from the ``lattice_scorer`` directory)::

    uv run python eval.py [--config configs/eval.yaml] [--mode neural-free] --out-dir DIR [--mozc-dir data/mozc]
    uv run python eval.py --mode compare [--config configs/eval-compare.yaml] --out-dir DIR [--mozc-dir data/mozc]

``--mode neural-free`` (default) writes ``eval.json``/``eval.md`` exactly as in
M002. ``--mode compare`` writes ``compare.json``/``compare.md``: the
neural-free, causal, and bidirectional rows on the same fixed eval set with
the same metrics, plus the M003 gate against the neural-free overall top-1.
"""

import sys

from lattice_scorer.evaluation import main

if __name__ == "__main__":
    sys.exit(main())

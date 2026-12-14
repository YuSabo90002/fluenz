"""Evaluation entry point (spec §4, §9): a thin wrapper over ``lattice_scorer.evaluation``.

Usage (from the ``lattice_scorer`` directory)::

    uv run python eval.py [--config configs/eval.yaml] [--mode neural-free] --out-dir DIR [--mozc-dir data/mozc]
    uv run python eval.py --mode compare [--config configs/eval-compare.yaml] --out-dir DIR [--mozc-dir data/mozc]
    uv run python eval.py --mode full [--config configs/eval-full.yaml] --out-dir DIR [--mozc-dir data/mozc]

``--mode neural-free`` (default) writes ``eval.json``/``eval.md`` exactly as in
M002. ``--mode compare`` writes ``compare.json``/``compare.md``: the
neural-free, causal, and bidirectional rows on the same fixed eval set with
the same metrics, plus the M003 gate against the neural-free overall top-1.
``--mode full`` writes ``full.json``/``full.md``: every spec §9 metric (the
M002 metrics, first-segment calibration and ECE, detach per threshold,
left-context and boundary-drop breakdowns, onnxruntime latency) for
neural-free and each configured model, in separate tables and files.
"""

import sys

from lattice_scorer.evaluation import main

if __name__ == "__main__":
    sys.exit(main())

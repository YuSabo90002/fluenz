"""ONNX export entry point (spec §10.2-§10.3, §12 M5): a thin wrapper over ``lattice_scorer.export``.

Usage (from the ``lattice_scorer`` directory)::

    uv run python export.py --checkpoint CK --trainset-meta META --out-dir DIR

Writes exactly ``cand_encoder.onnx``, ``scorer.onnx`` and ``attachment.json``
into ``DIR``, which must lie inside the git-ignored ``data/`` tree (for
example ``data/export/m004-2m-causal``); ONNX files are never committed. For
the M004 causal model::

    uv run python export.py --checkpoint data/runs/m004-2m-causal/checkpoint.pt \\
        --trainset-meta reports/m004/trainset-2m-meta.json --out-dir data/export/m004-2m-causal

Exit 2 for a missing or h_last checkpoint, an inconsistent trainset meta, or
a bad out dir; exit 1 when the export or its checks fail. A failed run leaves
no new file in ``DIR``.
"""

import sys

from lattice_scorer.export import main

if __name__ == "__main__":
    sys.exit(main())

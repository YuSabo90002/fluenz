"""Training entry point (spec §8, §13): a thin wrapper over ``lattice_scorer.training``.

Usage (from the ``lattice_scorer`` directory)::

    uv run python train.py --config CONFIG --out-dir DIR [--device auto|cpu|cuda] [--stop-after-steps K]

Rerunning the same command resumes from ``DIR/checkpoint.pt``. Keep ``DIR``
under the git-ignored ``data/`` tree (for example ``data/runs/causal``).
"""

import sys

from lattice_scorer.training import main

if __name__ == "__main__":
    sys.exit(main())

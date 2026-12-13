"""Training the neural lattice scorer (``train.py``; INTENT SC1, SC3).

``main`` is the CLI (``uv run python train.py`` or ``python -m
lattice_scorer.training``); ``Trainer`` runs single steps; checkpoints are
written atomically and resumed exactly; ``load_checkpoint_model`` gives
evaluation the trained model with the vocabulary saved alongside it.
"""

from lattice_scorer.training.checkpoint import LoadedModel, load_checkpoint_model
from lattice_scorer.training.config import TrainConfig, TrainConfigError, load_train_config
from lattice_scorer.training.loop import Trainer, main

__all__ = ["LoadedModel", "TrainConfig", "TrainConfigError", "Trainer", "load_checkpoint_model", "load_train_config", "main"]

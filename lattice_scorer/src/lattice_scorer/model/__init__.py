"""Neural lattice scorer (spec §7.1-§7.4; SYNTHESIS Settled "Model", "Training numerics").

Vocabulary and featurization (``Vocab``, ``CostStats``, ``ModelItem``,
``build_batch``), the causal/bidirectional reading encoder, the independent
candidate encoder, the span node MLP, and the learnable-α edge score.
"""

from lattice_scorer.model.candidate import CandidateEncoder
from lattice_scorer.model.config import DEFAULT_MODEL_CONFIG, MODEL_CONFIG_KEYS, ModelConfig, ModelConfigError
from lattice_scorer.model.encoder import ReadingEncoder
from lattice_scorer.model.features import CostStats, ModelBatch, ModelItem, build_batch
from lattice_scorer.model.scorer import LatticeScorer
from lattice_scorer.model.vocab import Vocab

__all__ = [
    "DEFAULT_MODEL_CONFIG",
    "MODEL_CONFIG_KEYS",
    "CandidateEncoder",
    "CostStats",
    "LatticeScorer",
    "ModelBatch",
    "ModelConfig",
    "ModelConfigError",
    "ModelItem",
    "ReadingEncoder",
    "Vocab",
    "build_batch",
]

"""Augmented training set from the training partition, stored as deterministic shards (INTENT SC1).

``TrainSample`` is one training sample: ``reading`` is the normalized reading
of the sample's (possibly cut) input and ``packed`` its lattice and gold graph
from ``pack_sample(lattice, connection, gold)``; ``left_context`` is already
truncated to the last ``ctx_max_len`` characters (``""`` when the row has
none); ``augment`` lists the applied transforms in the order ``partial``,
``head_to_context``, ``empty_context``. ``write_trainset`` / ``open_trainset``
write and lazily read a trainset directory (``meta.json`` plus
``shard-NNNNN.npz``).
"""

from lattice_scorer.trainset.shards import Trainset, TrainSample, open_trainset, write_trainset

__all__ = ["TrainSample", "Trainset", "open_trainset", "write_trainset"]

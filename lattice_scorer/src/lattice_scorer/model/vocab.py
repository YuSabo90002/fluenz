"""Character vocabulary (spec §7.1; INTENT E4).

Built from the training set's charset (readings, left contexts, and node
surfaces, including the digits, Latin letters, and symbols of identity
nodes). Ids 0-2 are ``PAD``, ``UNK``, ``SEP``; characters get ids 3.. in
sorted order. A character outside the vocabulary maps to ``UNK`` and never
raises. ``to_dict``/``from_dict`` round-trip through JSON so the vocabulary
travels with a checkpoint and evaluation uses the same one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

_FORMAT = 1


class Vocab:
    PAD: ClassVar[int] = 0
    UNK: ClassVar[int] = 1
    SEP: ClassVar[int] = 2
    NUM_SPECIAL: ClassVar[int] = 3

    def __init__(self, chars: list[str]) -> None:
        for c in chars:
            if not isinstance(c, str) or len(c) != 1:
                raise ValueError(f"vocabulary entries must be single characters, got {c!r}")
        if len(set(chars)) != len(chars):
            raise ValueError("vocabulary characters must be distinct")
        self._chars: tuple[str, ...] = tuple(chars)
        self._index: dict[str, int] = {c: i + self.NUM_SPECIAL for i, c in enumerate(chars)}

    @classmethod
    def build(cls, charset: str) -> Vocab:
        return cls(sorted(set(charset)))

    @property
    def chars(self) -> tuple[str, ...]:
        return self._chars

    def __len__(self) -> int:
        return self.NUM_SPECIAL + len(self._chars)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vocab) and self._chars == other._chars

    def __hash__(self) -> int:
        return hash(self._chars)

    def encode(self, text: str) -> list[int]:
        get = self._index.get
        unk = self.UNK
        return [get(c, unk) for c in text]

    def encode_codepoints(self, codepoints: np.ndarray) -> np.ndarray:
        """Vectorized ``encode`` over Unicode code points; int64 ids of the same shape."""
        cps = np.asarray(codepoints)
        if cps.size == 0:
            return np.zeros(cps.shape, dtype=np.int64)
        uniq, inverse = np.unique(cps, return_inverse=True)
        get = self._index.get
        ids = np.fromiter((get(chr(int(c)), self.UNK) for c in uniq), dtype=np.int64, count=len(uniq))
        return ids[inverse].reshape(cps.shape)

    def to_dict(self) -> dict[str, Any]:
        return {"format": _FORMAT, "chars": list(self._chars)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Vocab:
        if not isinstance(d, Mapping) or d.get("format") != _FORMAT or not isinstance(d.get("chars"), list):
            raise ValueError(f"not a vocabulary dict (format {_FORMAT} with a chars list): {type(d).__name__}")
        return cls(list(d["chars"]))

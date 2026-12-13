---
id: T005
title: Build reading lattices with unknown and identity nodes and top-k pruning, and find the gold-path DAG, checked against brute force
wave: 2
deps: [T002, T004]
status: done
agent: build_T005
base: 8f264debe90964d9505f9d070724608fb0b1dd5f
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/lattice/__init__.py
  - lattice_scorer/src/lattice_scorer/lattice/node.py
  - lattice_scorer/src/lattice_scorer/lattice/build.py
  - lattice_scorer/src/lattice_scorer/lattice/gold.py
  - lattice_scorer/tests/test_lattice_build.py
  - lattice_scorer/tests/test_gold_path.py
---

# T005 — Build reading lattices with unknown and identity nodes and top-k pruning, and find the gold-path DAG, checked against brute force

## Context

Spec §5: each node carries `start`, `end` (normalized reading positions, end
exclusive), `surface`, `lid`, `rid`, `cost`, `is_unk`; BOS/EOS use Mozc id 0.
Dictionary lookup takes every start position and every length up to
`max_word_len` (default 16). §5.3 unknown nodes at each start: a 1-character
hiragana node, a 1-character katakana node, and whole-span katakana nodes for
spans up to `unk_max_len` (default 8); they get the fixed lid/rid of the
id.def POS 名詞,一般 and `is_unk=1`. SYNTHESIS "Digit, symbol, ASCII, and space
characters in readings": at every start whose normalized character is not
kana, add one 1-character identity pass-through node whose surface is the
original text for that position (via the offset map), `is_unk=1`, same
unknown lid/rid, configurable cost. Costs are config values with Mozc
defaults: 1-character unknown/identity nodes 32767, whole-span katakana node
`kMaxCost/2` (SYNTHESIS "Unknown-node costs"). §5.4: per span keep the
`topk_per_span` (default 32) lowest-cost dictionary nodes; unknown nodes are
always kept. §6.2 step 5: the gold path is every path whose concatenated
surfaces equal the output; keep all of them as a node set plus DAG (記者 and
記＋者 both survive). No virtual nodes are added to rescue a row (SYNTHESIS
Settled "Rows without a gold path"); no number, kansuji, suffix, romaji, or
English-word candidates (charter vetoes).

## Approach

- "Kana" for this task means hiragana U+3041–U+3096 plus ー (U+30FC);
  every other normalized character gets an identity node, and §5.3 unknown
  nodes only cover all-kana spans.
- Resolve Mozc's `kMaxCost` from the Mozc source at commit
  `40437a0731f6b358a5478b74f346e8c121c37342` and cite the source file in a
  comment next to the default; no config value is hard-coded anywhere else.
- Gold search: DP over end positions with surface-prefix pruning against the
  output (§6.2). Represent the result as node ids plus edges; return `None`
  when no path exists. Rows whose output needs a kana-read number or Latin
  letter simply get no gold path — never synthesize one.
- Tests use small hand-made dictionaries (`DictEntry` lists, no Mozc data)
  and a brute-force enumerator written in the test file: (1) the set of
  BOS→EOS paths in the built lattice equals every segmentation brute force
  derives from the same dictionary, unknown and identity rules before
  pruning, and equals the pruned expectation after pruning; (2) the
  gold DAG's path set equals the brute-force set of all lattice paths whose
  surfaces concatenate to the output. Cover identity nodes with an original
  `（` surface, a half-width kana offset, and top-k cuts.
- Do not add CRF, Viterbi, scoring, or segmenter code (M002).

## Interface contract

- `lattice_scorer.dict.loader.DictEntry`: frozen dataclass `(key: str, lid: int, rid: int, cost: int, surface: str)`; `key` is the normalized key when a normalizer was supplied to `load_mozc`.
- `lattice_scorer.normalize.NormalizedReading`: frozen dataclass `(text: str, offsets: tuple[int, ...])` with `len(offsets) == len(text) + 1`, `offsets[0] == 0`, `offsets[-1] == len(original)`, non-decreasing; normalized character `i` comes from `original[offsets[i]:offsets[i + 1]]`.
- `lattice_scorer.lattice.node.Node`: frozen dataclass `(start: int, end: int, surface: str, lid: int, rid: int, cost: int, is_unk: int)`; `lattice_scorer.lattice.node.Lattice` attributes `reading: str` (normalized text) and `nodes: list[Node]` with `nodes[0]` = BOS `Node(0, 0, "", 0, 0, 0, 0)` and `nodes[-1]` = EOS `Node(n, n, "", 0, 0, 0, 0)` for `n = len(reading)`; methods `starting_at(pos: int) -> list[int]` and `ending_at(pos: int) -> list[int]` return node indices.
- `lattice_scorer.lattice.build.LatticeConfig`: frozen dataclass `(unk_pos_id: int, max_word_len: int = 16, topk_per_span: int = 32, unk_max_len: int = 8, unk_char_cost: int = 32767, identity_cost: int = 32767, unk_span_cost: int = kMaxCost // 2)` with `kMaxCost` Mozc's constant at the pinned commit; `lattice_scorer.lattice.build.build_lattice(reading: NormalizedReading, original: str, entries: Mapping[str, Sequence[DictEntry]], config: LatticeConfig) -> Lattice`.
- `lattice_scorer.lattice.gold.GoldDag`: frozen dataclass `(node_ids: frozenset[int], edges: frozenset[tuple[int, int]])` over `Lattice.nodes` indices with method `paths() -> Iterator[tuple[int, ...]]` yielding every BOS→EOS gold path; `lattice_scorer.lattice.gold.gold_paths(lattice: Lattice, output: str) -> GoldDag | None` returns `None` when no path's surfaces concatenate to `output`.

## Intent coverage

- SC4

## Acceptance criteria

1. SC4: `uv run pytest` passes, and `tests/test_lattice_build.py` and `tests/test_gold_path.py` compare lattice construction and gold-path search on small hand-made lattices with an exhaustive brute-force enumeration of all paths and find them equal.
2. E10 (held-out, `test_e10_empty_reading`): 空の読みに対するラティスは BOS→EOS の 1 経路だけ。正解経路探索は表記が空のときだけ成功し、それ以外は正解なしとして扱う。
3. E11 (held-out, `test_e11_all_equivalent_segmentations_kept`): 同じ表記になる複数の区切り（例: 記者 と 記＋者）はすべて正解経路として DAG に残し、1 つに絞らない。
4. For a reading with a non-kana character, the lattice holds exactly one identity node at that position whose surface is the original character (e.g. `（` when the normalized character is `(`), with `is_unk == 1` and `lid == rid == unk_pos_id`.
5. With more than `topk_per_span` dictionary entries on one span, only the lowest-cost `topk_per_span` remain, and every unknown node on that span remains.

## Verify

```bash
test -s lattice_scorer/tests/test_lattice_build.py && test -s lattice_scorer/tests/test_gold_path.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest test_lattice_build.py test_gold_path.py && cd .. && uv run pytest'
```

Heavy: no

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T005 (coder): implemented `lattice_scorer.lattice` (node.py Node/Lattice, build.py LatticeConfig/build_lattice, gold.py GoldDag/gold_paths) and tests/test_lattice_build.py, tests/test_gold_path.py (brute-force enumerators in each file, seeded random dictionaries, E10/E11 held-out tests, `（` identity, half-width ｶﾞ offset, top-k cuts). kMaxCost = 32767 cited from Mozc 40437a07 src/converter/immutable_converter.cc:87 (1-char nodes kMaxCost, whole-span kMaxCost/2 = 16383). Choices inside the contract: whole-span katakana nodes cover all-kana spans of length 2..unk_max_len (length 1 is the 1-char katakana node, as Mozc only adds the run node when num_char > 1); ー emits one 1-char unknown node since its katakana form is identical; `starting_at` excludes BOS, `ending_at` excludes EOS. Note for M002: a node can lie on gold paths at two output offsets, so the node-level `edges` projection may admit non-gold paths in that pathological case; `GoldDag` carries an extra optional `state_edges` field (default None, compare=False) so `paths()` yields exactly the gold paths (test_node_at_two_output_positions_paths_exact). Verify (dispatch_driver verify): pass — 35 passed task tests; full suite 109 passed, 3 skipped (network/Mozc data).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t005-verify): pass, exit 0; output tail:
  ```
   + networkx==3.7
   + numpy==2.5.5
   + onnxruntime==1.32.0
   + packaging==26.4
   + pandas==3.1.2
   + pluggy==1.7.0
   + protobuf==7.37.0
   + pyarrow==26.0.1
   + pygments==2.21.0
   + pytest==9.2.0
   + python-dateutil==4.0.0
   + pyyaml==6.0.4
   + setuptools==84.2.1
   + sympy==1.14.0
   + torch==2.15.0+cpu
   + tqdm==4.70.1
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  ```

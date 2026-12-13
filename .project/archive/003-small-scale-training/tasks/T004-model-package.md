---
id: T004
title: Add the model package — vocabulary, featurization, causal/bidirectional reading encoder, independent candidate encoder, span node MLP, and learnable-α edge score
wave: 2
deps: [T001, T002]
status: done
agent: build_T004
base: 356ee025b441c559cb09f6d45ba6037f9ac46bd7
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/model/__init__.py
  - lattice_scorer/src/lattice_scorer/model/config.py
  - lattice_scorer/src/lattice_scorer/model/vocab.py
  - lattice_scorer/src/lattice_scorer/model/features.py
  - lattice_scorer/src/lattice_scorer/model/encoder.py
  - lattice_scorer/src/lattice_scorer/model/candidate.py
  - lattice_scorer/src/lattice_scorer/model/scorer.py
  - lattice_scorer/tests/test_model.py
---

# T004 — Add the model package — vocabulary, featurization, causal/bidirectional reading encoder, independent candidate encoder, span node MLP, and learnable-α edge score

## Context

Spec §7 and SYNTHESIS Settled "Model": a character-level reading encoder over
`[left context] [SEP] [reading]` (token + position embeddings → Transformer
encoder, attention direction `causal` or `bidirectional` from config, initial
d_model 256, 6 layers, 4 heads, FFN 1024); a candidate encoder that shares
the character embeddings, mean-pools the surface characters through a
2-layer MLP and adds lid/rid embeddings, the standardized Mozc cost, and
is_unk, cut out as an independent module so it can be precomputed over the
whole dictionary later (M005 export); a node score
`MLP(concat(h_s, h_e, h_e - h_s, cand_vec))` with `h_s` the hidden state at
reading position `s` and `h_e` at `e - 1`; and an edge score
`-α * conn_cost[prev.rid][next.lid]` with learnable α initialized to 0.0009
(M002 decision point 4). In neural modes the Mozc cost enters only as a
candidate feature (no `-β·cost` term) and BOS/EOS node scores are 0 (INTENT
Scope: in, User rulings item 3). Training numerics: encoders and MLPs may run
under bf16 autocast on GPU, but `crf_loss` requires fp32 `[num_nodes]` /
`[num_edges]` tensors in global packed order, so the model returns fp32 and
computes the α term in fp32 (SYNTHESIS "Training numerics"; evidence
"`crf_loss` strictly requires fp32"). The vocabulary is built from the
training set's charset (readings, contexts, node surfaces including the
digits, Latin letters, and symbols of identity nodes); unknown characters map
to UNK (INTENT E4).

## Approach

- Package `lattice_scorer.model` exporting the Interface contract names.
  Keep the module docstrings citing spec §7.1–§7.4 and the INTENT/SYNTHESIS
  ids, as the M002 modules do.
- Attention goes through `lattice_scorer.device.attention` with
  `ModelConfig.attention_backend`; causal mode passes `is_causal` semantics
  combined with the key-padding mask (left-padded or right-padded tokens
  must not change real positions' hidden states). Do not call
  `scaled_dot_product_attention` directly.
- `build_batch` tokenizes `left_context[-ctx_max_len:]` + SEP + reading
  (empty context → just SEP + reading, E3), pads to the longest item, maps
  each node to its sample's reading token positions, standardizes node
  costs with `CostStats`, converts surfaces from
  `PackedLattice.surface_codepoints`/`surface_offsets` to vocabulary ids,
  and calls `lattice_scorer.crf.packed.collate` for the CRF part. It must be
  vectorized enough to run inside DataLoader workers on 100k samples (no
  per-edge Python loop; per-node work only where unavoidable).
- Span gather: node `[s, e)` of sample `b` uses `h[b, reading_start[b] + s]`
  and `h[b, reading_start[b] + e - 1]`; BOS/EOS (`start == end`) are masked
  to score exactly 0. `max_reading_len` + `ctx_max_len` + 1 bounds the
  position table.
- Candidate encoder: a separate `nn.Module` attribute whose forward takes
  only surface ids/mask, lid, rid, standardized cost, and is_unk, so its
  output is context-free and precomputable; the character embedding table is
  shared with the reading encoder (same `nn.Embedding` object).
- Numerics: return `node_scores.float()` and compute
  `edge_scores = -self.alpha.float() * packed.edge_conn_cost` outside any
  autocast region (fp32). α is a scalar `nn.Parameter` initialised to
  `alpha_init` (0.0009).
- `ModelConfig` validation follows the repo convention: a missing or
  unknown key raises an error naming the key; `direction` must be `causal`
  or `bidirectional`; `attention_backend` must be in
  `lattice_scorer.device.ATTENTION_BACKENDS`.
- Tests (`lattice_scorer/tests/test_model.py`, CPU, offline; build inputs
  from small hand-made `Lattice`/`GoldDag` objects through `pack_sample` and
  a small `ConnectionMatrix`, as the CRF tests do): output shapes and fp32
  dtype; BOS/EOS scores exactly 0; edge scores equal `-alpha * conn` and α
  receives a gradient through `crf_loss`; causal mode — changing a later
  reading character leaves earlier positions' hidden states and the scores
  of nodes ending before it unchanged, bidirectional mode changes them;
  padding invariance (a sample scores the same alone and batched with a
  longer one); candidate encoder output equals when computed for a node in
  isolation; `Vocab` round-trip and unknown → UNK without error; empty
  context gives `[SEP] + reading` tokens; truncation keeps the last
  `ctx_max_len` characters; default config parameter count in the spec's
  10–20M range is reported (assert a sane bound); `ModelConfigError` names
  the bad key. A short CPU overfit check (a few dozen Adam steps on 2
  lattices lowers `crf_loss`) proves the pieces train together.

## Interface contract

- `lattice_scorer.device.ATTENTION_BACKENDS: tuple[str, ...] = ("auto", "math", "fused")`.
- `lattice_scorer.device.attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, attn_mask: torch.Tensor | None = None, is_causal: bool = False, backend: str = "auto") -> torch.Tensor` is scaled dot-product attention over `[batch, heads, tokens, head_dim]` with `torch.nn.functional.scaled_dot_product_attention` semantics for `attn_mask` (boolean, True = may attend) and `is_causal`; `math` forces the MATH kernel, `fused` allows the fused kernels, `auto` means `math` when `torch.version.hip` is not None and torch's default selection otherwise; a backend outside `ATTENTION_BACKENDS` raises `ValueError`.
- `lattice_scorer.crf.packed.PackedLattice`: frozen dataclass of NumPy arrays for one lattice in `Lattice.nodes` order (BOS at index 0, EOS last) with at least `reading_length: int`, `node_start`, `node_end`, `node_lid`, `node_rid`, `node_cost` (int32 `[N]`), `node_is_unk` (int8 `[N]`), `surface_codepoints` (int32, the concatenated Unicode code points of the node surfaces) and `surface_offsets` (int32 `[N+1]`, node `i`'s surface is `surface_codepoints[surface_offsets[i]:surface_offsets[i+1]]`), `edge_conn_cost` (float32 `[E]`, `connection.cost(rid[src], lid[dst])` per local edge in `pack_lattices` edge order), `has_gold: bool`, plus edge and gold index arrays whose names and layout T002 chooses.
- `lattice_scorer.crf.packed.pack_sample(lattice: Lattice, connection: ConnectionMatrix, gold: GoldDag | None = None) -> PackedLattice`; with `gold` it raises `ValueError` when `gold.state_edges is None`; without `gold`, `has_gold` is False and no gold information is stored.
- `lattice_scorer.crf.packed.collate(samples: Sequence[PackedLattice]) -> PackedBatch` (CPU tensors). `PackedBatch` is a frozen dataclass with `lattice: LatticeBatch`, `gold: DagBatch | None` (None when any sample has `has_gold` False), `edge_conn_cost: torch.Tensor` (float32 `[num_edges]`), `node_sample: torch.Tensor` (int64 `[num_nodes]`, the sample index of each global node), `node_offsets: tuple[int, ...]` and `edge_offsets: tuple[int, ...]` (length batch_size + 1, per-sample start in the global node and edge orders), `batch_size: int`, `num_nodes: int`, `num_edges: int`, and `PackedBatch.to(device) -> PackedBatch` moving every tensor including the `LatticeBatch`/`DagBatch` index tensors.
- Global node order is sample by sample, each in `Lattice.nodes` order; global edge order is identical to `pack_lattices` of the same lattices; therefore `crf_loss(packed.lattice, packed.gold, node_scores, edge_scores)` equals `crf_loss(pack_lattices(lats), pack_gold(pack_lattices(lats), golds), node_scores, edge_scores)` for the same fp32 scores.
- `lattice_scorer.crf.batched.batched_log_partition`, `batched_gold_log_partition`, and `crf_loss` keep their signatures and fp32 requirement and run on the device of the score tensors when the batch tensors are on that same device; `LatticeBatch.to(device)` and `DagBatch.to(device)` exist.
- `lattice_scorer.model.Vocab`: special ids `Vocab.PAD == 0`, `Vocab.UNK == 1`, `Vocab.SEP == 2`; `Vocab.build(charset: str) -> Vocab` assigns ids 3.. to the distinct characters of `charset` in sorted order; `Vocab.encode(text: str) -> list[int]` maps a character outside the vocabulary to `UNK`; `len(vocab)` is the embedding size; `Vocab.to_dict() -> dict` and `Vocab.from_dict(d: Mapping[str, Any]) -> Vocab` round-trip exactly (JSON-serializable).
- `lattice_scorer.model.CostStats`: frozen dataclass `(mean: float, std: float)`; standardized cost = `(cost - mean) / std`.
- `lattice_scorer.model.ModelItem`: frozen dataclass `(left_context: str, reading: str, packed: PackedLattice)`; `reading` is the normalized reading whose positions the lattice nodes' `start`/`end` index.
- `lattice_scorer.model.build_batch(items: Sequence[ModelItem], vocab: Vocab, cost_stats: CostStats, ctx_max_len: int) -> ModelBatch` returns CPU tensors; tokens per item are `vocab.encode(left_context[-ctx_max_len:]) + [Vocab.SEP] + vocab.encode(reading)` (just `[Vocab.SEP] + vocab.encode(reading)` when the context is empty), padded with `Vocab.PAD`; `ModelBatch.packed` is `lattice_scorer.crf.packed.collate([item.packed for item in items])`; `ModelBatch.to(device) -> ModelBatch` moves every tensor including `packed`.
- `lattice_scorer.model.ModelConfig.from_dict(d: Mapping[str, Any]) -> ModelConfig` with keys `direction` (`"causal"` or `"bidirectional"`), `d_model`, `layers`, `heads`, `ffn`, `dropout`, `ctx_max_len`, `max_reading_len`, `cand_hidden`, `pos_dim`, `attention_backend` (one of `lattice_scorer.device.ATTENTION_BACKENDS`), `alpha_init`; a missing or unknown key or a bad value raises `lattice_scorer.model.ModelConfigError` (a `ValueError`) whose message names the key; `ModelConfig.to_dict() -> dict` round-trips.
- `lattice_scorer.model.LatticeScorer(config: ModelConfig, vocab_size: int, num_pos_ids: int)` is a `torch.nn.Module`; `forward(batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor]` returns fp32 `node_scores` of shape `[batch.packed.num_nodes]` (exactly 0 at BOS/EOS) and fp32 `edge_scores` of shape `[batch.packed.num_edges]` equal to `-alpha * batch.packed.edge_conn_cost`, both in the global packed order that `lattice_scorer.crf.batched.crf_loss(batch.packed.lattice, batch.packed.gold, node_scores, edge_scores)` expects; `LatticeScorer.alpha` is a scalar `nn.Parameter` initialised to `config.alpha_init`; `LatticeScorer.candidate_encoder` is a submodule whose output depends only on node surface, lid, rid, standardized cost, and is_unk.

## Intent coverage

- None

## Acceptance criteria

1. `LatticeScorer.forward` returns fp32 node and edge scores in the shapes and order of the Interface contract, BOS/EOS node scores exactly 0, edge scores `-alpha * edge_conn_cost` with α a learnable scalar initialised to 0.0009 that receives a gradient through `crf_loss`; Mozc cost reaches node scores only through the candidate encoder.
2. Causal mode: hidden states at a position, and the scores of nodes ending at or before it, do not change when later reading characters change; bidirectional mode they do; padding does not change any real sample's scores.
3. The candidate encoder is an independent submodule: its output for a node is identical whether computed in a batch or alone, depends on no reading-encoder state, and shares the character embedding table with the reading encoder.
4. `Vocab` maps unknown characters to UNK without error and round-trips through `to_dict`/`from_dict`; `build_batch` produces `[SEP] + reading` tokens for an empty context and keeps only the last `ctx_max_len` context characters.
5. All attention calls go through `lattice_scorer.device.attention` with the configured backend; a few dozen CPU optimizer steps on two hand-made lattices lower `crf_loss`; `lattice_scorer/tests/test_model.py` passes.

## Verify

```bash
test -s lattice_scorer/tests/test_model.py && test -s lattice_scorer/src/lattice_scorer/model/scorer.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest -rs test_model.py test_crf_packed.py test_device.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T004: implemented `lattice_scorer.model` (config.py `ModelConfig`/`ModelConfigError`/`DEFAULT_MODEL_CONFIG` d_model 256, 6 layers, 4 heads, FFN 1024, ctx_max_len 32, max_reading_len 64, cand_hidden 256, pos_dim 64, dropout 0.1, backend auto, alpha_init 0.0009; vocab.py `Vocab` with vectorized `encode_codepoints`; features.py `CostStats`/`ModelItem`/`ModelBatch`/`build_batch`, right padding, NumPy-only per-node/surface work, `collate` for the CRF part; encoder.py pre-LN Transformer, all attention via `lattice_scorer.device.attention(attn_mask=key_mask, is_causal=causal, backend=config.attention_backend)`; candidate.py `CandidateEncoder` sharing the same `nn.Embedding` object, masked mean pool + 2-layer MLP + lid/rid embeddings + standardized cost + is_unk; scorer.py `LatticeScorer` with fp32 node scores, `torch.where` zero at BOS/EOS, fp32 `-alpha * edge_conn_cost` outside autocast). Added tests/test_model.py (19 tests). Default-config parameter count with num_pos_ids 2700: 7.07M (vocab 6000), 7.59M (8000), 8.61M (12000) — below the spec's 10–20M 目安 at the spec's fixed dims; test asserts 5M–25M and prints the counts. Overfit smoke: crf_loss 5.30 → 0.00 (causal), 5.29 → 0.00 (bidirectional) in 40 Adam steps on 2 lattices. Verify (dispatch_driver verify): pass — 55 passed, 1 skipped (GPU-only case in test_crf_packed.py).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t004-verify): pass, exit 0; output tail:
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

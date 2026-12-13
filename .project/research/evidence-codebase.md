# Evidence — codebase

Repo root: /home/yuta/Documents/fluenz
Scanned: 2026-12-13 (revision d35ae54170080b4f21506b24db5382e46cb0bea0, M002 neural-free-baseline inspect)
Checks run: in the verify sidecar at d35ae54 (clean): `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu -q && uv run pytest -q'` → 136 passed, 4 skipped, 3.12s. `uv run pytest -q -rs` skip reasons: tests/test_coverage.py:364 (needs LATTICE_COVERAGE_JSON), tests/test_dataset_stream.py:33 and tests/test_fetch.py:179 (network; LATTICE_NETWORK_TESTS=1), tests/test_dict_loader.py:113 (Mozc data absent in sidecar: lattice_scorer/data/mozc/id.def). Static reads only for everything else; the git-ignored `lattice_scorer/data/mozc/segmenter.def` and `id.def` in the primary worktree were read (not executed) to check formats.

## Map

- **Stack**: Python, `requires-python = ">=3.11"`, pinned CPython 3.12 (`lattice_scorer/.python-version`); uv project with hatchling backend (`lattice_scorer/pyproject.toml`). Runtime deps: onnxruntime, datasets, numpy, pyyaml; optional extra `cpu = ["torch==2.15.0"]` from the explicit `pytorch-cpu` index; dev group pytest. No `rocm` extra (deferred to M003 per LESSONS.md). NixOS dev env: repo-root `flake.nix` exposes a devShell whose `uv` is a `buildFHSEnv` wrapper (`UV_PYTHON_PREFERENCE=only-managed`); commands run as `nix develop -c sh -c 'cd lattice_scorer && uv ...'`. torch and onnxruntime are installed but imported by no source module (`grep -rn 'torch\|onnxruntime' src` → empty).
- **Entry points**: two `python -m` CLIs, no console scripts: `lattice_scorer.dict.fetch` (pinned Mozc download + sha256 manifest, 13 files incl. `segmenter.def`) and `lattice_scorer.coverage` (`--config configs/coverage.yaml --out-dir DIR [--mozc-dir]`, writes coverage.json/coverage.md). No `eval.py`, `train.py`, `export.py`, `crf/`, `model/`, or `testvectors/` exist yet (spec §4 layout is only partly built).
- **Architecture**: Per-row pipeline in pure Python: `data.stream.stream_subset` (HF streaming, per-file, `Row(source,input,output,left_context)`) → `data.sample.sample_rows` (seeded buffered_shuffle or stride) → `data.reading.DatasetReading.annotate` (swappable hook) → `normalize.Normalizer.normalize` (yaml rule table → `NormalizedReading(text, offsets)`) → `lattice.build.build_lattice(reading, original, entries, LatticeConfig)` → `lattice.gold.gold_paths(lattice, output)` → `coverage.classify.classify_row` returns a reason string. Dictionary side: `dict.loader.load_mozc(dir, key_normalizer)` → `MozcDict(entries: dict[key, list[DictEntry]], connection: ConnectionMatrix, pos: dict[int,str])`, keys normalized with the same Normalizer. All lattice structures are Python lists of frozen dataclasses; nothing is tensorized.
- **Conventions**: `from __future__ import annotations`, frozen/slotted dataclasses, module docstrings citing spec § and SYNTHESIS decision names, `ValueError` with file:line for malformed input, CLI exits 2 with `error: ...` on stderr for config/missing-file errors, every tunable in `configs/*.yaml` validated by a strict `_get(mapping, key, kind, where)` that raises `ConfigError` naming the key, relative config paths resolved against `lattice_scorer/`, reports carry Mozc commit + dataset revision + all knobs as metadata, aggregate counts only (no dataset text in reports, INTENT N3 of M001). Tests: pytest, small hand-made dictionaries, exhaustive brute-force comparison (`brute_force_paths`, `brute_force_gold`) plus seeded random lattices; network tests gated by `@pytest.mark.network` + `LATTICE_NETWORK_TESTS=1`; real-Mozc tests skip via the `mozc_dir` fixture when `data/mozc/id.def` is absent. Commit style: `T00N: <imperative title>` for task landings, `build:/plan:/roadmap:/ship:/integrate:` pipeline commits.
- **Maturity**: M001 shipped and integrated (all 6 criteria met per archive MANIFEST). Running: fetch, loader, normalizer, lattice build, gold DAG, coverage CLI (56.77% / 67.40% coverage on 3,000-row samples, `lattice_scorer/reports/M001-coverage.md`). Tests: 140 collected, 136 pass offline in 3.1s; 4 depend on network, real Mozc data, or a CLI-produced json. Scaffolding/absent: everything in M002 scope (CRF, Viterbi, N-best, marginals, segmenter, neural-free scoring, eval set, eval.py).
- **Recent activity**: all 24 commits on 2026-12-13 between 20:55 and 22:22 (+0900): initial spec commit, then M001 tasks T001–T008 and pipeline commits, ending with `a6cf920 ship: M001` and `d35ae54 integrate: M001`. Work clustered in `lattice_scorer/src/lattice_scorer/{dict,data,lattice,coverage}` and `normalize.py`.

## Finding: The lattice has no explicit edge list; edges are implicit position adjacency

- **Claim**: `Lattice` stores only `nodes` plus per-position `_starting`/`_ending` index lists; any node ending at `p` connects to every node in `starting_at(p)` (EOS appears in `starting_at(n)`, BOS in `ending_at(0)`). BOS/EOS are `Node(0,0,"",0,0,0,0)` / `Node(n,n,"",0,0,0,0)` with lid=rid=0. Nodes are sorted by (start, end, is_unk). `starting_at`/`ending_at` return list copies.
- **Source**: lattice_scorer/src/lattice_scorer/lattice/node.py:24-70; lattice/build.py:196-198
- **Confidence**: high
- **Why it matters here**: CRF forward/Viterbi/marginals must enumerate edges as `ending_at(p) × starting_at(p)` and gather `connection.matrix[rid_prev, lid_next]`; there is no flattened/tensor form yet, so the spec §8.1 batching "(batch, end position)" needs a new flattening layer. Node ordering is by start, not end, so an end-position DP needs its own grouping.

## Finding: GoldDag.edges is a lossy projection; only state_edges gives exact gold paths

- **Claim**: `GoldDag` has `node_ids`, `edges` (node-level), and an extra optional `state_edges: frozenset[((node, out_pos), (node, out_pos))]` (`compare=False`, default None) beyond the T005 written interface. When a node lies on gold paths at two output positions, the node-level `edges` graph admits non-gold paths; a test pins this case (`かしき` → `xxxx`, where node-level projection would also admit `x+x+x`). `paths()` uses `state_edges` when present.
- **Source**: lattice_scorer/src/lattice_scorer/lattice/gold.py:12-49, 64-109; lattice_scorer/tests/test_gold_path.py:122-132; lattice_scorer/reports/M001-coverage.md 次の判断点 4
- **Confidence**: high
- **Why it matters here**: The settled CRF numerator is "forward on the gold-node-restricted lattice" (SYNTHESIS Settled "CRF loss"; spec §8.1). Running forward over `node_ids`/`edges` overcounts in exactly this case, so the numerator can exceed the true gold mass; an exact numerator must run over `state_edges` (a (node, output position) state graph). `state_edges` also carries the output position at each node boundary, which partial-input sample creation (spec §6.4: cut the output at a gold-path node boundary) needs. M001's report recommends M002 adopt it explicitly in a task contract or not depend on it.

## Finding: segmenter.def is fetched but never parsed; its syntax exceeds the SYNTHESIS description

- **Claim**: `segmenter.def` is in the fetch manifest but `load_mozc` reads only id.def, connection, and dictionaries, and the coverage CLI's missing-file check omits it. The file has 101 rule lines; rules use regex-style alternation `(アラビア数字|漢数字)`, patterns with fewer than the 7 comma fields of id.def POS strings (e.g. `名詞,数,アラビア数字`, implying prefix matching), `*` for a field, a final `* * true` default, and at least one line separated by two spaces. id.def has 2672 lines of `id POS` with 7-field POS strings (`0 BOS/EOS,*,*,*,*,*,*`).
- **Source**: lattice_scorer/src/lattice_scorer/dict/mozc_manifest.json (13 names); dict/loader.py:159-169; coverage/__main__.py:139-141; primary `lattice_scorer/data/mozc/segmenter.def` (git-ignored, read with grep), `id.def` (`awk '{print NF}'` → 2672 lines of 2 fields)
- **Confidence**: high for file contents; medium that Mozc's generator treats short patterns as prefix matches (inferred from the 3-field patterns, not checked against Mozc's generator source)
- **Why it matters here**: SYNTHESIS "Segmenter" says only "`*` matches one comma field"; a parser written to that sentence would fail on `(a|b)` alternation and short patterns, silently falling through to the default `true` and skewing 区切り F1. The segmenter task needs the exact matching semantics (split on whitespace runs, alternation, prefix vs full match) decided and tested.

## Finding: ConnectionMatrix is a dense int32 numpy array, ready for vectorized gathers

- **Claim**: `load_connection` parses `connection_single_column.txt` into `np.int32` of shape (N, N), N must equal the id.def count (2672); `cost(rid_prev, lid_next)` reads `matrix[rid_prev, lid_next]`. `MozcDict.pos_id(label)` resolves a POS string to a unique id. Unknown/identity nodes use `lid == rid == unk_pos_id` (1851, `名詞,一般,*,*,*,*,*`), checked against id.def by the coverage CLI.
- **Source**: lattice_scorer/src/lattice_scorer/dict/loader.py:44-73, 85-107, 159-169; coverage/__main__.py:155-160; configs/coverage.yaml (lattice.unk_pos_id: 1851)
- **Confidence**: high
- **Why it matters here**: Neural-free edge scores (`-α * conn[prev.rid][next.lid]`, spec §7.4) can be one fancy-index gather per end position. The loader parses a 36 MB text file line by line in Python on each run (load time not measured here); eval.py will pay this each invocation.

## Finding: Node costs are raw Mozc integers with no score scale

- **Claim**: `Node.cost` is the Mozc integer cost (dictionary cost, or 32767 / 16383 for unknown/identity nodes); no code converts costs to log-scores. Spec §7.5 defines the neural-free mode as `node_score = -β * mozc_cost` and §7.4 edges as `-α * conn_cost`; no β or α exists in code or config.
- **Source**: lattice/node.py:8-21; lattice/build.py:104-124, 175-194; lattice_scorer_spec.md §7.4-7.5
- **Confidence**: high
- **Why it matters here**: Viterbi top-1 and N-best order are invariant to a shared positive scale (β=α), but the β:α ratio changes them, and marginals, 切れ目確率, and any calibration are strongly temperature-dependent (costs are in the thousands, so β=α=1 gives near-one-hot marginals). The baseline's β/α values are an unrecorded design choice that M002 must fix in config.

## Finding: classify_row discards the lattice and gold DAG

- **Claim**: `classify_row` builds the lattice and gold DAG and returns only a reason string; there is no function that yields (row, NormalizedReading, Lattice, GoldDag) for covered rows. Filter checks (length 2..60, kanji in reading, number/latin read as kana) are inline in `classify_row`.
- **Source**: lattice_scorer/src/lattice_scorer/coverage/classify.py:105-135
- **Confidence**: high
- **Why it matters here**: eval.py and eval-set construction need the same filters and the built lattice; reusing coverage logic means refactoring `classify_row` into a reusable step (or duplicating it, which risks the eval set's 被覆率 diverging from the M001 coverage definition).

## Finding: The dataset has no held-out split and rows carry no stable id

- **Claim**: Only `train_wikipedia.jsonl` and `train_llm-jp-corpus-v3.jsonl` are known (`SUBSETS`); `Row` has `source, input, output, left_context` and no row index or hash. `sample_rows` returns rows only; under `buffered_shuffle` the selected set depends on seed, buffer_size, and n, and the stream position of a selected row is not recorded.
- **Source**: lattice_scorer/src/lattice_scorer/data/stream.py:14-61; data/sample.py:1-76; configs/coverage.yaml sampling block
- **Confidence**: high
- **Why it matters here**: M002 SC3 needs a fixed ~5,000-sentence eval file provably disjoint from training samples. Nothing in code can currently express "this row is eval, never train" across separate sampling runs; a deterministic partition key (e.g. stream index or content hash) and a check command must be built. Duplicate rows inside the dataset (not measured) would defeat a position-only split.

## Finding: Partial-input samples and 区切り boundaries are not implemented

- **Claim**: No code truncates a reading at a gold-path node boundary (spec §6.4) or maps lattice paths to bunsetsu; gold may contain several paths (`GoldDag.paths()` yields all), so "the" gold segmentation is not unique.
- **Source**: grep of src/ (no truncation/segment code); lattice/gold.py:12-49; spec §6.4, §8.2, §9
- **Confidence**: high
- **Why it matters here**: The eval set's 途中入力 subset and 区切り F1 both need a rule choosing among multiple gold paths (and their segmenter-derived boundaries). Changing that rule later invalidates M003's baseline comparison (ROADMAP M002 risk 3).

## Finding: Lattice size is bounded only per span; Python DP cost is unmeasured

- **Claim**: `build_lattice` scans every start and every length up to `max_word_len` (16), keeping up to `topk_per_span` (32) dictionary nodes per span plus unpruned unknown/identity nodes; readings can be up to 60 characters after the length filter. No timing of lattice construction or path DP exists in tests or reports.
- **Source**: lattice/build.py:157-198; configs/coverage.yaml (reading_length max 60, lattice block)
- **Confidence**: medium (structure high; actual per-row node counts not measured)
- **Why it matters here**: Up to 32 nodes × 16 lengths per start implies thousands of nodes and edges per long reading; a pure-Python edge loop for forward/backward/N-best over 5,000 sentences may be slow, and SYNTHESIS flags the batched-forward timing as a low-confidence M2 wave-1 check.

## Finding: Full offline test suite passes; real-data checks are skipped by default

- **Claim**: 136 passed, 4 skipped offline. The real-Mozc loader test (expects 60 SPELLING_CORRECTION rows, connection size) runs only when `lattice_scorer/data/mozc/id.def` exists; the dataset/fetch network tests need `LATTICE_NETWORK_TESTS=1`.
- **Source**: command in Checks run; lattice_scorer/tests/conftest.py:10-35
- **Confidence**: high
- **Why it matters here**: M002 SC1 (`uv run pytest` passes) can be satisfied without any real Mozc data present; tests that need the real dictionary (eval smoke, segmenter rules against the real segmenter.def) will silently skip in a fresh worktree unless the plan requires the data or a fixture.

## Apparent intent

- The package is being grown along spec §4/§12 milestone by milestone: next come `crf/` (pure Python reference, later tensor-batched for M003 training), a segmenter beside the dict loader, and `eval.py` as a third `python -m`-style CLI driven by a strict yaml config like coverage — based on SYNTHESIS "For the planner" walking skeleton and the coverage CLI's shape (inference).
- The reference DP is expected to become the Rust (sweet-ime) port's oracle, so clarity and exactness over speed in Python, with a separate batched torch path for training — based on spec §8.2 "Python 参照実装", §10.1, and the brute-force test style (inference).

## Open questions for define

- Neural-free scale: what β and α (or temperature) does the baseline use for N-best and marginals — fixed 1/1, a Mozc-like constant, or fitted on held-out data? Top-1 is unaffected; marginals are not.
- Eval-set disjointness: partition by stream position, by content hash, or by a dedicated seeded hold-out range — and should duplicates of an eval sentence elsewhere in the stream be excluded from training?
- Eval-set population: only covered rows (gold path exists), or all filtered rows with coverage reported alongside? M001 report recommends excluding number/latin-read rows and taking equal covered counts per subset.
- With several gold paths, which one defines gold bunsetsu boundaries and the partial-input cut points (e.g. lowest neural-free cost gold path, or any-match)?
- Should the CRF numerator use `GoldDag.state_edges` (exact) and thereby make `state_edges` part of the written interface?
- Does M002's CRF need a batched torch implementation now (timing check), or only a Python reference with the torch batching deferred to M003?

## Blocked areas

- Real-data behavior in the sidecar — `lattice_scorer/data/` is git-ignored and absent there; one loader test skipped. Formats were read from the primary worktree's data files without running project code there.
- Dataset duplicate rate and per-row lattice sizes — not measured (would require network streaming and real Mozc data).

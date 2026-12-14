---
id: T007
title: Export the fixed eval set as a byte-stable sweet-ime JSONL under the git-ignored data tree
wave: 2
deps: []
status: done
agent: build_T007
base: 8fd54de5b64fa6700779d370c6cd71b465b409a1
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/sweetime.py
  - lattice_scorer/tests/test_sweetime.py
---

# T007 — Export the fixed eval set as a byte-stable sweet-ime JSONL under the git-ignored data tree

## Context

Spec §12 M4: the fixed eval set is written as JSONL for the sweet-ime bench
against zenz (the bench itself is out of scope). SYNTHESIS Settled
"sweet-ime JSONL": keys in fixed order `left_context` (`""` when absent),
the dataset's katakana `input` as-is (partial rows cut), `output`, and the
normalized `reading`; row count and manifest order equal the fixed eval set;
byte-identical on rebuild; written under git-ignored `data/`; its
description states that the set covers only lattice-covered sentences. All
fields are already in the regenerated eval text
`data/evalset/m002` (eval.jsonl) (`evalset regenerate`): `input` is cut at the
original offset of the partial cut, `left_context` may be `None`, and the
normalized reading is recomputed with the normalizer
(evidence-codebase.md "sweet-ime JSONL inputs are all present"). The M002
eval set, its config, manifest, and code are frozen.

## Approach

- New module `lattice_scorer/src/lattice_scorer/sweetime.py` with a CLI
  (`uv run python -m lattice_scorer.sweetime --config configs/evalset.yaml --out data/sweetime/m002-eval.jsonl`):
  load the eval-set config with `lattice_scorer.evalset.config.load_evalset_config`,
  read and verify the regenerated text against the manifest with the M002
  helpers (`lattice_scorer.evalset.build.parse_text` / `read_manifest`, or
  `lattice_scorer.evaluation.load_inputs`), and the normalizer with
  `lattice_scorer.normalize.load_normalizer`. Import only; do not edit any
  file under `lattice_scorer/src/lattice_scorer/evalset/` or `lattice_scorer/src/lattice_scorer/evaluation/`.
- One line per manifest row in manifest order: a JSON object with keys
  exactly `left_context`, `input`, `output`, `reading` in that order;
  `left_context` is the row's raw left context (not truncated) or `""` when
  absent; `input`/`output` are the record's (cut for partial rows);
  `reading` is `normalizer.normalize(input).text`. Serialize with
  `ensure_ascii=False`, fixed separators, `\n` line ends, UTF-8 without BOM,
  so a rebuild is byte-identical (E11 via SC2).
- Also write `<out stem>.meta.json` beside it: `rows`, `evalset_manifest`,
  `evalset_manifest_sha256`, `keys` (the key order), `jsonl_sha256`,
  `dataset_revision`, and a `description` (Japanese) saying that the set
  holds only sentences the Mozc-dictionary lattice covers (coverage 62%), so
  a zenz bench on it is biased toward lattice-covered sentences, and that
  neither zenz nor Mozc has been compared directly (N5 is judged in T009's
  report; this file carries the same caveat). Write both files atomically.
- Refuse (exit 2, `error: ...`) an `--out` path outside the git-ignored
  `lattice_scorer/data/` tree, a missing or manifest-mismatched text file,
  or a missing normalization table; progress on stderr.
- N1 is criterion-checked: nothing here is committed; the Verify asserts that
  `git ls-files lattice_scorer` lists no eval-set JSONL (only run logs
  named `*log.jsonl` under `lattice_scorer/reports/` are tracked `.jsonl`
  files; LESSONS 002 scopes the check to `lattice_scorer`).
- Tests `lattice_scorer/tests/test_sweetime.py`: offline on a tiny synthetic
  eval set and manifest (the fixture style of `lattice_scorer/tests/test_eval_cli.py`): the
  E10 test below; byte-identical rebuild; manifest order and row count;
  error exits; plus an env-gated test (`LATTICE_SWEETIME_JSONL` names a
  CLI-produced file, skipped when unset) checking 5,000 lines, key order on
  every line, `left_context` never null, row order matching
  `lattice_scorer/evalsets/m002/manifest.tsv`, and the sibling meta's `jsonl_sha256`.

## Interface contract

- None

## Intent coverage

- SC2

## Acceptance criteria

1. SC2: `uv run python -m lattice_scorer.sweetime --config configs/evalset.yaml --out data/sweetime/m002-eval.jsonl` writes one UTF-8 JSON object per line with `left_context`, `input`, `output`, `reading`; 5,000 lines in manifest order; a second run gives a byte-identical file (`cmp`); the file lives under git-ignored `lattice_scorer/data/`, and HEAD's `git ls-files lattice_scorer` lists no eval-set `.jsonl` (only `*log.jsonl` run logs under `lattice_scorer/reports/`).
2. E10 (held-out, `test_e10_jsonl_fields_and_key_order`): JSONL の `left_context` は、データセットで値がないとき空文字列 `""`。`input` はデータセットのカタカナをそのまま（途中入力は切った位置まで）。`reading` は正規化後の読み。キーの順序は固定. The test covers a row with `None` context, a partial row (input cut, reading of the cut input), a full row whose katakana input differs from its normalized hiragana reading, and the exact key order.
3. The sibling `m002-eval.meta.json` records row count, manifest sha256, key order, JSONL sha256, and the coverage-bias description; no file under `src/lattice_scorer/evalset/`, `configs/evalset.yaml`, or `evalsets/m002/` changes.

## Verify

```bash
test -s lattice_scorer/tests/test_sweetime.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest -rs test_sweetime.py test_evalset.py && cd .. && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.sweetime --config=configs/evalset.yaml --out=data/sweetime/m002-eval.jsonl && cd data/sweetime && cp m002-eval.jsonl first.jsonl && cd ../.. && uv run python -m lattice_scorer.sweetime --config=configs/evalset.yaml --out=data/sweetime/m002-eval.jsonl && cd data/sweetime && cmp first.jsonl m002-eval.jsonl && cd ../.. && cd tests && LATTICE_SWEETIME_JSONL=$PWD/../data/sweetime/m002-eval.jsonl uv run pytest -rs test_sweetime.py' && test -z "$(git ls-files lattice_scorer | grep '\.jsonl$' | grep -v '^lattice_scorer/reports/.*log\.jsonl$')"
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T007: added `lattice_scorer.sweetime` (CLI `--config`/`--out`; reads text via `evaluation.load_inputs` against the manifest; writes `{left_context,input,output,reading}` compact UTF-8 JSONL plus `<stem>.meta.json` atomically; refuses `--out` outside `lattice_scorer/data/` or not `.jsonl`, missing/mismatched text, missing normalization table, with exit 2) and `tests/test_sweetime.py` (E10, byte-identical rebuild, manifest order/count, meta, error exits, env-gated real-file check). Real export: 5,000 rows, description coverage 62% (5000/8064). Verify (dispatch_driver verify): pass, exit 0 — 29 passed/1 skipped, cmp identical, env-gated 13 passed, no tracked eval-set .jsonl.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t007-verify): pass, exit 0; output tail:
  ```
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
  regenerating 5000 rows at revision 7d9c9ea36347b638a627c1d264da48ebc7eb38aa ...
  wrote 5000 rows to /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t007-verify/lattice_scorer/data/evalset/m002/eval.jsonl
  read 5000 eval-set rows matching evalsets/m002/manifest.tsv
  wrote 5000 rows to data/sweetime/m002-eval.jsonl and data/sweetime/m002-eval.meta.json
  read 5000 eval-set rows matching evalsets/m002/manifest.tsv
  wrote 5000 rows to data/sweetime/m002-eval.jsonl and data/sweetime/m002-eval.meta.json
  ```

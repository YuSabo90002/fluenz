---
id: T003
title: Add the simplified segmenter that applies Mozc segmenter.def directly over id.def POS strings
wave: 1
deps: []
status: pending
agent: null
base: null
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/segmenter.py
  - lattice_scorer/tests/test_segmenter.py
---

# T003 — Add the simplified segmenter that applies Mozc segmenter.def directly over id.def POS strings

## Context

Spec §8.2: grouping word nodes into bunsetsu follows Mozc's segmenter rules
(src/data/rules/segmenter.def in the Mozc repository); a simplified implementation is allowed if
its source and differences are commented. SYNTHESIS Settled "Segmenter":
first-match over the left node's rid POS and the right node's lid POS from
id.def, BOS/EOS always a boundary, default true, no special_pos.def.
evidence-codebase.md found the real file's syntax exceeds the old SYNTHESIS
sentence: 101 rule lines; fields separated by whitespace runs (at least one
line uses two spaces); regex-style alternation like `(アラビア数字|漢数字)`
inside a comma field; patterns with fewer than the 7 comma fields of id.def
POS strings (e.g. `名詞,数,アラビア数字`, prefix match); `*` for a field; a final
`* * true` default. A parser written only to "`*` matches one field" would
silently fall through to the default and skew 区切り F1 (INTENT Risks). The
file is fetched by `python -m lattice_scorer.dict.fetch` into the git-ignored
lattice_scorer/data/mozc/segmenter.def; id.def POS strings come from
`MozcDict.pos` (or `lattice_scorer.dict.loader.load_id_def`).

## Approach

- New module `lattice_scorer/src/lattice_scorer/segmenter.py` beside
  `normalize.py`. Each rule line: left pattern, right pattern, `true`/`false`,
  split on whitespace runs; comments and blank lines skipped. A pattern is a
  comma-separated field list; each field is `*`, a literal, or a
  parenthesized `|` alternation of literals; a pattern with k fields matches a
  POS string whose first k comma fields match (prefix match). Malformed lines
  raise `ValueError` with file:line (repo convention).
- Precompute the decision per (rid, lid) lazily or as a table over the 2672
  POS ids; `is_boundary` must be cheap enough for 5,000-sentence evaluation.
- Module docstring: cite spec §8.2, SYNTHESIS "Segmenter", the Mozc commit,
  and list the differences from Mozc (no special_pos.def, no generator-side
  semantics beyond the three syntax features above; prefix matching for short
  patterns is inferred from the file, not checked against Mozc's generator —
  evidence-codebase.md confidence medium).
- Tests in `lattice_scorer/tests/test_segmenter.py`: synthetic rule text and
  POS tables for alternation, short-pattern prefix matching, `*`, double-space
  separation, first-match order, default true, BOS/EOS id 0; and a real-file
  test through the `mozc_dir` fixture (`lattice_scorer/tests/conftest.py`) that parses the
  fetched `segmenter.def`, asserts `rule_count == 101`, and asserts every
  non-default rule's left and right patterns each match at least one id.def
  POS string — a rule matching nothing would mean a silent parse fall-through.
  If a real rule legitimately matches no POS at the pinned commit, list it in
  the test by line number with the reason rather than loosening the check.
- Not in scope: wiring into marginals or eval (T005 does), loader changes,
  special_pos.def.

## Interface contract

- `lattice_scorer.segmenter.load_segmenter(segmenter_def: pathlib.Path, pos: Mapping[int, str]) -> Segmenter`, where `pos` is `MozcDict.pos` (id.def id to POS string); a malformed rule line raises `ValueError` naming file and line.
- `lattice_scorer.segmenter.Segmenter.is_boundary(rid_prev: int, lid_next: int) -> bool` is True when either id is 0 (BOS/EOS); otherwise it is the value of the first rule whose left pattern matches `pos[rid_prev]` and whose right pattern matches `pos[lid_next]`, and True when no rule matches; `Segmenter.rule_count: int` is the number of parsed rules, 101 at Mozc commit `40437a0731f6b358a5478b74f346e8c121c37342`.

## Intent coverage

- None

## Acceptance criteria

1. `load_segmenter` parses the fetched pinned `segmenter.def` with `rule_count == 101`, and every non-default rule's left and right patterns each match at least one id.def POS string (or are listed in the test with line number and reason).
2. Synthetic tests prove `(a|b)` alternation, prefix matching for patterns shorter than 7 fields, `*`, whitespace-run splitting, first-match precedence, default true, and `is_boundary` True whenever either id is 0.
3. The module docstring names the source file and Mozc commit and lists the differences from Mozc's segmenter.
4. `uv run pytest tests/test_segmenter.py` passes with the real-file test executed (Mozc fetched first), and the existing suite still passes.

## Verify

```bash
test -s lattice_scorer/tests/test_segmenter.py && test -s lattice_scorer/src/lattice_scorer/segmenter.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd data/mozc && test -s segmenter.def && cd ../../tests && uv run pytest -rs test_segmenter.py && cd .. && uv run pytest'
```

Heavy: no

## Log

- 2026-12-13 — created by planner

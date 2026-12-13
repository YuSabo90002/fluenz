---
id: T007
title: Correct lattice_scorer_spec.md §6.1, §3, and §8.2 per DOCS-AUDIT 10 and 11
wave: 2
deps: [T001]
status: pending
agent: null
base: null
worktree: null
task_branch: null
files:
  - lattice_scorer_spec.md
---

# T007 — Correct lattice_scorer_spec.md §6.1, §3, and §8.2 per DOCS-AUDIT 10 and 11

## Context

DOCS-AUDIT rows 10 and 11 were ruled fix-doc ("3a", 2026-12-13); research
confirmed the facts (SYNTHESIS "Spec fix-doc edits (DOCS-AUDIT #10, #11)").
#10, spec §6.1: the dataset is two files — `train_wikipedia.jsonl`
(Feb-2024 Japanese Wikipedia, CC BY-SA 4.0) and `train_llm-jp-corpus-v3.jsonl`
(llm-jp-corpus-v3 CC-MAIN-2023-40, ODC-BY plus the Common Crawl terms of use,
about 89% of the bytes) — so "大部分は CC BY-SA 4.0" is wrong by volume;
fields are `input`, `output`, `left_context` (nullable); `input` contains
symbols, digits, and spaces besides katakana; the reading-tool claim is only
implied by the card and must be reworded as "built using MeCab,
ipadic-NEologd and jaconv (per the dataset card acknowledgments)". #11, §3 and
§8.2: `segmenter.def` lives at src/data/rules/segmenter.def, not in
src/data/dictionary_oss/; `dictionary0*.txt` has an optional 6th column
`SPELLING_CORRECTION`.

## Approach

- Edit only the sentences these facts touch, in the spec's Japanese style.
  Add no new claims beyond the confirmed facts (INTENT N5).
- §6.1: replace the license sentence with per-file licenses and the ~89%
  byte share; name both files and the three fields (left_context nullable);
  state that the reading input also contains symbols, digits, and spaces;
  reword the reading-tool sentence to attribute it to the dataset card
  (use the word `データセットカード`).
- §3: list src/data/rules/segmenter.def separately from the
  src/data/dictionary_oss/ files and note the optional 6th column
  `SPELLING_CORRECTION` of `dictionary0*.txt`. §8.2: the segmenter rule file
  reference names src/data/rules/segmenter.def.
- Keep the rest of the document unchanged. The DOCS-AUDIT Planned column is
  updated by the plan phase, not by this task.

## Interface contract

- Devshell command form: from the repo root, nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run ...' runs uv and every Python process it starts inside the buildFHSEnv environment defined by flake.nix (pinned by flake.lock).

## Intent coverage

- SC5

## Acceptance criteria

1. SC5: `lattice_scorer_spec.md` §6.1, §3, and §8.2 match the DOCS-AUDIT 10 and 11 findings: the phrase `大部分は CC BY-SA 4.0` is gone; §6.1 names `train_wikipedia.jsonl` with CC BY-SA 4.0 and `train_llm-jp-corpus-v3.jsonl` with ODC-BY and the Common Crawl terms, states the ~89% byte share, names `input`, `output`, and `left_context`, mentions symbols/digits/spaces in the input, and attributes the MeCab + ipadic-NEologd + jaconv reading claim to the `データセットカード`; §3 and §8.2 name src/data/rules/segmenter.def, and §3 mentions `SPELLING_CORRECTION`.
2. No other section changes meaning (diff limited to §3, §6.1, §8.2).

## Verify

```bash
test -s lattice_scorer_spec.md && nix develop -c sh -c 'f=lattice_scorer_spec.md; ! grep -q "大部分は CC BY-SA 4.0" $f && grep -q "train_wikipedia.jsonl" $f && grep -q "train_llm-jp-corpus-v3.jsonl" $f && grep -q "ODC-BY" $f && grep -q "89" $f && grep -q "left_context" $f && grep -q "データセットカード" $f && grep -q "SPELLING_CORRECTION" $f && test "$(grep -c "src/data/rules/segmenter[.]def" $f)" -ge 2 && sed -n "/^## 3\./,/^## 4\./p" $f | grep -q "src/data/rules/segmenter[.]def" && sed -n "/^### 8\.2/,/^## 9\./p" $f | grep -q "src/data/rules/segmenter[.]def" && sed -n "/^### 6\.1/,/^### 6\.2/p" $f | grep -q "ODC-BY"'
```

Heavy: no

## Log

- 2026-12-13 — created by planner

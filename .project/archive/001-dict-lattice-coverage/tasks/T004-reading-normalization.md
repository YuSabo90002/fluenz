---
id: T004
title: Implement the config-driven reading normalizer with a normalized-to-original offset map
wave: 2
deps: [T001]
status: done
agent: build_T004
base: a9f45313815ffe3af8c5b62deb5aabe33b366fd8
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/normalize.py
  - lattice_scorer/configs/normalization.yaml
  - lattice_scorer/tests/test_normalize.py
---

# T004 — Implement the config-driven reading normalizer with a normalized-to-original offset map

## Context

One normalization function, defined by a rule table in config, is applied
identically to Mozc dictionary keys at load time and to dataset readings
(SYNTHESIS "Reading normalization rules"). In order it applies Mozc
`NormalizeReading`: full-width ASCII → half-width ASCII; half-width katakana →
full-width katakana; katakana → hiragana by code point (ヴ → ゔ, ー kept
literally); voiced-sound-mark folding (combining U+3099/U+309A and half-width
voiced marks → precomposed). Extra rules: `〜` (U+301C) maps to `～` (U+FF5E,
the form Mozc keys use); ヵ → か and ヶ → け (the dictionary has no ゕ/ゖ keys;
jaconv, which built the dataset, produces ゕ/ゖ — map those to か/け too). No
NFKC (it changes 9–12% of inputs in ways Mozc keys do not mirror). No
collapsing of ー runs (keys contain `ーー`). No long-vowel expansion. Because
half-width voiced kana fold two characters into one, the function returns an
offset map from normalized positions to the original string; spans use
normalized coordinates and exports keep the original text.

## Approach

- The rule table lives in `lattice_scorer/configs/normalization.yaml` (rules
  as data: ordered steps and explicit character mappings); the code
  interprets it. Changing a mapping in the yaml must change behaviour without
  code edits.
- Kanji, Latin letters, digits, symbols, and spaces pass through (after the
  width fold); never drop or rewrite characters outside the table.
- Pitfalls to pin in tests: ヵ/ヶ, 〜 vs ～, ーー kept, ヴ → ゔ, `ｶﾞ` → `が`
  with a 2-to-1 offset, combining-mark folding, full-width ASCII (including
  `（`, `～`) folded by the width step on both sides so `（` meets Mozc's `(`
  key, and NFKC-only changes (for example `①` or `㍍`) not applied.
- Do not import or modify `lattice_scorer.dict` or `lattice_scorer.data`;
  consumers wire the normalizer in.

## Interface contract

- Devshell command form: from the repo root, nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run ...' runs uv and every Python process it starts inside the buildFHSEnv environment defined by flake.nix (pinned by flake.lock).
- Package environment: after uv sync --extra cpu in lattice_scorer, package `lattice_scorer` (src layout, editable install) imports, with torch==2.15.0 (CPU build), onnxruntime, datasets, numpy, pyyaml, and pytest installed; later tasks add no dependencies.
- `lattice_scorer.normalize.NormalizedReading`: frozen dataclass `(text: str, offsets: tuple[int, ...])` with `len(offsets) == len(text) + 1`, `offsets[0] == 0`, `offsets[-1] == len(original)`, non-decreasing; normalized character `i` comes from `original[offsets[i]:offsets[i + 1]]`.
- `lattice_scorer.normalize.load_normalizer(path: pathlib.Path) -> Normalizer`; `Normalizer.normalize(original: str) -> NormalizedReading`; `Normalizer.normalize_key(key: str) -> str` equals `normalize(key).text`; the default rule table is lattice_scorer/configs/normalization.yaml.

## Intent coverage

- None

## Acceptance criteria

1. `normalize("ヴァイオリンヵ月ヶ所ーー")` text equals `ゔぁいおりんか月け所ーー` (ー runs not collapsed, kanji pass through), and `normalize("〜").text == normalize("～").text`.
2. `normalize("ｶﾞｷﾞ")` text equals `がぎ` with `offsets == (0, 2, 4)`; the sequence `か` followed by combining U+3099 folds to `が` with offsets `(0, 2)`.
3. Full-width ASCII `ＡＢＣ１２３` becomes `ABC123`; `、`, `。`, `・`, `①` and `㍍` are unchanged (no NFKC).
4. Editing a mapping in a copy of `normalization.yaml` (in `tmp_path`) and loading it changes the output accordingly; `normalize_key(k) == normalize(k).text` for every test input.

## Verify

```bash
test -s lattice_scorer/tests/test_normalize.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest test_normalize.py'
```

Heavy: no

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T004: implemented `normalize.py` (NormalizedReading, Normalizer, load_normalizer with default `configs/normalization.yaml`) interpreting ordered `map`/`shift`/`compose` steps from the yaml; steps: 〜→～, full-width ASCII shift, half-width katakana map, katakana→hiragana shift (U+30A1–U+30F6), voiced-mark compose (U+3099/U+309A/U+FF9E/U+FF9F), ゕ/ゖ→か/け, unpaired half-width marks→゛/゜. No NFKC, no ー collapsing. Offsets composed per step. Verify (dispatch_driver verify): pass, 29 passed.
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

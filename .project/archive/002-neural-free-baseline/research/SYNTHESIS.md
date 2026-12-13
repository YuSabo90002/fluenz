# Synthesis — M002 neural-free-baseline

<!-- Milestone-mode synthesis: Settled lines only, citing the program
     .project/SYNTHESIS.md, CHARTER.md, ROADMAP.md M002, and the approved
     INTENT.md user rulings. -->

## Settled

- Milestone scope — ROADMAP.md M002 neural-free-baseline: lattice CRF forward (batched, log space), Python reference viterbi/nbest/marginals, simplified segmenter, neural-free scoring, fixed ~5,000-sentence eval set disjoint from training, eval.py core metrics per subset and partial/full input, brute-force tests, batched-forward timing, milestone report (ROADMAP.md M002; INTENT.md approved 2026-12-13)
- Package location and tooling — `lattice_scorer/` at repo root, uv, PyTorch, onnxruntime, datasets; Python `>=3.11`, develop on 3.12 (CHARTER.md Constraints; program SYNTHESIS.md Settled "Package location", "Package manager"; Decisions "Python version")
- NixOS environment — commands run prefixed with `nix develop -c` from the repo root inside the buildFHSEnv devShell; no host change (program SYNTHESIS.md Decisions "Python interpreter source on NixOS")
- Compute and torch — M002 is CPU-only; torch 2.15.0 from the explicit `whl/cpu` index via `uv sync --extra cpu`; the rocm extra stays deferred to M003 (program SYNTHESIS.md Decisions "Training compute per milestone", "Torch installation and indexes"; .project/LESSONS.md)
- CRF loss — log-space lattice forward, batched by (batch, end position), -inf masking, numerator on the gold-restricted lattice; fp32 for forward and logsumexp (program SYNTHESIS.md Settled "CRF loss"; Decisions "Training numerics")
- Gold-restricted numerator — computed over `GoldDag.state_edges` (node × output-position states), which becomes a written interface; node-level `edges` alone over-admits paths (INTENT.md Scope: in and User rulings 2026-12-13; evidence-codebase.md § GoldDag.edges is a lossy projection)
- Neural-free scoring — `node_score = -β * mozc_cost`, `edge_score = -α * conn_cost[prev.rid][next.lid]`, β = α as one shared value fitted by 1-D grid search maximizing gold-path log-likelihood on a small dev split taken from the training partition, recorded in config and report (spec §7.4–§7.5; INTENT.md Scope: in and User rulings)
- Segmenter — apply `src/data/rules/segmenter.def` directly: first-match over left rid POS and right lid POS from id.def, BOS/EOS always a boundary, default true, no special_pos.def; whitespace-run splitting, `(a|b)` alternation, prefix match for patterns shorter than 7 fields; all 101 rules parse; source and differences in a code comment (program SYNTHESIS.md Decisions "Segmenter"; INTENT.md Scope: in; evidence-codebase.md § segmenter.def is fetched but never parsed)
- Unknown-node costs and POS — existing M001 lattice defaults (32767 / 16383, POS id 1851 `名詞,一般,*,*,*,*,*`) are reused unchanged (program SYNTHESIS.md Decisions "Unknown-node costs"; M001 archive)
- Eval-set partition — deterministic content hash of normalized reading + `output` assigns each row to eval or train; identical content always lands in the same partition; a check command reports 0 overlap (INTENT.md SC3, E11, User rulings)
- Eval-set content — per subset 2,500 rows that pass the M001 filters and have a gold path; half converted to partial input with a seeded cut at a node boundary of the highest-scoring gold path, output cut at the matching `state_edges` position; committed as a manifest without text; text regenerated under git-ignored `lattice_scorer/data/` (INTENT.md SC3, E9, N3, User rulings)
- Gold boundaries — the highest neural-free-scoring gold path (ties by E2 order) through the segmenter defines gold 区切り; boundaries counted in normalized-reading positions, micro F1 (INTENT.md E7)
- Metrics definitions — top-N over distinct surfaces, N config default 10; exact surface match against original `output`; CER = total code-point Levenshtein edits / total gold characters; empty cells report n/a (INTENT.md E5, E6, E8)
- Coverage CLI unchanged — refactoring `classify_row` must keep M001 coverage output identical for the same config (INTENT.md Scope: out)
- Rows without a gold path — dropped and counted, no virtual nodes (program SYNTHESIS.md Settled "Rows without a gold path")
- Vetoes — no neural training, augmentation, calibration/ECE, latency, sweet-ime JSONL, ONNX export, number conversion, mid-word partial input (CHARTER.md vetoes; ROADMAP.md M002 Scope: out)
- DOCS-AUDIT alignment — row 6 (viterbi/nbest/marginals) is absorbed by an M002 task; rows 5, 7, 9 are partly in scope and stay queued; row 12 is fix-code for M003 (DOCS-AUDIT.md User rulings; user choice 2026-12-13 "#6 だけ吸収")
- Success criteria and edges — INTENT.md SC1–SC4, held-out edges E1–E9, criterion edges E10–E11, judgment prohibitions N2 and N4 (INTENT.md)

## For the planner

- **Wave-1 blockers**: the batched log-space forward in torch (CPU) and the Python reference Viterbi/N-best/marginals checked against brute force on hand-made lattices, plus a timing check of the batched forward on real-size lattices (program SYNTHESIS.md For the planner "M2 wave 1"; Still unknown "Real-scale throughput"). The exact numerator over `state_edges`.
- **Walking skeleton**: load the dictionary, build lattices for sampled rows via the reusable filter/lattice/gold step, score them neural-free, run Viterbi and N-best, apply the segmenter, and have `eval.py` report top-1/top-N, CER, 区切り F1, and coverage per subset and partial/full on the fixed eval set built from the hash partition.
- **Pitfalls → tasks**: per-sample Python DP serializing batches → CRF task (batched by end position, fp32; record timing). segmenter.def alternation and short patterns silently falling to the default → segmenter task (parse all 101 rules, test). Node-level gold edges over-admitting paths → CRF numerator over `state_edges`. Eval set drifting between milestones → eval-set task fixes partition, sampling, cut rule, and gold-path choice with an idempotent regeneration check. Dataset text leaking into the public repo → manifest without text columns. Real-data tests silently skipping in a fresh worktree → the plan names which Verify fetches Mozc data. Python-loop cost of 5,000-sentence N-best/marginals → eval task measures runtime.

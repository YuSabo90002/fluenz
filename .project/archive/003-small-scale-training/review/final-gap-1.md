# Gap Review — 1: project Verify

Reviewed HEAD: cd8ffbad2a24afcd07290d3e3b685ed8bc526b42
Gap verdict: pass
Risk: project Verify
Waves checked: 1, 2, 3

## Checked evidence

- **Check**: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.evalset check --config=configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python eval.py --mode compare --config=configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke && LATTICE_COMPARE_JSON=$PWD/data/eval-compare-smoke/compare.json LATTICE_TRAIN_LOG=$PWD/data/runs/smoke-causal/log.jsonl uv run pytest -rs tests/test_eval_compare.py tests/test_train.py'`
- **Observed**: Exit 0; exact stdout and stderr are in the command/commit ledger entry.
- **Reference**: .project/build/verify-ledger.jsonl — cd8ffbad2a24afcd07290d3e3b685ed8bc526b42, command above

## Finding

- **Found**: Project Verify passed at the reviewed commit.
- **Fix direction**: none

# Gap Review — 1: project Verify

Reviewed HEAD: 51af59f6f92873ecfdbbaf9edcf9b7adced09e52
Gap verdict: pass
Risk: project Verify
Waves checked: 1, 2, 3

## Checked evidence

- **Check**: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv lock --check && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.evalset check --config=configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --stop-after-shards 1 && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --workers 1 --out-dir data/trainset/smoke-parallel-serial && diff -r -x build-log.jsonl data/trainset/smoke-parallel data/trainset/smoke-parallel-serial && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke-parallel.yaml && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python train.py --config=configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast && uv run python eval.py --mode compare --config=configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke && uv run python eval.py --mode full --config=configs/eval-full-smoke.yaml --out-dir data/eval-full-smoke && uv run python -m lattice_scorer.sweetime --config=configs/evalset.yaml --out=data/sweetime/m002-eval.jsonl && cd tests && LATTICE_COMPARE_JSON=$PWD/../data/eval-compare-smoke/compare.json LATTICE_FULL_JSON=$PWD/../data/eval-full-smoke/full.json LATTICE_SWEETIME_JSONL=$PWD/../data/sweetime/m002-eval.jsonl LATTICE_TRAIN_LOG=$PWD/../data/runs/smoke-causal/log.jsonl uv run pytest -rs test_eval_compare.py test_train.py test_eval_full.py test_sweetime.py'`
- **Observed**: Exit 0; exact stdout and stderr are in the command/commit ledger entry.
- **Reference**: .project/build/verify-ledger.jsonl — 51af59f6f92873ecfdbbaf9edcf9b7adced09e52, command above

## Finding

- **Found**: Project Verify passed at the reviewed commit.
- **Fix direction**: none

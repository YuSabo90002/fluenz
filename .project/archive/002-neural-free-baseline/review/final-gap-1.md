# Gap Review — 1: project Verify

Reviewed HEAD: e42d728dc8c5aa1997872f4fd3863c50b7828703
Gap verdict: pass
Risk: project Verify
Waves checked: 1, 2, 3

## Checked evidence

- **Check**: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.evalset build --config configs/evalset.yaml --out-dir data/evalset-rebuild && cmp data/evalset-rebuild/manifest.tsv evalsets/m002/manifest.tsv && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python -m lattice_scorer.evalset check --config configs/evalset.yaml && uv run python eval.py --config configs/eval.yaml --mode neural-free --out-dir data/eval'`
- **Observed**: Exit 0; exact stdout and stderr are in the command/commit ledger entry.
- **Reference**: .project/build/verify-ledger.jsonl — e42d728dc8c5aa1997872f4fd3863c50b7828703, command above

## Finding

- **Found**: Project Verify passed at the reviewed commit.
- **Fix direction**: none

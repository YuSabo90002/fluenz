# ONNX parity and latency check

## Metadata

- checkpoint: `data/runs/m004-2m-causal/checkpoint.pt`
- checkpoint_sha256: `f40b558610998b2e0d2bc8af9efb117bbbc638a91d81a528d3d5028e74d37aa3`
- step: `62500`
- direction: `causal`
- alpha: `0.0012388319009914994`
- vocab_size: `8516`
- cand_hidden: `384`
- cost_mean: `7526.238698985087`
- cost_std: `7628.673827492459`
- onnx_dir: `data/export/m004-2m-causal`
- cand_encoder_sha256: `a96b4420ef0c9a5da453b256ccb84b5dc60b00b23fffb47c6c0cc939bdb95e46`
- scorer_sha256: `94067f3ee32b7aa61ece771dd4550df450aadb47b327e7176df9e273d866a374`
- attachment_sha256: `50ecd49e6ee90f0a350e93fe255861f223bb262fbd736ade13d1163dab3ce8ac`
- dim_params: `{"cand_encoder": {"surface_ids": ["N", "S"], "surface_len": ["N"], "cand_vec": ["N", 384]}, "scorer": {"tokens": ["L"], "read_offset": [], "node_start": ["N"], "node_end": ["N"], "cand_vec": ["N", 384], "node_lid": ["N"], "node_rid": ["N"], "node_cost": ["N"], "node_unk": ["N"], "node_score": ["N"]}}`
- export_example: `{"cand_encoder": {"N": 40, "S": 4}, "scorer": {"L": 24, "N": 40}}`
- config: `configs/export-check.yaml`
- config_sha256: `18e45d0663d27d84110b4bc9d09c493ec36e939cfc129352ac04f854edc04df2`
- seed: `20261214`
- testvectors: `testvectors`
- latency_skipped: `no`
- tolerance: `0.0001`
- reference: `pytorch-cpu-fp32`
- torch_version: `2.15.0+cpu`
- onnxruntime_version: `1.32.0`
- intra_op_num_threads: `1`

## Parity (onnxruntime CPU vs PyTorch CPU fp32, tolerance 0.0001)

| graph | case | L | N | S | raw cost | reference | max abs diff | pass |
|---|---|---|---|---|---|---|---|---|
| cand_encoder | n1-s1 | - | 1 | 1 | - | graph-eager | 3.576e-07 | yes |
| cand_encoder | n7-s3 | - | 7 | 3 | - | build_batch | 9.537e-07 | yes |
| cand_encoder | n32-s16 | - | 32 | 16 | - | build_batch | 5.960e-07 | yes |
| cand_encoder | n1002-s8 | - | 1002 | 8 | - | build_batch | 1.907e-06 | yes |
| scorer | n1-one-node | 6 | 1 | 8 | yes | graph-eager | 2.861e-06 | yes |
| scorer | n2-bos-eos | 6 | 2 | 1 | yes | build_batch | 0.000e+00 | yes |
| scorer | l97-max-tokens | 97 | 302 | 16 | yes | build_batch | 1.144e-05 | yes |
| scorer | n1200-dense | 85 | 1202 | 16 | yes | build_batch | 1.717e-05 | yes |
| scorer | no-context | 13 | 32 | 16 | yes | build_batch | 1.144e-05 | yes |
| scorer | small | 8 | 7 | 15 | yes | build_batch | 3.815e-06 | yes |
| chain | n1-one-node | 6 | 1 | 8 | yes | graph-eager | 2.861e-06 | yes |
| chain | n2-bos-eos | 6 | 2 | 1 | yes | build_batch | 0.000e+00 | yes |
| chain | l97-max-tokens | 97 | 302 | 16 | yes | build_batch | 1.144e-05 | yes |
| chain | n1200-dense | 85 | 1202 | 16 | yes | build_batch | 1.717e-05 | yes |
| chain | no-context | 13 | 32 | 16 | yes | build_batch | 7.629e-06 | yes |
| chain | small | 8 | 7 | 15 | yes | build_batch | 3.815e-06 | yes |
| testvector | 01 | 4 | 101 | 3 | yes | testvector | 7.629e-06 | yes |
| testvector | 02 | 5 | 110 | 4 | yes | testvector | 8.583e-06 | yes |
| testvector | 03 | 6 | 221 | 5 | yes | testvector | 5.722e-06 | yes |
| testvector | 04 | 3 | 36 | 2 | yes | testvector | 3.815e-06 | yes |
| testvector | 05 | 10 | 399 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 06 | 11 | 332 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 07 | 16 | 419 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 08 | 17 | 342 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 09 | 21 | 346 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 10 | 21 | 614 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 11 | 24 | 469 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 12 | 45 | 409 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 13 | 12 | 394 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 14 | 16 | 287 | 6 | yes | testvector | 1.335e-05 | yes |
| testvector | 15 | 21 | 455 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 16 | 22 | 658 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 17 | 23 | 445 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 18 | 19 | 879 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 19 | 22 | 610 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 20 | 24 | 953 | 8 | yes | testvector | 1.526e-05 | yes |

References (the `reference` column of each row):

- `build_batch`: the model's own path, `LatticeScorer.forward(build_batch(...))` / `candidate_vectors` on CPU fp32, which standardizes the raw Mozc costs that the ONNX side receives
- `graph-eager`: the PyTorch graph modules that were exported, run eagerly on CPU fp32; used for the N = 1 case, which has no BOS/EOS and so no `Lattice` for `build_batch`
- `testvector`: the testvector's committed `node_scores` (PyTorch CPU fp32 output of the generating checkpoint)

## Latency (onnxruntime CPU, 1 thread)

| graph | target length | reading length | nodes | L | p50 (ms) | p95 (ms) | warmup | repeats | threads |
|---|---|---|---|---|---|---|---|---|---|
| cand_encoder | 10 | 10 | 444 | 11 | 1.137 | 1.158 | 20 | 200 | 1 |
| cand_encoder | 20 | 20 | 736 | 21 | 1.890 | 1.921 | 20 | 200 | 1 |
| cand_encoder | 40 | 40 | 1655 | 41 | 4.329 | 4.400 | 20 | 200 | 1 |
| scorer | 10 | 10 | 444 | 11 | 3.030 | 3.287 | 20 | 200 | 1 |
| scorer | 20 | 20 | 736 | 21 | 5.143 | 5.419 | 20 | 200 | 1 |
| scorer | 40 | 40 | 1655 | 41 | 10.882 | 11.114 | 20 | 200 | 1 |

**Result: pass** — all 36 parity rows within 0.0001.

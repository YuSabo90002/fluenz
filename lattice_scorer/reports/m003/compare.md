# Neural-free vs neural comparison

| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| neural-free | train_wikipedia.jsonl | full | 1272 | 52.67% | 76.81% | 9.29% | 97.73% | 96.64% | 97.18% | 56.12% |
| neural-free | train_wikipedia.jsonl | partial | 1228 | 72.39% | 88.44% | 8.51% | 97.89% | 96.49% | 97.19% | 56.12% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 1289 | 58.26% | 80.14% | 7.04% | 98.73% | 97.76% | 98.24% | 69.27% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 74.15% | 92.49% | 7.22% | 98.56% | 97.52% | 98.04% | 69.27% |
| neural-free | all | all | 5000 | 64.16% | 84.32% | 8.07% | 98.22% | 97.13% | 97.67% | 62.00% |
| causal | train_wikipedia.jsonl | full | 1272 | 57.55% | 83.33% | 7.70% | 97.88% | 96.84% | 97.36% | 56.12% |
| causal | train_wikipedia.jsonl | partial | 1228 | 75.00% | 91.04% | 7.64% | 97.16% | 96.57% | 96.86% | 56.12% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 1289 | 64.08% | 87.35% | 6.36% | 97.44% | 97.52% | 97.48% | 69.27% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 75.81% | 95.38% | 6.61% | 96.65% | 97.56% | 97.11% | 69.27% |
| causal | all | all | 5000 | 67.94% | 89.18% | 7.06% | 97.43% | 97.14% | 97.29% | 62.00% |
| bidirectional | train_wikipedia.jsonl | full | 1272 | 57.70% | 83.18% | 7.60% | 97.97% | 96.88% | 97.42% | 56.12% |
| bidirectional | train_wikipedia.jsonl | partial | 1228 | 75.41% | 91.12% | 7.61% | 97.44% | 96.53% | 96.98% | 56.12% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 1289 | 63.15% | 87.59% | 6.34% | 97.46% | 97.64% | 97.55% | 69.27% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.14% | 95.05% | 6.55% | 96.58% | 97.56% | 97.07% | 69.27% |
| bidirectional | all | all | 5000 | 67.92% | 89.14% | 7.01% | 97.51% | 97.18% | 97.34% | 62.00% |

- mode: compare
- mozc_commit: 40437a0731f6b358a5478b74f346e8c121c37342
- dataset_revision: 7d9c9ea36347b638a627c1d264da48ebc7eb38aa
- beta: 0.0009
- alpha: 0.0009
- top_n: 10
- evalset_manifest_sha256: 6105b4513bb35f8ed5ebd460685437fd4e79bf57f126136686824b7124a1af48
- causal_step: 10000
- causal_alpha: 0.0012240668293088675
- causal_ctx_max_len: 32
- bidirectional_step: 10000
- bidirectional_alpha: 0.001202839775942266
- bidirectional_ctx_max_len: 32
- device: cuda:0
- gate_baseline_top1: 0.6416
- gate: pass
- runtime_seconds: 306.7

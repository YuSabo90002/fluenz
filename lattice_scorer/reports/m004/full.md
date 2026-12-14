# Full-metrics evaluation

Neural-free confidence uses beta = alpha = confidence_scale (0.0009); neural-free rankings use 1.0 as in M002 (E7). Bins [0.0, 0.1) .. [0.9, 1.0] (1.0 in the last bin); a row is detached when its confidence >= theta.

## Metrics

| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage | ece |
|---|---|---|---|---|---|---|---|---|---|---|---|
| neural-free | train_wikipedia.jsonl | full | 1272 | 52.67% | 76.81% | 9.29% | 97.73% | 96.64% | 97.18% | 56.12% | 17.02% |
| neural-free | train_wikipedia.jsonl | partial | 1228 | 72.39% | 88.44% | 8.51% | 97.89% | 96.49% | 97.19% | 56.12% | 15.36% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 1289 | 58.26% | 80.14% | 7.04% | 98.73% | 97.76% | 98.24% | 69.27% | 17.41% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 74.15% | 92.49% | 7.22% | 98.56% | 97.52% | 98.04% | 69.27% | 15.13% |
| neural-free | all | all | 5000 | 64.16% | 84.32% | 8.07% | 98.22% | 97.13% | 97.67% | 62.00% | 16.06% |
| causal | train_wikipedia.jsonl | full | 1272 | 59.43% | 84.59% | 7.06% | 97.91% | 96.84% | 97.37% | 56.12% | 1.38% |
| causal | train_wikipedia.jsonl | partial | 1228 | 75.90% | 92.26% | 7.42% | 97.43% | 96.42% | 96.93% | 56.12% | 2.02% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 1289 | 65.09% | 89.45% | 5.88% | 97.25% | 97.59% | 97.42% | 69.27% | 1.43% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.80% | 96.12% | 6.26% | 96.58% | 97.56% | 97.07% | 69.27% | 1.89% |
| causal | all | all | 5000 | 69.14% | 90.52% | 6.60% | 97.41% | 97.14% | 97.27% | 62.00% | 0.90% |
| bidirectional | train_wikipedia.jsonl | full | 1272 | 59.75% | 84.36% | 7.00% | 97.46% | 96.99% | 97.22% | 56.12% | 1.46% |
| bidirectional | train_wikipedia.jsonl | partial | 1228 | 77.04% | 92.43% | 6.98% | 97.05% | 96.64% | 96.84% | 56.12% | 2.71% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 1289 | 64.62% | 89.14% | 6.00% | 95.85% | 97.71% | 96.77% | 69.27% | 1.37% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 77.13% | 96.61% | 6.23% | 94.92% | 97.45% | 96.17% | 69.27% | 2.87% |
| bidirectional | all | all | 5000 | 69.46% | 90.54% | 6.54% | 96.46% | 97.24% | 96.85% | 62.00% | 1.73% |
| causal-400k | train_wikipedia.jsonl | full | 1272 | 59.36% | 84.28% | 7.05% | 97.96% | 96.95% | 97.45% | 56.12% | 1.31% |
| causal-400k | train_wikipedia.jsonl | partial | 1228 | 75.81% | 92.75% | 7.18% | 97.68% | 96.49% | 97.08% | 56.12% | 2.14% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 1289 | 65.48% | 89.53% | 5.85% | 97.58% | 97.72% | 97.65% | 69.27% | 1.59% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.71% | 96.28% | 6.31% | 96.65% | 97.56% | 97.11% | 69.27% | 2.02% |
| causal-400k | all | all | 5000 | 69.18% | 90.62% | 6.55% | 97.59% | 97.23% | 97.41% | 62.00% | 0.98% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 1272 | 59.91% | 83.81% | 7.01% | 97.80% | 96.89% | 97.34% | 56.12% | 2.07% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 1228 | 76.14% | 92.59% | 7.21% | 97.54% | 96.28% | 96.90% | 56.12% | 1.30% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 1289 | 64.47% | 89.37% | 6.05% | 97.21% | 97.59% | 97.40% | 69.27% | 1.84% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.63% | 96.04% | 6.33% | 96.15% | 97.45% | 96.79% | 69.27% | 1.46% |
| causal-hlast-400k | all | all | 5000 | 69.12% | 90.36% | 6.61% | 97.31% | 97.12% | 97.21% | 62.00% | 1.08% |

## Calibration

| mode | subset | input | bin | count | accuracy | confidence |
|---|---|---|---|---|---|---|
| neural-free | train_wikipedia.jsonl | full | [0.0, 0.1) | 15 | 26.67% | 6.69% |
| neural-free | train_wikipedia.jsonl | full | [0.1, 0.2) | 60 | 48.33% | 14.96% |
| neural-free | train_wikipedia.jsonl | full | [0.2, 0.3) | 69 | 60.87% | 24.44% |
| neural-free | train_wikipedia.jsonl | full | [0.3, 0.4) | 89 | 69.66% | 34.78% |
| neural-free | train_wikipedia.jsonl | full | [0.4, 0.5) | 82 | 84.15% | 45.21% |
| neural-free | train_wikipedia.jsonl | full | [0.5, 0.6) | 90 | 91.11% | 54.97% |
| neural-free | train_wikipedia.jsonl | full | [0.6, 0.7) | 98 | 86.73% | 64.96% |
| neural-free | train_wikipedia.jsonl | full | [0.7, 0.8) | 109 | 99.08% | 74.87% |
| neural-free | train_wikipedia.jsonl | full | [0.8, 0.9) | 172 | 98.84% | 85.75% |
| neural-free | train_wikipedia.jsonl | full | [0.9, 1.0] | 488 | 96.11% | 96.63% |
| neural-free | train_wikipedia.jsonl | partial | [0.0, 0.1) | 13 | 46.15% | 6.61% |
| neural-free | train_wikipedia.jsonl | partial | [0.1, 0.2) | 43 | 51.16% | 15.85% |
| neural-free | train_wikipedia.jsonl | partial | [0.2, 0.3) | 64 | 60.94% | 24.67% |
| neural-free | train_wikipedia.jsonl | partial | [0.3, 0.4) | 62 | 64.52% | 35.03% |
| neural-free | train_wikipedia.jsonl | partial | [0.4, 0.5) | 77 | 76.62% | 45.37% |
| neural-free | train_wikipedia.jsonl | partial | [0.5, 0.6) | 81 | 85.19% | 54.78% |
| neural-free | train_wikipedia.jsonl | partial | [0.6, 0.7) | 73 | 86.30% | 64.94% |
| neural-free | train_wikipedia.jsonl | partial | [0.7, 0.8) | 136 | 98.53% | 75.84% |
| neural-free | train_wikipedia.jsonl | partial | [0.8, 0.9) | 185 | 99.46% | 85.02% |
| neural-free | train_wikipedia.jsonl | partial | [0.9, 1.0] | 494 | 97.57% | 96.56% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.0, 0.1) | 15 | 13.33% | 5.92% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.1, 0.2) | 43 | 48.84% | 15.56% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.2, 0.3) | 67 | 62.69% | 25.36% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.3, 0.4) | 91 | 71.43% | 35.34% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.4, 0.5) | 95 | 81.05% | 45.33% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.5, 0.6) | 114 | 85.96% | 55.22% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.6, 0.7) | 103 | 96.12% | 65.93% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.7, 0.8) | 128 | 98.44% | 75.06% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.8, 0.9) | 146 | 98.63% | 85.42% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | [0.9, 1.0] | 487 | 97.13% | 97.51% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.0, 0.1) | 8 | 37.50% | 7.26% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.1, 0.2) | 42 | 52.38% | 16.44% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.2, 0.3) | 50 | 58.00% | 25.96% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.3, 0.4) | 72 | 70.83% | 34.73% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.4, 0.5) | 95 | 73.68% | 45.07% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.5, 0.6) | 94 | 81.91% | 55.16% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.6, 0.7) | 102 | 93.14% | 64.99% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.7, 0.8) | 111 | 93.69% | 74.78% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.8, 0.9) | 155 | 98.06% | 84.97% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | [0.9, 1.0] | 482 | 97.30% | 97.58% |
| neural-free | all | all | [0.0, 0.1) | 51 | 29.41% | 6.53% |
| neural-free | all | all | [0.1, 0.2) | 188 | 50.00% | 15.63% |
| neural-free | all | all | [0.2, 0.3) | 250 | 60.80% | 25.05% |
| neural-free | all | all | [0.3, 0.4) | 314 | 69.43% | 34.98% |
| neural-free | all | all | [0.4, 0.5) | 349 | 78.80% | 45.24% |
| neural-free | all | all | [0.5, 0.6) | 379 | 86.02% | 55.05% |
| neural-free | all | all | [0.6, 0.7) | 376 | 90.96% | 65.23% |
| neural-free | all | all | [0.7, 0.8) | 484 | 97.52% | 75.17% |
| neural-free | all | all | [0.8, 0.9) | 658 | 98.78% | 85.29% |
| neural-free | all | all | [0.9, 1.0] | 1951 | 97.03% | 97.07% |
| causal | train_wikipedia.jsonl | full | [0.0, 0.1) | 0 | n/a | n/a |
| causal | train_wikipedia.jsonl | full | [0.1, 0.2) | 5 | 20.00% | 18.00% |
| causal | train_wikipedia.jsonl | full | [0.2, 0.3) | 15 | 13.33% | 25.58% |
| causal | train_wikipedia.jsonl | full | [0.3, 0.4) | 24 | 33.33% | 35.01% |
| causal | train_wikipedia.jsonl | full | [0.4, 0.5) | 35 | 37.14% | 44.86% |
| causal | train_wikipedia.jsonl | full | [0.5, 0.6) | 45 | 55.56% | 54.57% |
| causal | train_wikipedia.jsonl | full | [0.6, 0.7) | 53 | 56.60% | 65.36% |
| causal | train_wikipedia.jsonl | full | [0.7, 0.8) | 48 | 77.08% | 75.37% |
| causal | train_wikipedia.jsonl | full | [0.8, 0.9) | 97 | 83.51% | 86.04% |
| causal | train_wikipedia.jsonl | full | [0.9, 1.0] | 950 | 98.11% | 98.54% |
| causal | train_wikipedia.jsonl | partial | [0.0, 0.1) | 0 | n/a | n/a |
| causal | train_wikipedia.jsonl | partial | [0.1, 0.2) | 4 | 0.00% | 17.01% |
| causal | train_wikipedia.jsonl | partial | [0.2, 0.3) | 13 | 30.77% | 25.57% |
| causal | train_wikipedia.jsonl | partial | [0.3, 0.4) | 19 | 26.32% | 36.43% |
| causal | train_wikipedia.jsonl | partial | [0.4, 0.5) | 26 | 46.15% | 45.23% |
| causal | train_wikipedia.jsonl | partial | [0.5, 0.6) | 39 | 69.23% | 54.57% |
| causal | train_wikipedia.jsonl | partial | [0.6, 0.7) | 41 | 63.41% | 65.82% |
| causal | train_wikipedia.jsonl | partial | [0.7, 0.8) | 41 | 73.17% | 75.51% |
| causal | train_wikipedia.jsonl | partial | [0.8, 0.9) | 78 | 74.36% | 85.17% |
| causal | train_wikipedia.jsonl | partial | [0.9, 1.0] | 967 | 97.93% | 98.47% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.0, 0.1) | 2 | 0.00% | 7.76% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.1, 0.2) | 3 | 0.00% | 14.57% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.2, 0.3) | 12 | 41.67% | 27.31% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.3, 0.4) | 19 | 42.11% | 35.20% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.4, 0.5) | 27 | 55.56% | 45.21% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.5, 0.6) | 57 | 52.63% | 55.18% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.6, 0.7) | 53 | 71.70% | 64.79% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.7, 0.8) | 81 | 72.84% | 74.98% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.8, 0.9) | 106 | 87.74% | 84.90% |
| causal | train_llm-jp-corpus-v3.jsonl | full | [0.9, 1.0] | 929 | 98.71% | 98.48% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.0, 0.1) | 0 | n/a | n/a |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.1, 0.2) | 1 | 100.00% | 18.47% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.2, 0.3) | 11 | 36.36% | 25.73% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.3, 0.4) | 22 | 59.09% | 34.58% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.4, 0.5) | 27 | 33.33% | 44.79% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.5, 0.6) | 42 | 57.14% | 55.28% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.6, 0.7) | 51 | 64.71% | 65.22% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.7, 0.8) | 71 | 74.65% | 75.23% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.8, 0.9) | 88 | 85.23% | 85.66% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | [0.9, 1.0] | 898 | 97.22% | 98.39% |
| causal | all | all | [0.0, 0.1) | 2 | 0.00% | 7.76% |
| causal | all | all | [0.1, 0.2) | 13 | 15.38% | 16.94% |
| causal | all | all | [0.2, 0.3) | 51 | 29.41% | 26.02% |
| causal | all | all | [0.3, 0.4) | 84 | 40.48% | 35.26% |
| causal | all | all | [0.4, 0.5) | 115 | 42.61% | 45.01% |
| causal | all | all | [0.5, 0.6) | 183 | 57.92% | 54.92% |
| causal | all | all | [0.6, 0.7) | 198 | 64.14% | 65.27% |
| causal | all | all | [0.7, 0.8) | 241 | 74.27% | 75.22% |
| causal | all | all | [0.8, 0.9) | 369 | 83.20% | 85.44% |
| causal | all | all | [0.9, 1.0] | 3744 | 98.00% | 98.47% |
| bidirectional | train_wikipedia.jsonl | full | [0.0, 0.1) | 2 | 0.00% | 4.74% |
| bidirectional | train_wikipedia.jsonl | full | [0.1, 0.2) | 4 | 25.00% | 17.17% |
| bidirectional | train_wikipedia.jsonl | full | [0.2, 0.3) | 15 | 26.67% | 24.81% |
| bidirectional | train_wikipedia.jsonl | full | [0.3, 0.4) | 28 | 35.71% | 35.40% |
| bidirectional | train_wikipedia.jsonl | full | [0.4, 0.5) | 41 | 41.46% | 45.02% |
| bidirectional | train_wikipedia.jsonl | full | [0.5, 0.6) | 48 | 66.67% | 56.08% |
| bidirectional | train_wikipedia.jsonl | full | [0.6, 0.7) | 46 | 60.87% | 65.25% |
| bidirectional | train_wikipedia.jsonl | full | [0.7, 0.8) | 41 | 73.17% | 76.00% |
| bidirectional | train_wikipedia.jsonl | full | [0.8, 0.9) | 92 | 84.78% | 86.24% |
| bidirectional | train_wikipedia.jsonl | full | [0.9, 1.0] | 955 | 97.91% | 98.61% |
| bidirectional | train_wikipedia.jsonl | partial | [0.0, 0.1) | 0 | n/a | n/a |
| bidirectional | train_wikipedia.jsonl | partial | [0.1, 0.2) | 3 | 33.33% | 15.08% |
| bidirectional | train_wikipedia.jsonl | partial | [0.2, 0.3) | 12 | 41.67% | 24.58% |
| bidirectional | train_wikipedia.jsonl | partial | [0.3, 0.4) | 21 | 33.33% | 35.06% |
| bidirectional | train_wikipedia.jsonl | partial | [0.4, 0.5) | 29 | 58.62% | 45.15% |
| bidirectional | train_wikipedia.jsonl | partial | [0.5, 0.6) | 42 | 69.05% | 56.08% |
| bidirectional | train_wikipedia.jsonl | partial | [0.6, 0.7) | 43 | 62.79% | 63.99% |
| bidirectional | train_wikipedia.jsonl | partial | [0.7, 0.8) | 36 | 61.11% | 75.56% |
| bidirectional | train_wikipedia.jsonl | partial | [0.8, 0.9) | 69 | 72.46% | 85.60% |
| bidirectional | train_wikipedia.jsonl | partial | [0.9, 1.0] | 973 | 97.84% | 98.48% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.0, 0.1) | 0 | n/a | n/a |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.1, 0.2) | 3 | 0.00% | 16.35% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.2, 0.3) | 10 | 20.00% | 26.02% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.3, 0.4) | 17 | 29.41% | 35.73% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.4, 0.5) | 35 | 54.29% | 45.37% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.5, 0.6) | 42 | 57.14% | 55.10% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.6, 0.7) | 61 | 63.93% | 64.86% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.7, 0.8) | 72 | 77.78% | 75.54% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.8, 0.9) | 104 | 84.62% | 85.51% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | [0.9, 1.0] | 945 | 97.57% | 98.46% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.0, 0.1) | 0 | n/a | n/a |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.1, 0.2) | 2 | 0.00% | 14.40% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.2, 0.3) | 18 | 38.89% | 25.37% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.3, 0.4) | 22 | 36.36% | 35.35% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.4, 0.5) | 22 | 45.45% | 44.93% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.5, 0.6) | 43 | 67.44% | 55.90% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.6, 0.7) | 51 | 72.55% | 65.24% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.7, 0.8) | 68 | 66.18% | 74.59% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.8, 0.9) | 85 | 87.06% | 85.71% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | [0.9, 1.0] | 900 | 96.67% | 98.46% |
| bidirectional | all | all | [0.0, 0.1) | 2 | 0.00% | 4.74% |
| bidirectional | all | all | [0.1, 0.2) | 12 | 16.67% | 15.98% |
| bidirectional | all | all | [0.2, 0.3) | 55 | 32.73% | 25.16% |
| bidirectional | all | all | [0.3, 0.4) | 88 | 34.09% | 35.37% |
| bidirectional | all | all | [0.4, 0.5) | 127 | 49.61% | 45.13% |
| bidirectional | all | all | [0.5, 0.6) | 175 | 65.14% | 55.80% |
| bidirectional | all | all | [0.6, 0.7) | 201 | 65.17% | 64.86% |
| bidirectional | all | all | [0.7, 0.8) | 217 | 70.51% | 75.33% |
| bidirectional | all | all | [0.8, 0.9) | 350 | 82.86% | 85.77% |
| bidirectional | all | all | [0.9, 1.0] | 3773 | 97.51% | 98.50% |
| causal-400k | train_wikipedia.jsonl | full | [0.0, 0.1) | 0 | n/a | n/a |
| causal-400k | train_wikipedia.jsonl | full | [0.1, 0.2) | 5 | 0.00% | 16.23% |
| causal-400k | train_wikipedia.jsonl | full | [0.2, 0.3) | 20 | 20.00% | 25.53% |
| causal-400k | train_wikipedia.jsonl | full | [0.3, 0.4) | 29 | 37.93% | 35.71% |
| causal-400k | train_wikipedia.jsonl | full | [0.4, 0.5) | 40 | 40.00% | 44.78% |
| causal-400k | train_wikipedia.jsonl | full | [0.5, 0.6) | 39 | 53.85% | 56.02% |
| causal-400k | train_wikipedia.jsonl | full | [0.6, 0.7) | 34 | 50.00% | 65.07% |
| causal-400k | train_wikipedia.jsonl | full | [0.7, 0.8) | 61 | 72.13% | 74.96% |
| causal-400k | train_wikipedia.jsonl | full | [0.8, 0.9) | 88 | 86.36% | 86.22% |
| causal-400k | train_wikipedia.jsonl | full | [0.9, 1.0] | 956 | 98.22% | 98.67% |
| causal-400k | train_wikipedia.jsonl | partial | [0.0, 0.1) | 1 | 0.00% | 8.67% |
| causal-400k | train_wikipedia.jsonl | partial | [0.1, 0.2) | 5 | 20.00% | 14.94% |
| causal-400k | train_wikipedia.jsonl | partial | [0.2, 0.3) | 8 | 12.50% | 26.82% |
| causal-400k | train_wikipedia.jsonl | partial | [0.3, 0.4) | 24 | 29.17% | 35.33% |
| causal-400k | train_wikipedia.jsonl | partial | [0.4, 0.5) | 26 | 53.85% | 46.10% |
| causal-400k | train_wikipedia.jsonl | partial | [0.5, 0.6) | 44 | 63.64% | 54.54% |
| causal-400k | train_wikipedia.jsonl | partial | [0.6, 0.7) | 37 | 70.27% | 65.16% |
| causal-400k | train_wikipedia.jsonl | partial | [0.7, 0.8) | 33 | 63.64% | 74.80% |
| causal-400k | train_wikipedia.jsonl | partial | [0.8, 0.9) | 75 | 80.00% | 85.61% |
| causal-400k | train_wikipedia.jsonl | partial | [0.9, 1.0] | 975 | 97.85% | 98.61% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.0, 0.1) | 2 | 0.00% | 6.97% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.1, 0.2) | 3 | 0.00% | 15.36% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.2, 0.3) | 11 | 45.45% | 24.94% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.3, 0.4) | 23 | 43.48% | 34.81% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.4, 0.5) | 32 | 59.38% | 45.14% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.5, 0.6) | 48 | 60.42% | 55.11% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.6, 0.7) | 52 | 61.54% | 65.05% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.7, 0.8) | 69 | 78.26% | 75.16% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.8, 0.9) | 115 | 88.70% | 85.36% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | [0.9, 1.0] | 934 | 98.50% | 98.58% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.0, 0.1) | 0 | n/a | n/a |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.1, 0.2) | 0 | n/a | n/a |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.2, 0.3) | 12 | 16.67% | 26.51% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.3, 0.4) | 15 | 40.00% | 35.60% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.4, 0.5) | 25 | 32.00% | 45.15% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.5, 0.6) | 39 | 61.54% | 55.25% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.6, 0.7) | 52 | 67.31% | 64.56% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.7, 0.8) | 69 | 73.91% | 74.77% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.8, 0.9) | 100 | 76.00% | 85.00% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.9, 1.0] | 899 | 97.89% | 98.54% |
| causal-400k | all | all | [0.0, 0.1) | 3 | 0.00% | 7.54% |
| causal-400k | all | all | [0.1, 0.2) | 13 | 7.69% | 15.53% |
| causal-400k | all | all | [0.2, 0.3) | 51 | 23.53% | 25.84% |
| causal-400k | all | all | [0.3, 0.4) | 91 | 37.36% | 35.36% |
| causal-400k | all | all | [0.4, 0.5) | 123 | 46.34% | 45.23% |
| causal-400k | all | all | [0.5, 0.6) | 170 | 60.00% | 55.20% |
| causal-400k | all | all | [0.6, 0.7) | 175 | 62.86% | 64.93% |
| causal-400k | all | all | [0.7, 0.8) | 232 | 73.28% | 74.94% |
| causal-400k | all | all | [0.8, 0.9) | 378 | 83.07% | 85.51% |
| causal-400k | all | all | [0.9, 1.0] | 3764 | 98.11% | 98.60% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.0, 0.1) | 0 | n/a | n/a |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.1, 0.2) | 5 | 20.00% | 16.22% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.2, 0.3) | 25 | 28.00% | 25.54% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.3, 0.4) | 21 | 23.81% | 36.04% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.4, 0.5) | 33 | 57.58% | 45.13% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.5, 0.6) | 42 | 47.62% | 54.95% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.6, 0.7) | 47 | 57.45% | 64.82% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.7, 0.8) | 65 | 84.62% | 75.88% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.8, 0.9) | 84 | 83.33% | 85.79% |
| causal-hlast-400k | train_wikipedia.jsonl | full | [0.9, 1.0] | 950 | 98.11% | 98.59% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.0, 0.1) | 0 | n/a | n/a |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.1, 0.2) | 5 | 20.00% | 15.68% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.2, 0.3) | 11 | 36.36% | 25.65% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.3, 0.4) | 19 | 42.11% | 36.57% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.4, 0.5) | 38 | 42.11% | 44.87% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.5, 0.6) | 31 | 54.84% | 55.17% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.6, 0.7) | 38 | 60.53% | 64.92% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.7, 0.8) | 42 | 73.81% | 75.35% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.8, 0.9) | 72 | 80.56% | 85.39% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | [0.9, 1.0] | 972 | 97.84% | 98.52% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.0, 0.1) | 3 | 0.00% | 7.99% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.1, 0.2) | 6 | 0.00% | 16.23% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.2, 0.3) | 7 | 42.86% | 24.47% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.3, 0.4) | 19 | 36.84% | 35.15% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.4, 0.5) | 36 | 44.44% | 45.53% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.5, 0.6) | 48 | 64.58% | 54.26% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.6, 0.7) | 61 | 52.46% | 65.16% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.7, 0.8) | 69 | 81.16% | 75.81% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.8, 0.9) | 121 | 87.60% | 85.46% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | [0.9, 1.0] | 919 | 98.69% | 98.54% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.0, 0.1) | 0 | n/a | n/a |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.1, 0.2) | 0 | n/a | n/a |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.2, 0.3) | 12 | 16.67% | 25.04% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.3, 0.4) | 23 | 34.78% | 34.43% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.4, 0.5) | 30 | 46.67% | 45.17% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.5, 0.6) | 53 | 49.06% | 54.76% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.6, 0.7) | 43 | 67.44% | 65.16% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.7, 0.8) | 77 | 79.22% | 74.99% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.8, 0.9) | 88 | 84.09% | 86.38% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | [0.9, 1.0] | 885 | 97.74% | 98.52% |
| causal-hlast-400k | all | all | [0.0, 0.1) | 3 | 0.00% | 7.99% |
| causal-hlast-400k | all | all | [0.1, 0.2) | 16 | 12.50% | 16.06% |
| causal-hlast-400k | all | all | [0.2, 0.3) | 55 | 29.09% | 25.32% |
| causal-hlast-400k | all | all | [0.3, 0.4) | 82 | 34.15% | 35.50% |
| causal-hlast-400k | all | all | [0.4, 0.5) | 137 | 47.45% | 45.17% |
| causal-hlast-400k | all | all | [0.5, 0.6) | 174 | 54.02% | 54.74% |
| causal-hlast-400k | all | all | [0.6, 0.7) | 189 | 58.73% | 65.03% |
| causal-hlast-400k | all | all | [0.7, 0.8) | 253 | 80.24% | 75.50% |
| causal-hlast-400k | all | all | [0.8, 0.9) | 365 | 84.38% | 85.74% |
| causal-hlast-400k | all | all | [0.9, 1.0] | 3726 | 98.09% | 98.54% |

## Detach by theta

| mode | subset | input | theta | detached | detached_rate | error_rate |
|---|---|---|---|---|---|---|
| neural-free | train_wikipedia.jsonl | full | 0.5 | 957 | 75.24% | 4.49% |
| neural-free | train_wikipedia.jsonl | full | 0.6 | 867 | 68.16% | 4.04% |
| neural-free | train_wikipedia.jsonl | full | 0.7 | 769 | 60.46% | 2.86% |
| neural-free | train_wikipedia.jsonl | full | 0.8 | 660 | 51.89% | 3.18% |
| neural-free | train_wikipedia.jsonl | full | 0.9 | 488 | 38.36% | 3.89% |
| neural-free | train_wikipedia.jsonl | full | 0.95 | 319 | 25.08% | 5.64% |
| neural-free | train_wikipedia.jsonl | full | 0.99 | 181 | 14.23% | 9.94% |
| neural-free | train_wikipedia.jsonl | partial | 0.5 | 969 | 78.91% | 3.82% |
| neural-free | train_wikipedia.jsonl | partial | 0.6 | 888 | 72.31% | 2.82% |
| neural-free | train_wikipedia.jsonl | partial | 0.7 | 815 | 66.37% | 1.84% |
| neural-free | train_wikipedia.jsonl | partial | 0.8 | 679 | 55.29% | 1.91% |
| neural-free | train_wikipedia.jsonl | partial | 0.9 | 494 | 40.23% | 2.43% |
| neural-free | train_wikipedia.jsonl | partial | 0.95 | 319 | 25.98% | 3.76% |
| neural-free | train_wikipedia.jsonl | partial | 0.99 | 186 | 15.15% | 6.45% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 978 | 75.87% | 3.89% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 864 | 67.03% | 2.55% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 761 | 59.04% | 2.37% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 633 | 49.11% | 2.53% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 487 | 37.78% | 2.87% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 370 | 28.70% | 3.78% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 255 | 19.78% | 5.10% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 944 | 77.95% | 4.98% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 850 | 70.19% | 3.53% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 748 | 61.77% | 3.07% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 637 | 52.60% | 2.51% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 482 | 39.80% | 2.70% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 363 | 29.98% | 3.58% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 258 | 21.30% | 4.65% |
| neural-free | all | all | 0.5 | 3848 | 76.96% | 4.29% |
| neural-free | all | all | 0.6 | 3469 | 69.38% | 3.23% |
| neural-free | all | all | 0.7 | 3093 | 61.86% | 2.52% |
| neural-free | all | all | 0.8 | 2609 | 52.18% | 2.53% |
| neural-free | all | all | 0.9 | 1951 | 39.02% | 2.97% |
| neural-free | all | all | 0.95 | 1371 | 27.42% | 4.16% |
| neural-free | all | all | 0.99 | 880 | 17.60% | 6.25% |
| causal | train_wikipedia.jsonl | full | 0.5 | 1193 | 93.79% | 7.38% |
| causal | train_wikipedia.jsonl | full | 0.6 | 1148 | 90.25% | 5.92% |
| causal | train_wikipedia.jsonl | full | 0.7 | 1095 | 86.08% | 4.11% |
| causal | train_wikipedia.jsonl | full | 0.8 | 1047 | 82.31% | 3.25% |
| causal | train_wikipedia.jsonl | full | 0.9 | 950 | 74.69% | 1.89% |
| causal | train_wikipedia.jsonl | full | 0.95 | 862 | 67.77% | 1.28% |
| causal | train_wikipedia.jsonl | full | 0.99 | 635 | 49.92% | 0.47% |
| causal | train_wikipedia.jsonl | partial | 0.5 | 1166 | 94.95% | 6.69% |
| causal | train_wikipedia.jsonl | partial | 0.6 | 1127 | 91.78% | 5.86% |
| causal | train_wikipedia.jsonl | partial | 0.7 | 1086 | 88.44% | 4.70% |
| causal | train_wikipedia.jsonl | partial | 0.8 | 1045 | 85.10% | 3.83% |
| causal | train_wikipedia.jsonl | partial | 0.9 | 967 | 78.75% | 2.07% |
| causal | train_wikipedia.jsonl | partial | 0.95 | 864 | 70.36% | 0.93% |
| causal | train_wikipedia.jsonl | partial | 0.99 | 611 | 49.76% | 0.65% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1226 | 95.11% | 7.26% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1169 | 90.69% | 5.30% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1116 | 86.58% | 4.21% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1035 | 80.29% | 2.42% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 929 | 72.07% | 1.29% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 831 | 64.47% | 0.72% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 577 | 44.76% | 0.52% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1150 | 94.96% | 8.00% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1108 | 91.49% | 6.68% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1057 | 87.28% | 5.30% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 986 | 81.42% | 3.85% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 898 | 74.15% | 2.78% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 785 | 64.82% | 1.78% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 561 | 46.33% | 0.89% |
| causal | all | all | 0.5 | 4735 | 94.70% | 7.33% |
| causal | all | all | 0.6 | 4552 | 91.04% | 5.93% |
| causal | all | all | 0.7 | 4354 | 87.08% | 4.57% |
| causal | all | all | 0.8 | 4113 | 82.26% | 3.33% |
| causal | all | all | 0.9 | 3744 | 74.88% | 2.00% |
| causal | all | all | 0.95 | 3342 | 66.84% | 1.17% |
| causal | all | all | 0.99 | 2384 | 47.68% | 0.63% |
| bidirectional | train_wikipedia.jsonl | full | 0.5 | 1182 | 92.92% | 6.68% |
| bidirectional | train_wikipedia.jsonl | full | 0.6 | 1134 | 89.15% | 5.56% |
| bidirectional | train_wikipedia.jsonl | full | 0.7 | 1088 | 85.53% | 4.14% |
| bidirectional | train_wikipedia.jsonl | full | 0.8 | 1047 | 82.31% | 3.25% |
| bidirectional | train_wikipedia.jsonl | full | 0.9 | 955 | 75.08% | 2.09% |
| bidirectional | train_wikipedia.jsonl | full | 0.95 | 865 | 68.00% | 1.27% |
| bidirectional | train_wikipedia.jsonl | full | 0.99 | 658 | 51.73% | 0.46% |
| bidirectional | train_wikipedia.jsonl | partial | 0.5 | 1163 | 94.71% | 7.14% |
| bidirectional | train_wikipedia.jsonl | partial | 0.6 | 1121 | 91.29% | 6.24% |
| bidirectional | train_wikipedia.jsonl | partial | 0.7 | 1078 | 87.79% | 5.01% |
| bidirectional | train_wikipedia.jsonl | partial | 0.8 | 1042 | 84.85% | 3.84% |
| bidirectional | train_wikipedia.jsonl | partial | 0.9 | 973 | 79.23% | 2.16% |
| bidirectional | train_wikipedia.jsonl | partial | 0.95 | 869 | 70.77% | 1.61% |
| bidirectional | train_wikipedia.jsonl | partial | 0.99 | 620 | 50.49% | 1.29% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1224 | 94.96% | 7.76% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1182 | 91.70% | 6.51% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1121 | 86.97% | 4.91% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1049 | 81.38% | 3.72% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 945 | 73.31% | 2.43% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 843 | 65.40% | 2.14% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 606 | 47.01% | 1.82% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1147 | 94.72% | 8.02% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1104 | 91.16% | 7.07% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1053 | 86.95% | 6.08% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 985 | 81.34% | 4.16% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 900 | 74.32% | 3.33% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 794 | 65.57% | 3.02% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 579 | 47.81% | 2.25% |
| bidirectional | all | all | 0.5 | 4716 | 94.32% | 7.40% |
| bidirectional | all | all | 0.6 | 4541 | 90.82% | 6.34% |
| bidirectional | all | all | 0.7 | 4340 | 86.80% | 5.02% |
| bidirectional | all | all | 0.8 | 4123 | 82.46% | 3.74% |
| bidirectional | all | all | 0.9 | 3773 | 75.46% | 2.49% |
| bidirectional | all | all | 0.95 | 3371 | 67.42% | 1.99% |
| bidirectional | all | all | 0.99 | 2463 | 49.26% | 1.42% |
| causal-400k | train_wikipedia.jsonl | full | 0.5 | 1178 | 92.61% | 6.88% |
| causal-400k | train_wikipedia.jsonl | full | 0.6 | 1139 | 89.54% | 5.53% |
| causal-400k | train_wikipedia.jsonl | full | 0.7 | 1105 | 86.87% | 4.16% |
| causal-400k | train_wikipedia.jsonl | full | 0.8 | 1044 | 82.08% | 2.78% |
| causal-400k | train_wikipedia.jsonl | full | 0.9 | 956 | 75.16% | 1.78% |
| causal-400k | train_wikipedia.jsonl | full | 0.95 | 871 | 68.47% | 1.38% |
| causal-400k | train_wikipedia.jsonl | full | 0.99 | 672 | 52.83% | 0.30% |
| causal-400k | train_wikipedia.jsonl | partial | 0.5 | 1164 | 94.79% | 6.44% |
| causal-400k | train_wikipedia.jsonl | partial | 0.6 | 1120 | 91.21% | 5.27% |
| causal-400k | train_wikipedia.jsonl | partial | 0.7 | 1083 | 88.19% | 4.43% |
| causal-400k | train_wikipedia.jsonl | partial | 0.8 | 1050 | 85.50% | 3.43% |
| causal-400k | train_wikipedia.jsonl | partial | 0.9 | 975 | 79.40% | 2.15% |
| causal-400k | train_wikipedia.jsonl | partial | 0.95 | 887 | 72.23% | 1.24% |
| causal-400k | train_wikipedia.jsonl | partial | 0.99 | 651 | 53.01% | 0.61% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1218 | 94.49% | 6.65% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1170 | 90.77% | 5.30% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1118 | 86.73% | 3.76% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1049 | 81.38% | 2.57% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 934 | 72.46% | 1.50% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 849 | 65.87% | 1.06% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 608 | 47.17% | 0.33% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1159 | 95.71% | 8.02% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1120 | 92.49% | 6.96% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1068 | 88.19% | 5.71% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 999 | 82.49% | 4.30% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 899 | 74.24% | 2.11% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 803 | 66.31% | 1.49% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 601 | 49.63% | 0.83% |
| causal-400k | all | all | 0.5 | 4719 | 94.38% | 6.99% |
| causal-400k | all | all | 0.6 | 4549 | 90.98% | 5.76% |
| causal-400k | all | all | 0.7 | 4374 | 87.48% | 4.50% |
| causal-400k | all | all | 0.8 | 4142 | 82.84% | 3.26% |
| causal-400k | all | all | 0.9 | 3764 | 75.28% | 1.89% |
| causal-400k | all | all | 0.95 | 3410 | 68.20% | 1.29% |
| causal-400k | all | all | 0.99 | 2532 | 50.64% | 0.51% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.5 | 1188 | 93.40% | 7.07% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.6 | 1146 | 90.09% | 5.41% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.7 | 1099 | 86.40% | 3.82% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.8 | 1034 | 81.29% | 3.09% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.9 | 950 | 74.69% | 1.89% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.95 | 853 | 67.06% | 1.17% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.99 | 649 | 51.02% | 0.46% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.5 | 1155 | 94.06% | 6.49% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.6 | 1124 | 91.53% | 5.43% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.7 | 1086 | 88.44% | 4.24% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.8 | 1044 | 85.02% | 3.35% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.9 | 972 | 79.15% | 2.16% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.95 | 866 | 70.52% | 1.04% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.99 | 638 | 51.95% | 0.63% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1218 | 94.49% | 7.06% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1170 | 90.77% | 5.90% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1109 | 86.04% | 3.61% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1040 | 80.68% | 2.60% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 919 | 71.30% | 1.31% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 831 | 64.47% | 0.84% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 590 | 45.77% | 0.17% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1146 | 94.63% | 7.94% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1093 | 90.26% | 5.86% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1050 | 86.71% | 4.76% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 973 | 80.35% | 3.49% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 885 | 73.08% | 2.26% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 785 | 64.82% | 1.53% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 578 | 47.73% | 0.69% |
| causal-hlast-400k | all | all | 0.5 | 4707 | 94.14% | 7.14% |
| causal-hlast-400k | all | all | 0.6 | 4533 | 90.66% | 5.65% |
| causal-hlast-400k | all | all | 0.7 | 4344 | 86.88% | 4.10% |
| causal-hlast-400k | all | all | 0.8 | 4091 | 81.82% | 3.13% |
| causal-hlast-400k | all | all | 0.9 | 3726 | 74.52% | 1.91% |
| causal-hlast-400k | all | all | 0.95 | 3335 | 66.70% | 1.14% |
| causal-hlast-400k | all | all | 0.99 | 2455 | 49.10% | 0.49% |

## Left context

| mode | group | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | ece |
|---|---|---|---|---|---|---|---|---|---|
| neural-free | has_context | 1780 | 70.79% | 89.55% | 7.93% | 98.15% | 96.91% | 97.53% | 15.59% |
| neural-free | no_context | 3220 | 60.50% | 81.43% | 8.12% | 98.24% | 97.20% | 97.72% | 16.66% |
| neural-free | has_context_forced_empty | 1780 | 70.79% | 89.55% | 7.93% | 98.15% | 96.91% | 97.53% | 15.59% |
| causal | has_context | 1780 | 75.34% | 93.82% | 6.62% | 97.50% | 97.18% | 97.34% | 1.55% |
| causal | no_context | 3220 | 65.71% | 88.70% | 6.59% | 97.38% | 97.12% | 97.25% | 1.01% |
| causal | has_context_forced_empty | 1780 | 75.34% | 93.82% | 6.59% | 97.41% | 97.09% | 97.25% | 1.20% |
| bidirectional | has_context | 1780 | 75.84% | 93.71% | 6.38% | 96.10% | 97.23% | 96.66% | 2.16% |
| bidirectional | no_context | 3220 | 65.93% | 88.79% | 6.59% | 96.58% | 97.25% | 96.91% | 1.84% |
| bidirectional | has_context_forced_empty | 1780 | 75.45% | 93.82% | 6.50% | 96.03% | 97.21% | 96.62% | 1.95% |
| causal-400k | has_context | 1780 | 75.06% | 93.88% | 6.52% | 97.66% | 97.25% | 97.46% | 1.51% |
| causal-400k | no_context | 3220 | 65.93% | 88.82% | 6.56% | 97.57% | 97.23% | 97.40% | 0.82% |
| causal-400k | has_context_forced_empty | 1780 | 75.06% | 93.82% | 6.54% | 97.70% | 97.23% | 97.47% | 1.86% |
| causal-hlast-400k | has_context | 1780 | 75.06% | 93.60% | 6.63% | 97.30% | 97.18% | 97.24% | 1.93% |
| causal-hlast-400k | no_context | 3220 | 65.84% | 88.57% | 6.61% | 97.31% | 97.09% | 97.20% | 0.87% |
| causal-hlast-400k | has_context_forced_empty | 1780 | 75.06% | 93.60% | 6.57% | 97.23% | 97.28% | 97.25% | 1.48% |

## Boundary drop

| mode | group | count | boundary_precision | boundary_recall | boundary_f1 |
|---|---|---|---|---|---|
| neural-free | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| neural-free | multi_gold | 4856 | 98.21% | 97.11% | 97.66% |
| neural-free | shifted_boundary | 0 | n/a | n/a | n/a |
| causal | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| causal | multi_gold | 4856 | 97.39% | 97.12% | 97.26% |
| causal | shifted_boundary | 115 | n/a | n/a | n/a |
| bidirectional | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| bidirectional | multi_gold | 4856 | 96.44% | 97.23% | 96.83% |
| bidirectional | shifted_boundary | 158 | n/a | n/a | n/a |
| causal-400k | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| causal-400k | multi_gold | 4856 | 97.57% | 97.22% | 97.39% |
| causal-400k | shifted_boundary | 110 | n/a | n/a | n/a |
| causal-hlast-400k | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| causal-hlast-400k | multi_gold | 4856 | 97.29% | 97.10% | 97.19% |
| causal-hlast-400k | shifted_boundary | 127 | n/a | n/a | n/a |

## Latency

| mode | target_length | reading_length | num_nodes | p50_ms | p95_ms | parity_max_abs_diff | warmup | repeats | intra_op_num_threads |
|---|---|---|---|---|---|---|---|---|---|
| causal | 10 | 10 | 381 | 2.661 | 2.684 | 9.537e-06 | 50 | 500 | 1 |
| causal | 20 | 20 | 730 | 4.961 | 5.110 | 1.335e-05 | 50 | 500 | 1 |
| causal | 40 | 40 | 1421 | 9.438 | 9.623 | 1.335e-05 | 50 | 500 | 1 |
| bidirectional | 10 | 10 | 381 | 2.676 | 2.695 | 9.537e-06 | 50 | 500 | 1 |
| bidirectional | 20 | 20 | 730 | 4.978 | 5.023 | 9.537e-06 | 50 | 500 | 1 |
| bidirectional | 40 | 40 | 1421 | 9.469 | 10.165 | 1.526e-05 | 50 | 500 | 1 |
| causal-400k | 10 | 10 | 381 | 2.657 | 2.680 | 7.629e-06 | 50 | 500 | 1 |
| causal-400k | 20 | 20 | 730 | 4.964 | 4.991 | 1.335e-05 | 50 | 500 | 1 |
| causal-400k | 40 | 40 | 1421 | 9.438 | 9.606 | 1.144e-05 | 50 | 500 | 1 |
| causal-hlast-400k | 10 | 10 | 381 | 3.055 | 3.363 | 1.335e-05 | 50 | 500 | 1 |
| causal-hlast-400k | 20 | 20 | 730 | 5.711 | 5.805 | 1.526e-05 | 50 | 500 | 1 |
| causal-hlast-400k | 40 | 40 | 1421 | 11.051 | 12.352 | 1.335e-05 | 50 | 500 | 1 |

## Metadata

- mode: full
- mozc_commit: 40437a0731f6b358a5478b74f346e8c121c37342
- dataset_revision: 7d9c9ea36347b638a627c1d264da48ebc7eb38aa
- beta: 0.0009
- alpha: 0.0009
- confidence_scale: 0.0009
- ranking_scale: 1.0
- top_n: 10
- evalset_manifest_sha256: 6105b4513bb35f8ed5ebd460685437fd4e79bf57f126136686824b7124a1af48
- reliability_bins: 10
- thetas: [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
- models: {"causal": {"checkpoint": "data/runs/m004-2m-causal/checkpoint.pt", "step": 62500, "alpha": 0.0012388319009914994, "ctx_max_len": 32, "direction": "causal", "h_last": false, "num_parameters": 15233154}, "bidirectional": {"checkpoint": "data/runs/m004-2m-bidirectional/checkpoint.pt", "step": 62500, "alpha": 0.0012168431421741843, "ctx_max_len": 32, "direction": "bidirectional", "h_last": false, "num_parameters": 15233154}, "causal-400k": {"checkpoint": "data/runs/m004-400k-causal/checkpoint.pt", "step": 62500, "alpha": 0.0012314990162849426, "ctx_max_len": 32, "direction": "causal", "h_last": false, "num_parameters": 14639106}, "causal-hlast-400k": {"checkpoint": "data/runs/m004-400k-causal-hlast/checkpoint.pt", "step": 62500, "alpha": 0.0012188211549073458, "ctx_max_len": 32, "direction": "causal", "h_last": true, "num_parameters": 14786562}}
- device: cuda:0
- onnxruntime_version: 1.32.0
- latency_threads: 1
- runtime_seconds: 693.03

# Research Handoff

<!-- Written by the research orchestrator and consumed by decide. -->

Phase: research
Status: complete
Intent: `.project/CHARTER.md`

## Dispatch

- `domain` — dispatched → `.project/research/evidence-domain.md` — Mozc dictionary_oss formats/commit pinning, zenz-v2.5-dataset structure and licenses, kana normalization rules
- `stack` — dispatched → `.project/research/evidence-stack.md` — training compute options (ROCm on RDNA4/NixOS, CPU, remote) and Python/PyTorch/onnxruntime wheel compatibility
- `pitfalls` — dispatched → `.project/research/evidence-pitfalls.md` — failure modes of ROCm/NixOS/manylinux wheels and of the compute choice
- `similar` — dispatched → `.project/research/evidence-similar.md` — how comparable converters (zenz/azooKey, Mozc, lattice-CRF tokenizers) handle the dataset and normalization

## Question assignments

- `` [RESEARCH] 学習の計算資源: NixOS 上で RDNA4（RX 9070 系）に ROCm 版 PyTorch が使えるか、CPU のみで M3/M4 が現実的な時間で終わるか、外部 GPU が必要か（ユーザー回答 3d）。 `` → `stack`, `pitfalls`
- `` [RESEARCH] 固定する Mozc のコミットと、dictionary_oss のファイル名・形式（dictionary0*.txt、connection_single_column.txt、id.def、segmenter.def）の確認。DOCS-AUDIT #11。 `` → `domain`
- `` [RESEARCH] zenz-v2.5-dataset の実際のサブセット構成・フィールド・ライセンス表記の確認。DOCS-AUDIT #10。 `` → `domain`, `similar`
- `` [RESEARCH] Python 3.11/3.12 と PyTorch・onnxruntime の wheel 対応、NixOS で manylinux wheel が動くか。 `` → `stack`, `pitfalls`
- `` [RESEARCH] 正規化規則（長音記号・記号・英数字）の決め方。仕様書 §6.2。 `` → `domain`, `similar`

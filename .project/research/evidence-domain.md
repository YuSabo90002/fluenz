# Evidence — domain

<!-- Written by one researcher role. Consumed by the decider. -->

Dimension: domain
Questions assigned: 固定する Mozc のコミットと、dictionary_oss のファイル名・形式（dictionary0*.txt、connection_single_column.txt、id.def、segmenter.def）の確認。DOCS-AUDIT #11。; zenz-v2.5-dataset の実際のサブセット構成・フィールド・ライセンス表記の確認。DOCS-AUDIT #10。; 正規化規則（長音記号・記号・英数字）の決め方。仕様書 §6.2。

## Finding: Latest commit touching dictionary_oss is 40437a0731f6 (OSS dictionary 20260816), a pinnable candidate

- **Claim**: As of 2026-12-13 the newest google/mozc commit touching `src/data/dictionary_oss` is `40437a0731f6b358a5478b74f346e8c121c37342` (2026-11-26, "Update Mozc OSS dictionary to 20260816 (Q3 2026)"); it is an ancestor of `master` (master is 27 commits ahead, 0 behind). The newest release tag is `3.35.6354` → commit `0136c35782536cb43d710575c311cd4185982738` (2026-10-16), which carries an older dictionary (dictionary00.txt 7,157,174 bytes vs 7,117,042 at 40437a0). The repo publishes no GitHub Releases, only tags; default branch is `master`.
- **Source**: `gh api repos/google/mozc/commits?path=src/data/dictionary_oss`, `gh api repos/google/mozc/compare/40437a0...master`, `gh api repos/google/mozc/tags`, `gh api repos/google/mozc/git/ref/tags/3.35.6354`, `gh api repos/google/mozc/contents/src/data/dictionary_oss?ref=...` (both refs)
- **Confidence**: high
- **Why it matters here**: The charter requires a fixed commit recorded in metadata/export (§3, §10.3); the choice is between "latest dictionary commit" and "latest release tag" — both are valid full SHAs; this is a decider choice, not a research fact.

## Finding: Exact files are fetchable by commit SHA via raw.githubusercontent.com or a codeload tarball

- **Claim**: `https://raw.githubusercontent.com/google/mozc/<sha>/src/data/dictionary_oss/<file>` returned every file at SHA 40437a0 (HTTP 200), and `https://codeload.github.com/google/mozc/tar.gz/<sha>` returns `application/x-gzip` for the whole tree. Needed file sizes at that SHA: dictionary00–09.txt 5.3–7.4 MB each (≈60.2 MB total), connection_single_column.txt 36,432,016 bytes, id.def 151,747 bytes, segmenter.def 10,128 bytes.
- **Source**: curl fetches of raw.githubusercontent.com at SHA 40437a0731f6b358a5478b74f346e8c121c37342; `curl -I` of codeload URL; `gh api repos/google/mozc/contents/src/data/dictionary_oss?ref=40437a0...`
- **Confidence**: high
- **Why it matters here**: The download script (charter constraint: not vendored) can fetch ~96 MB of individual files by SHA instead of a full-repo tarball; the script should verify a checksum per file since raw URLs carry no integrity guarantee.

## Finding: dictionary0*.txt is TSV `key lid rid cost value` with an optional 6th column

- **Claim**: At SHA 40437a0 there are exactly 10 files `dictionary00.txt`–`dictionary09.txt`, 1,281,974 lines total, tab-separated `reading<TAB>lid<TAB>rid<TAB>cost<TAB>surface`; 1,281,914 lines have 5 columns and 60 lines have a 6th column whose only value is `SPELLING_CORRECTION`. Mozc's loader `text_dictionary_loader.cc` requires ≥5 columns, parses columns 1–3 as integers, applies `NormalizeVoicedSoundMark` to key and value, and treats column 6 as a special-token label; lid and rid are parsed as separate columns.
- **Source**: downloaded dictionary0*.txt at 40437a0 (`awk -F'\t' '{print NF}'`); https://github.com/google/mozc/blob/40437a0731f6b358a5478b74f346e8c121c37342/src/dictionary/text_dictionary_loader.cc lines 294–319
- **Confidence**: high
- **Why it matters here**: Spec §5.1 says each line is (読み, lid, rid, cost, 表記) — correct, but the loader must tolerate/skip the 6th column (SPELLING_CORRECTION entries are spelling-correction candidates, likely to be excluded from gold paths).

## Finding: connection_single_column.txt is a header N then N×N costs, row = rid of left node, column = lid of right node

- **Claim**: At SHA 40437a0 the file has 7,139,585 lines = 1 + 2672²; the first line `2672` equals the number of lines in `id.def` (ids 0–2671, id 0 = `BOS/EOS`). Mozc's `gen_connection_data.py` reads value index i as `rid = i // pos_size`, `lid = i % pos_size` into `matrix[rid][lid]` and forces cost(0,0)=0.
- **Source**: downloaded connection_single_column.txt and id.def at 40437a0; https://github.com/google/mozc/blob/40437a0731f6b358a5478b74f346e8c121c37342/src/data_manager/gen_connection_data.py `ParseConnectionFile` (lines 76–104)
- **Confidence**: high
- **Why it matters here**: Spec §5.1's "(rid_prev, lid_next) → cost" matches; the index layout is row-major by rid_prev, which the loader and the Rust side must both follow; a 2672×2672 int matrix is ~7.1 M entries (≈28 MB as int32).

## Finding: id.def is `id POS-string`, and segmenter.def is NOT in dictionary_oss but in src/data/rules/

- **Claim**: `id.def` lines are `<id> <comma-separated 7-field IPAdic POS>` (e.g. `0 BOS/EOS,*,*,*,*,*,*`, `2671 連体詞,*,*,*,*,*,我が`). `segmenter.def` lives at `src/data/rules/segmenter.def` (not `src/data/dictionary_oss/`); it has 101 rule lines of `<left-POS-pattern> <right-POS-pattern> <true|false>` where `*` → `[^,]+`, rules apply first-match, left pattern is matched against the left node's rid POS and right against the right node's lid POS, BOS/EOS is always a boundary, and the default is `true` (boundary). `gen_segmenter_code.py` also reads `special_pos.def` (also in `src/data/rules/`) to extend the id space. Other rule files there: boundary.def, pos_matcher_rule.def, user_pos.def.
- **Source**: id.def at 40437a0; `gh api repos/google/mozc/contents/src/data/rules?ref=40437a0...`; https://github.com/google/mozc/blob/40437a0731f6b358a5478b74f346e8c121c37342/src/data/rules/segmenter.def; https://github.com/google/mozc/blob/40437a0731f6b358a5478b74f346e8c121c37342/src/converter/gen_segmenter_code.py lines 40–140
- **Confidence**: high
- **Why it matters here**: The charter question (and download script) lists segmenter.def among dictionary_oss files — wrong path; the fetch list must include `src/data/rules/segmenter.def` (and `special_pos.def` if the generator semantics are reproduced). Spec §8 allows a simplified segmenter with documented source/diff.

## Finding: Mozc dictionary keys are hiragana with ー, ゔ, and almost no symbols, digits, or number readings

- **Claim**: Across all 1,281,974 keys at 40437a0: key characters are overwhelmingly hiragana; `ー` (U+30FC) appears in 174,829 key-char occurrences; `ゔ` appears in 8,643 keys and `ヴ` in 0; `ゐ`/`ゑ`/`ゎ` occur (27/158/28 keys); `～` (U+FF5E fullwidth tilde, not U+301C `〜`) in 19 keys; ASCII appears in only 443 key-char occurrences (e.g. keys `0`,`1`,`2` → surfaces `0`,`1`,`2`, and `10がつのこと`); `・` in 85; punctuation `、`/`。`/`「` exist as keys with 1–2 entries each. There is no entry mapping a kana number reading to Arabic digits (`じゅうご` → 十戸/銃後/ジュウゴ only). Symbol candidates in Mozc come from a separate `src/data/symbol/symbol.tsv`.
- **Source**: character census script over downloaded dictionary00–09.txt at 40437a0; `grep -P '^じゅうご\t'`; repository tree `gh api repos/google/mozc/git/trees/40437a0...?recursive=1` (src/data/symbol/)
- **Confidence**: high
- **Why it matters here**: Normalization (§6.2) must produce exactly this key alphabet: katakana→hiragana with ヴ→ゔ, keep ー, map dataset 〜 vs ～ consistently; ASCII/digits/most symbols will not be found in the dictionary and need unknown-word (§5.3) handling.

## Finding: Mozc's own KatakanaToHiragana maps ヴ→ゔ and keeps ー; NormalizeVoicedSoundMark folds combining marks

- **Claim**: Mozc `KatakanaToHiragana` test expects `…ワヮヲンヰヱヴ` → `…わゎをんゐゑゔ`, `ウマー` → `うまー` (ー kept), and non-katakana (`工藤`, `abc`) passed through unchanged. `NormalizeVoicedSoundMark` converts `う゛ぁ`→`ゔぁ` and combining U+3099/U+309A sequences to precomposed kana (e.g. `ぱ`→`ぱ`). jaconv's `kata2hira` table (used to build the dataset) maps `ヵ`→`ゕ`, `ヶ`→`ゖ`, `ヴ`→`ゔ`, `ー`→`ー`.
- **Source**: https://github.com/google/mozc/blob/40437a0731f6b358a5478b74f346e8c121c37342/src/base/strings/japanese_test.cc lines 67–90, 132–161; https://github.com/ikegami-yukino/jaconv/blob/master/jaconv/conv_table.py (HIRAGANA / FULL_KANA / K2H_TABLE)
- **Confidence**: high
- **Why it matters here**: A rule "jaconv-style kata2hira + NormalizeVoicedSoundMark equivalent" reproduces the dictionary's key convention; ヵ/ヶ → ゕ/ゖ yields keys absent from the dictionary (only one key contains ヶ, none ゕ/ゖ), so those need an explicit rule or will be counted as normalization drops.

## Finding: zenz-v2.5-dataset is two JSONL files with fields input/output/left_context, single HF config

- **Claim**: Repo `Miwa-Keita/zenz-v2.5-dataset` (revision sha `7d9c9ea36347b638a627c1d264da48ebc7eb38aa`, lastModified 2025-01-17) contains `train_wikipedia.jsonl` (4,131,415,181 bytes) and `train_llm-jp-corpus-v3.jsonl` (32,384,375,603 bytes). Fields per the card: `input: str` (katakana, may contain symbols, digits, spaces), `output: str`, `left_context: Optional[str]` (null in ~67.5% of sampled rows). The datasets-server exposes only config `default`, split `train` (both files merged, no source column); the card claims ~190M pairs while datasets-server's partial estimate is 128,695,881 rows.
- **Source**: https://huggingface.co/api/datasets/Miwa-Keita/zenz-v2.5-dataset; https://huggingface.co/api/datasets/Miwa-Keita/zenz-v2.5-dataset/tree/main; https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/raw/main/README.md; https://datasets-server.huggingface.co/splits?dataset=Miwa-Keita/zenz-v2.5-dataset; https://datasets-server.huggingface.co/size?dataset=Miwa-Keita/zenz-v2.5-dataset; first 3 MB of each file via HTTP Range
- **Confidence**: high
- **Why it matters here**: The "subsets" are files, not HF configs; the source label (§6.1) must be derived by loading each file separately, e.g. `load_dataset("json", data_files="hf://datasets/Miwa-Keita/zenz-v2.5-dataset/train_wikipedia.jsonl", streaming=True)` (hf:// data_files documented at https://huggingface.co/docs/datasets/loading), and the dataset revision sha should be recorded with the Mozc SHA.

## Finding: License per card — Wikipedia file CC BY-SA 4.0; llm-jp file ODC-BY + Common Crawl ToU; the latter is ~89% of bytes

- **Claim**: The card states files without a note are CC BY-SA 4.0; `train_wikipedia.jsonl` (built from the Feb-2024 Japanese Wikipedia archive) is CC BY-SA 4.0; `train_llm-jp-corpus-v3.jsonl` (built from llm-jp-corpus-v3 `ja/ja_cc/level0/CC-MAIN-2023-40.jsonl.gz`) is under ODC-BY and the Common Crawl terms of use. Readings were produced with MeCab + ipadic-NEologd + jaconv, with intentional reading variation (ニホン/ニッポン). The HF metadata (`cardData`) has no `license` field. By bytes the llm-jp file is 32.4 GB of 36.5 GB (~89%).
- **Source**: https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/raw/main/README.md; HF API `cardData` and tree sizes (above)
- **Confidence**: high
- **Why it matters here**: Spec §6.1 says "大部分は CC BY-SA 4.0" — the card does not support "大部分" by volume (most data is the ODC-BY file); the rest of §6.1 (two sources, archive date, CC-MAIN-2023-40, MeCab+NEologd+jaconv, ニホン/ニッポン) matches. This is the DOCS-AUDIT #10 fix-doc delta.

## Finding: Dataset inputs carry raw ASCII, symbols, half-width kana, kanji leakage, and kana-read numbers whose outputs are digits

- **Claim**: In a sample of 12,681 Wikipedia and 15,796 llm-jp rows (first 3 MB of each file): ASCII digits appear in 8.1% / 11.3% of inputs and alphabetic ASCII in 6.0% / 7.8%, and in every sampled such row the ASCII run is copied verbatim into the output; ASCII symbols in 14.4% / 20.6%; ASCII spaces 7.9% / 21.2%; full-width punctuation (、。「」（）・！？～〜) passes through unchanged; both `〜` (U+301C) and `～` (U+FF5E) occur; half-width katakana 0.1% / 0.4% (e.g. `ｻｻｹﾞ` kept in output); kanji leak into the input in 1.1% / 0.3% (e.g. `アワセ胞体`); NFKC would change 9.0% / 12.5% of inputs; outputs contain digits while the input has none (number read in kana, e.g. `ジュウゴネンカン`→`15年間`) in 17.7% / 8.9% of rows; ヴ appears in 1.4% / 0.3%. Some rows have input/output length mismatch (truncated reading vs longer output).
- **Source**: HTTP Range fetch of https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/resolve/main/train_wikipedia.jsonl and .../train_llm-jp-corpus-v3.jsonl (bytes 0–3,000,000), character-class census script
- **Confidence**: medium
- **Why it matters here**: Sample is the head of each file only (not random), so rates are indicative; but it shows the normalization/filter rules of §6.2 must decide ASCII/symbol/space/half-width handling, and that kana-number→digit rows cannot get a gold path while number conversion is vetoed (§5.5) — a predictable, separately countable drop reason for the coverage report.

## Assigned questions — answers

- 固定する Mozc のコミットと、dictionary_oss のファイル名・形式（dictionary0*.txt、connection_single_column.txt、id.def、segmenter.def）の確認。DOCS-AUDIT #11。 → Candidates: `40437a0731f6b358a5478b74f346e8c121c37342` (latest dictionary update, 2026-11-26) or tag `3.35.6354` = `0136c35782536cb43d710575c311cd4185982738` (2026-10-16); selection is a decide item. Formats confirmed: dictionary00–09.txt = TSV `key lid rid cost value` (+ optional 6th column `SPELLING_CORRECTION`, 60 lines); connection_single_column.txt = header 2672 then 2672² costs, index → (rid = i // N, lid = i % N); id.def = `id POS` 2672 lines; segmenter.def exists but at `src/data/rules/segmenter.def`, not dictionary_oss (spec §3 line 39 lists only dictionary0*.txt / connection / id.def, which are correct). Fetch per file at SHA via raw.githubusercontent.com (sources in findings above).
- zenz-v2.5-dataset の実際のサブセット構成・フィールド・ライセンス表記の確認。DOCS-AUDIT #10。 → Two files `train_wikipedia.jsonl` (4.1 GB, CC BY-SA 4.0, Feb-2024 jawiki) and `train_llm-jp-corpus-v3.jsonl` (32.4 GB, ODC-BY + Common Crawl ToU, CC-MAIN-2023-40); fields `input` (katakana with symbols/digits/spaces), `output`, `left_context` (nullable); one HF config `default`/split `train` with no source column; card says ~190M pairs. Spec §6.1 is accurate except "大部分は CC BY-SA 4.0" (by volume most data is ODC-BY). Source: dataset card README.md and HF API/datasets-server.
- 正規化規則（長音記号・記号・英数字）の決め方。仕様書 §6.2。 → No authoritative rule exists in either source; the evidence constrains the choice: Mozc keys are hiragana with `ー` kept, `ゔ` (never ヴ), `～` U+FF5E, rare ASCII/symbol keys; Mozc's KatakanaToHiragana keeps ー and maps ヴ→ゔ; jaconv (dataset builder) maps ヵ/ヶ→ゕ/ゖ which the dictionary lacks; dataset inputs contain verbatim ASCII alphanumerics, full-width punctuation, both 〜/～, half-width kana, and leaked kanji. The rule set (e.g. NFKC or not, 〜→～, ASCII/symbol as unknown-word nodes vs filter, kanji-in-input filter) is a decider/user choice; sources in findings above.

## Dead ends

- GitHub Releases for google/mozc — none published (`gh api repos/google/mozc/releases` empty); only tags exist, so a "release" pin means a tag's commit.
- `src/base/japanese_util.cc` — no longer exists at 40437a0 (404); implementation moved to `src/base/strings/japanese.cc`, tests in `japanese_test.cc`.
- HF datasets-server row counts — marked `partial: true` (32,983,392 rows processed, estimate 128.7M), so it cannot confirm the card's ~190M figure.
- Random-sample statistics of the dataset — not attempted (36.5 GB); only file heads were sampled via HTTP Range.

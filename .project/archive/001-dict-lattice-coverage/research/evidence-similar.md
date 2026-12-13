# Evidence — similar

<!-- Written by one researcher role. Consumed by the decider. -->

Dimension: similar
Questions assigned: zenz-v2.5-dataset の実際のサブセット構成・フィールド・ライセンス表記の確認。DOCS-AUDIT #10。; 正規化規則（長音記号・記号・英数字）の決め方。仕様書 §6.2。

Method note: dataset facts come from the Hugging Face API and README at revision `7d9c9ea36347b638a627c1d264da48ebc7eb38aa` (lastModified 2025-01-17). Character statistics come from the first 200,000 bytes of each JSONL file, fetched with an HTTP range request: 861 Wikipedia rows and 1,040 llm-jp rows. That is a head sample, not a random sample. Mozc statistics cover all 1,281,974 entries in `dictionary00.txt`–`dictionary09.txt` at google/mozc master `2b9916deb8204f121a91e6ddad7bf88f0567d706` (2026-12-07). The analysis scripts are throwaway scripts in the session scratchpad.

## Finding: zenz-v2.5-dataset has exactly two JSONL subsets and three fields

- **Claim**: At revision 7d9c9ea, the dataset repo holds `train_wikipedia.jsonl` (4,131,415,181 bytes) and `train_llm-jp-corpus-v3.jsonl` (32,384,375,603 bytes), about 36.5 GB in total. The README says it has about 190M pairs. Each row is `{"input": str, "output": str, "left_context": Optional[str]}`. The README says input is a katakana string that may contain symbols, digits and spaces, and that `left_context` may be null.
- **Source**: https://huggingface.co/api/datasets/Miwa-Keita/zenz-v2.5-dataset/tree/main ; https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/raw/main/README.md (section 形式)
- **Confidence**: high
- **Why it matters here**: This confirms spec §6.1: two subsets, the tens-of-GB scale that requires streaming, and the triple of left context, reading and output. The loader can use the file name as the source label. Each subset is a single file, not a datasets config, so the loader needs `data_files=` per subset. That last point is an inference.

## Finding: License wording matches the spec; the card has no machine-readable license field

- **Claim**: The README states CC BY-SA 4.0 as the default and for `train_wikipedia.jsonl`, which is based on the February 2024 jawiki archive. It states ODC-BY plus the Common Crawl terms of use for `train_llm-jp-corpus-v3.jsonl`, which is based on llm-jp-corpus-v3 `ja/ja_cc/level0/CC-MAIN-2023-40.jsonl.gz`. The card YAML (`cardData`) has no `license:` key.
- **Source**: https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/raw/main/README.md (section ライセンス); https://huggingface.co/api/datasets/Miwa-Keita/zenz-v2.5-dataset (`cardData`)
- **Confidence**: high
- **Why it matters here**: For DOCS-AUDIT #10, spec §6.1's license text is correct. Tooling that reads the HF license metadata gets nothing back, so the provenance metadata should record the subset file name and the README revision SHA (an inference).

## Finding: The spec's "MeCab + ipadic-NEologd + jaconv" reading claim is only implied by the card

- **Claim**: The README's 謝辞 section lists MeCab, ipadic-NEologd and jaconv as tools used to build the dataset. It does not say explicitly that readings were assigned with them. It says the dataset applied reading variation (ニホン/ニッポン) and did not prioritize reading accuracy.
- **Source**: https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/raw/main/README.md (sections 注意点, 謝辞)
- **Confidence**: medium
- **Why it matters here**: The spec §6.1 sentence is a reasonable reading of the card but states it more strongly than the card does. A fix-doc could reword it as "built using MeCab, ipadic-NEologd, and jaconv (per the dataset card)".

## Finding: Dataset inputs are not pure katakana

- **Claim**: In the head sample (Wikipedia / llm-jp), these shares of inputs contain: ASCII digits 6.3% / 10.9%, ASCII letters 5.5% / 7.3%, half-width spaces 7.8% / 21.0%, full-width ASCII punctuation such as （）！？： 8.0% / 12.0%, and leftover kanji 1.9% / 0.3%. One leftover-kanji example is input `ゴルジハシンケイサイボウガアワセ胞体デアル` for output `合胞体`. No input contained hiragana.
- **Source**: HF range-fetched heads of `train_wikipedia.jsonl` and `train_llm-jp-corpus-v3.jsonl` at revision 7d9c9ea; the classification script counted rows per character class.
- **Confidence**: medium
- **Why it matters here**: Spec §6.2 step 2 ("katakana→hiragana") is not enough on its own. Normalization must decide what happens to ASCII, spaces, full-width punctuation and stray kanji, and the drop-reason taxonomy needs a "normalization problem" bucket. The caveat is that the head sample may not represent the whole file.

## Finding: Output digits and Latin letters are often read out as kana in the input

- **Claim**: In the head sample, the output contains more digit characters than the input in 18.8% (Wikipedia) and 11.4% (llm-jp) of rows. Examples: `コウコウマデクラシックバレエヲジュウゴネンカン` → `15年間`, and `ニカイメ` → `2回目`. The output contains more Latin letters than the input in 7.0% and 10.3% of rows, for example `ケーアールワイ` → `KRY`. The non-alphanumeric symbol sequence differs between input and output in 4.9% and 3.4% of rows: `・` and `！` appear in the output but not the input, and `%`/`−` are read as `パーセント`/`マイナス`.
- **Source**: same head samples; comparison script over input/output digit, Latin and symbol counts.
- **Confidence**: medium
- **Why it matters here**: Spec §5.5 excludes number conversion in v0. Rows of the `ジュウゴ→15` kind therefore have no gold path unless the Mozc dictionary happens to list them, which will push M1 coverage down noticeably. A dedicated drop reason (such as "number/latin read as kana") would separate these rows from true OOV words and reading errors.

## Finding: Mozc dictionary readings are hiragana that keep ー and use ゔ

- **Claim**: Across all 1,281,974 dictionary_oss entries: 174,829 readings contain `ー`, kept literally (e.g. `ああるとこーひー` → `アアルトコーヒー`, not vowel-expanded). 8,643 readings use `ゔ` and none use `ヴ`. 185 use `ゐ`/`ゑ` and none use `ゕ`/`ゖ`. 241 contain `・`. Only 312 contain ASCII digits (e.g. reading `1` → `1`, `10がつのこと`) and 27 contain ASCII letters (e.g. `FAQ`, `Web`). Latin acronyms are otherwise keyed by kana spelling, e.g. `えいびーしー` → `ABC` and `けー` → `ケー`.
- **Source**: https://github.com/google/mozc/tree/2b9916deb8204f121a91e6ddad7bf88f0567d706/src/data/dictionary_oss (dictionary00–09.txt, column 1 character-class counts)
- **Confidence**: high
- **Why it matters here**: To be looked up, a normalized reading must keep `ー` and map `ヴ`→`ゔ`. Plain code-point katakana→hiragana does both, because U+30F4 maps to U+3094. Normalization must not expand long vowels. ASCII in the input mostly has no reading key, so it needs pass-through nodes or a policy.

## Finding: Several input symbols have no Mozc reading at all

- **Claim**: After code-point katakana→hiragana, 14.3% (Wikipedia) and 22.7% (llm-jp) of head-sample rows contain a character that appears in no Mozc reading. The top offenders are `（` `）` `#` `！` `？` `：` and lowercase ASCII letters. 17.1% and 33.6% contain a non-hiragana character with no 1-character Mozc entry; the half-width space is the most common. Mozc does have 1-character symbol readings for `、` `。` `「` `・` and ASCII `(`, but not for full-width `（`.
- **Source**: same dictionary_oss files; coverage script joining the dataset head samples against the set of Mozc reading characters and single-character readings.
- **Confidence**: medium
- **Why it matters here**: The spec §5.3 unknown-word nodes cover only hiragana and katakana. Without a symbol/ASCII pass-through node or a width-folding rule, a fifth to a third of rows can never have a gold path for purely mechanical reasons. That would distort the coverage report that SC2 requires.

## Finding: Mozc always adds character-type nodes for any character

- **Claim**: `ImmutableConverter::AddCharacterTypeBasedNodes` runs after every prefix lookup. It always adds a 1-character node whose value equals its key, with `number_id_` and cost 3000 for numbers, or `unknown_id_` and cost 32767 otherwise. For ALPHABET, KATAKANA and NUMBER it also adds a node over the maximal run of the same script and form type, at cost kMaxCost/2.
- **Source**: https://github.com/google/mozc/blob/2b9916deb8204f121a91e6ddad7bf88f0567d706/src/converter/immutable_converter.cc (lines 666–746, constants at 87–89)
- **Confidence**: high
- **Why it matters here**: Mozc is the precedent for an identity node per character, not only per kana, plus grouped runs. Adopting it keeps the lattice total over symbols and ASCII, and it maps cleanly onto spec §5.3's `is_unk` with a fixed lid/rid.

## Finding: Mozc's reading-normalization recipe is width fold, kana fold, then voiced-mark fold

- **Claim**: Mozc `user_dictionary_util::NormalizeReading` applies `FullWidthAsciiToHalfWidthAscii`, then `HalfWidthKatakanaToFullWidthKatakana`, then `KatakanaToHiragana`, then `NormalizeVoicedSoundMark`. The system dictionary loader (`text_dictionary_loader.cc`) applies only `NormalizeVoicedSoundMark` to the key and value columns.
- **Source**: https://github.com/google/mozc/blob/2b9916deb8204f121a91e6ddad7bf88f0567d706/src/dictionary/user_dictionary_util.cc (lines 96–100); https://github.com/google/mozc/blob/2b9916deb8204f121a91e6ddad7bf88f0567d706/src/dictionary/text_dictionary_loader.cc (lines 306, 313)
- **Confidence**: high
- **Why it matters here**: This is an existing normalization recipe from the dictionary's own source that the spec §6.2 rule can copy, and it is the same function sweet-ime would need for parity. Full-width→half-width folding also makes `（`→`(` hit Mozc's existing `(` entry. Whether that is right for the output side is a separate question.

## Finding: azooKey/Zenzai keeps katakana for the model and adds pass-through nodes in its lattice

- **Claim**: `ZenzPromptBuilder` sends `composingText.toKatakana()` to zenz. `ZenzContext.preprocessText` replaces " " with U+3000 and removes newlines before tokenizing. `DicdataStore.getWiseDicdata` adds lattice entries for a span that parses as an Int (the digits themselves plus kansuji), for Roman-alphabet spans on an en_US keyboard, and for any single character: an identity element when its katakana and hiragana forms are equal (symbols), otherwise both a hiragana and a katakana element.
- **Source**: https://github.com/azooKey/AzooKeyKanaKanjiConverter/blob/6da817432df43103904332a237a424a1ff015d14/Sources/KanaKanjiConverterModule/ConversionAlgorithms/Zenzai/Zenz/ZenzPromptBuilder.swift ; .../Zenzai/Zenz/ZenzContext.swift (lines 444–448) ; .../DictionaryManagement/DicdataStore.swift (lines 748–788)
- **Confidence**: high
- **Why it matters here**: The zenz/azooKey stack this project benchmarks against has symbol pass-through nodes of the same kind Mozc has. Spec §5.3 should probably add them for lattice parity with comparable converters. The space→U+3000 detail matters for the character vocabulary and the sweet-ime JSONL.

## Finding: AJIMEE-Bench uses katakana input and multiple acceptable outputs

- **Claim**: AJIMEE-Bench (JWTD_v2/v1) items have `context_text`, `input` (katakana), `expected_output` (a list of acceptable conversions) and `original_text`. Its `calculate_accuracy_at1` returns 1 when the attempt is in the reference list, and `calculate_MinCER` takes the minimum CER over references. The data is CC-BY-SA 3.0 and the evaluation code is CC0.
- **Source**: https://github.com/ensan-hcl/AJIMEE-Bench/blob/401666cd56d1a570c2021798b64b6da4396bfd45/README.md ; .../utils.py
- **Confidence**: high
- **Why it matters here**: The zenz ecosystem's benchmark keeps katakana input. For sweet-ime parity, the spec §9 JSONL export should store the original katakana reading, with normalization applied inside the pipeline. Multi-reference accuracy is precedent for counting orthographic variants that spec §6.2 keeps as multiple gold paths.

## Finding: Sudachi normalizes input with an offset map and collapses prolonged-mark runs

- **Claim**: Sudachi `DefaultInputTextPlugin` lowercases and NFKC-normalizes each character except those on the `rewrite.def` ignore list, and applies explicit replacements such as half-width `ｶﾞ`→`ガ`. `ProlongedSoundMarkInputTextPlugin` collapses runs of `ー`, `-`, `⁓`, `〜` and `〰` into one `ー` in the default `sudachi.json`. All edits go through `InputTextBuilder.replace`, which preserves the mapping from normalized to original offsets.
- **Source**: https://github.com/WorksApplications/Sudachi/blob/develop/src/main/java/com/worksap/nlp/sudachi/DefaultInputTextPlugin.java ; .../ProlongedSoundMarkInputTextPlugin.java ; https://github.com/WorksApplications/Sudachi/blob/develop/src/main/resources/sudachi.json ; .../rewrite.def
- **Confidence**: high
- **Why it matters here**: A rule-file-driven, offset-preserving design fits spec §6.2 ("決めて統一する"), §6.4 (truncation at node boundaries) and the sweet-ime parity concern. The normalization map must stay invertible so spans, truncation points and exported test vectors refer to one coordinate system. Collapsing runs of ー would break Mozc keys that contain `ーー`, so that rule is a choice, not a default.

## Finding: MeCab adds virtual nodes for unreachable gold morphemes during training

- **Claim**: MeCab's char.def columns are invoke timing (0: skip unknown processing when known words exist; 1: always run it), grouping, and max length. During CRF training, a gold morpheme that cannot be produced even after unknown-word processing is added as a "virtual node" (`adding virtual node: ...`). The sentence is not discarded.
- **Source**: https://taku910.github.io/mecab/learn.html (char.def section; training output section)
- **Confidence**: high
- **Why it matters here**: This is the main alternative to spec §6.2's "drop rows with no gold path". The decider should record the choice. Dropping matches the spec and keeps training and inference lattices identical (§5.5). Virtual nodes recover data but create train-only nodes the model never sees at inference. The spec's choice conflicts with this precedent and is recorded, not decided.

## Finding: The prior discriminative kana-kanji work used clean data and names unknown words and numbers as residual failures

- **Claim**: Tokunaga, Okanohara and Mori (WTIM 2011) train a structured SVM over a dictionary-built DAG with Viterbi decoding. They use human-annotated BCCWJ (OC/OW/PN/PB), not auto-assigned readings, and report about a 3% gain over a generative LM baseline. Their error analysis says unknown-word failures "cannot be reduced" by the method and lists numeric orthographic variants (6 / 六 / VI) as a failure class.
- **Source**: https://aclanthology.org/W11-3502.pdf (sections 2.1, 5.1, 5.6.2, 5.6.3)
- **Confidence**: high
- **Why it matters here**: This is the closest published precursor to the spec's design. It predicts that coverage on zenz-v2.5's noisy auto-read data will be lower than on clean corpora (consistent with spec §6.2's own expectation). It also suggests counting digit/kansuji variants separately in the drop and error taxonomies.

## Assigned questions — answers

- zenz-v2.5-dataset の実際のサブセット構成・フィールド・ライセンス表記の確認。DOCS-AUDIT #10。 → The README and HF tree API at revision 7d9c9ea confirm two subset files, `train_wikipedia.jsonl` (4.13 GB, February 2024 jawiki) and `train_llm-jp-corpus-v3.jsonl` (32.4 GB, CC-MAIN-2023-40), with about 190M pairs. Fields are `input` (katakana that may include symbols, digits and spaces), `output`, and `left_context` (nullable). Licenses are CC BY-SA 4.0 for Wikipedia and the default, and ODC-BY plus the Common Crawl ToU for llm-jp. The card YAML has no license key. Spec §6.1 is accurate, with one caveat: "MeCab + ipadic-NEologd + jaconv で付与" is inferred from the acknowledgments and is not stated outright. Inputs also contain ASCII, spaces, full-width punctuation and occasional kanji, which spec §6.2 does not mention.
- 正規化規則（長音記号・記号・英数字）の決め方。仕様書 §6.2。 → No external authority fixes this rule. Comparable systems suggest a recipe. (a) Derive the reading side from the target dictionary: Mozc keeps literal `ー` and uses `ゔ`, so map katakana→hiragana by code point (ヴ→ゔ) and never expand long vowels (Mozc dictionary_oss stats). (b) Copy Mozc `NormalizeReading`: full-width ASCII→half-width, half-width kana→full-width, katakana→hiragana, voiced-mark fold (user_dictionary_util.cc). (c) Keep the lattice total for symbols and ASCII with identity pass-through nodes, as Mozc `AddCharacterTypeBasedNodes` and azooKey `getWiseDicdata` both do; spec §5.3 lacks these. (d) Keep an offset map from normalized to original text, as Sudachi `InputTextBuilder` does, and export the original katakana for sweet-ime/AJIMEE parity. (e) Treat number/Latin-read-as-kana rows as a named drop reason, since v0 excludes number conversion. Whether to collapse ー runs (Sudachi does) or add MeCab-style virtual nodes instead of dropping rows are open choices with conflicting precedents. Sources are listed in the findings above.

## Dead ends

- Zenzai NLP2025 paper (https://www.anlp.jp/proceedings/annual_meeting/2025/pdf_dir/P1-19.pdf) — downloaded, but pypdf text extraction produced garbled Japanese because of font encoding, so its data and normalization sections could not be read or cited.
- MeCab unk.html (https://taku910.github.io/mecab/unk.html) — an overview only; the char.def semantics are in learn.html, which was used instead.
- Hugging Face `cardData` license field — absent, so license facts come only from the README prose.
- Full-file or random sampling of the dataset — not done because the files are 4–32 GB. Statistics are from the first ~200 KB of each file and are marked medium confidence.

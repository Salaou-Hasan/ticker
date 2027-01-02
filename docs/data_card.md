# Ticker-v0 Pretraining Data Card

## Mixture

The official run uses **exactly 1,200,000,000 non-padding training target
tokens** across six English-only categories (`configs/data.yaml`):

| Category | Share | Target tokens | Source | Revision | License |
|---|---:|---:|---|---|---|
| general_web | 40.0% | 480,000,000 | `mlfoundations/dclm-baseline-1.0` | `a3b142c183aebe5af344955ae20836eb34dcf69b` | CC-BY-4.0 |
| educational_web | 25.0% | 300,000,000 | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | ODC-BY |
| math_stem | 10.5% | 126,000,000 | `HuggingFaceTB/finemath` (`finemath-4plus`) | `e92b25a616738fe95dc186b64dfb19f9c8525594` | ODC-BY |
| code_education | 9.5% | 114,000,000 | `Avelina/python-edu-cleaned` | `3fedf55e02e72dd1fd68963f991f5e91adcb0f8d` | ODC-BY |
| technical_reference | 7.5% | 90,000,000 | `allenai/peS2o` (`v2`) | `636a503e44a3ca1b58e01fb61eab0825cd574de0` | ODC-BY |
| synthetic_education | 7.5% | 90,000,000 | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | `3ba9d605774198c5868892d7a8deda78031a781f` | ODC-BY |

Source substitutions and rationale are preserved in `configs/data.yaml`:

- `Avelina/python-edu-cleaned` is a text-bearing mirror of the scored
  SmolLM-Corpus `python-edu` subset; the upstream config ships metadata only.
- `allenai/peS2o` v2 is used as the open-access technical/scientific reference
  corpus; per-record source identifiers are retained.

Dataset-card licenses are not universal legal clearance for every underlying
document; upstream provider terms (e.g., Common Crawl, The Stack v2, S2ORC)
remain in force. Per-stream provenance and license manifests are emitted by
`scripts/build_corpus.py` into the tokenized corpus directory.

## Processing and splits

1. Streaming adapter normalizes each source into the common record schema with
   `record_id`, source/config/revision, document id, URL/provenance id, license,
   domain, raw text, and upstream metadata.
2. Cleaning: Unicode NFC, HTML script/style/tag stripping and entity unescape,
   whitespace normalization (code/math/reference line indentation preserved).
3. English filter: `langdetect` confidence >= 0.90 on prose; code/math records
   use an ASCII/prose route to avoid rejecting source code with sparse prose.
4. Quality filter: minimum/maximum length, secret/PII pattern rejection,
   repetitive-line/word rejection, low-information symbol guard.
5. Global deduplication across all sources: SHA-256 exact dedup plus 64-permutation
   MinHash LSH (8 bands x 8 rows, Jaccard threshold 0.80) in SQLite.
6. Deterministic document-level split by provenance identity: 98% train,
   1% validation, 1% test, applied before token chunking.
7. Frozen-tokenizer encode to uint16 streams with a per-category training cap
   of exactly `target_tokens + 1` stored tokens. The `+1` supplies the final
   next-token context target; `PackedTokenDataset` yields exactly
   `target_tokens` next-token targets per category. Validation/test streams use
   category-proportional targets (12M total each).
8. Manifest records token counts, document counts, stream SHA-256 hashes,
   tokenizer hash, category quotas, dedup statistics, and per-category
   acceptance/rejection counters in `audit/data_quality_report.json`.

## Known limitations

- Automated language/quality filters are imperfect.
- License metadata is recorded per source, not re-verified per document.
- Synthetic educational content (Cosmopedia) is a minority and quality-filtered,
  but remains model-generated.
- Decontamination against standardized benchmarks is documented in the
  evaluation report; exact/near-duplicate checks should be run before final
  benchmark claims.

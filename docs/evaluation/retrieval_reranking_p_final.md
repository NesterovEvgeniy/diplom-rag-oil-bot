# Retrieval / Reranking P Final Report

Status: completed_without_runtime_change.

Date: 2026-05-08

## Goal

Block P investigated whether retrieval, reranking, or final context selection could be safely
improved before defense. The work was intentionally diagnostic and offline-first: production
retrieval/reranking logic was not changed during the block.

The main question was whether the selected runtime stack had a ranking problem that could be
improved without changing embeddings, Qdrant collection, selected LLM, ingestion, or the closed
corpus architecture.

## Baseline Before Block P

Selected runtime:

```text
embed_model = text-embedding-bge-m3
embed_dim = 1024
qdrant_collection = aroma_chunks_bge_m3_v2
llm_model = mistralai-mistral-nemo-instruct-2407
rag_top_k_final = 10
question_validation_enabled = 1
strict_citations = 1
```

Baseline retrieval/RAG triad metrics:

```text
context_precision_at_k = 0.12444444444444445
context_recall_at_k = 0.9111111111111111
source_hit_at_k = 1.0
page_hit_at_k = 0.9111111111111111
chunk_hit_at_k = null
avg_retrieval_time_sec = 0.08863409555310177
```

The baseline already found the correct source very reliably and usually had the expected page
somewhere in top-k. The weak point was top-1 ranking.

## P.1 Retrieval / Reranking Diagnostics

P.1 added read-only diagnostics over the gold v2 answerable questions.

Artifacts:

- `scripts/analyze_retrieval_reranking_p1.py`
- `tests/unit/test_retrieval_reranking_p1.py`
- `docs/evaluation/retrieval_reranking_p1.md`
- `data/evaluation/retrieval_reranking_p1/`

Summary:

```text
answerable_questions = 45
skipped_strict_questions = 15
source_hit_rate = 1.0
page_hit_rate = 0.9111111111111111
top1_page_hit_rate = 0.5333333333333333
correct_top1 = 24
correct_in_topk_not_top1 = 17
correct_source_wrong_page = 4
wrong_source = 0
no_expected_context_in_topk = 0
```

Conclusion: retrieval mostly finds the right source and often the right page in top-k, but top-1
ranking is the main weakness.

## P.2 Offline Reranking Experiments

P.2 tested simple offline reranking/context selection strategies over P.1 diagnostics.

Artifacts:

- `scripts/run_reranking_experiments_p2.py`
- `tests/unit/test_reranking_experiments_p2.py`
- `docs/evaluation/retrieval_reranking_p2.md`
- `data/evaluation/retrieval_reranking_p2/`

Strategies:

- baseline current order;
- explicit score sort;
- source/page repetition voting;
- lexical overlap;
- hybrid page vote.

Result: no strategy improved baseline. Lexical/hybrid methods were limited because P.1 diagnostics
did not contain chunk text.

## P.3 Text-enriched Retrieval Snapshot

P.3 built a read-only retrieval snapshot with chunk text and lexical features.

Artifacts:

- `scripts/build_text_enriched_retrieval_snapshot_p3.py`
- `tests/unit/test_text_enriched_retrieval_snapshot_p3.py`
- `docs/evaluation/retrieval_reranking_p3.md`
- `data/evaluation/retrieval_reranking_p3/`

Summary:

```text
answerable_questions = 45
skipped_strict_questions = 15
source_hit_rate = 1.0
page_hit_rate = 0.9111111111111111
top1_page_hit_rate = 0.5333333333333333
avg_rank_first_expected_page = 1.829268292682927
avg_chunk_text_length = 889.9622222222222
percent_chunks_with_text = 1.0
percent_chunks_with_empty_text = 0.0
avg_lexical_overlap_ratio_for_expected_pages = 0.419615553097696
avg_lexical_overlap_ratio_for_non_expected_pages = 0.3347983728059873
warnings = none
```

## P.4 Text-based Reranking Experiments

P.4 reran offline text-based experiments over the P.3 snapshot.

Artifacts:

- `scripts/run_text_reranking_experiments_p4.py`
- `tests/unit/test_text_reranking_experiments_p4.py`
- `docs/evaluation/retrieval_reranking_p4.md`
- `data/evaluation/retrieval_reranking_p4/`

Results:

```text
baseline_current_order top1_page_hit_rate = 0.5333333333333333
lexical_overlap_desc = 0.4
lexical_overlap_count_desc = 0.4
page_vote_text_overlap = 0.4
rank_plus_lexical = 0.5333333333333333
rank_plus_page_vote = 0.5333333333333333
conservative_top3_lexical = 0.4888888888888889
recommended_candidate = null
```

Conclusion: simple lexical and page-vote strategies were not safe enough. They either did not
improve top-1 or worsened it.

## P.5 Score-aware Reranking

P.5 tested score-aware offline strategies using available `final_score`, `dense_score`,
`bm25_score`, and `rrf_score`.

Artifacts:

- `scripts/analyze_score_aware_reranking_p5.py`
- `tests/unit/test_score_aware_reranking_p5.py`
- `docs/evaluation/retrieval_reranking_p5.md`
- `data/evaluation/retrieval_reranking_p5/`

All score fields were available:

```text
final_score = 450/450
dense_score = 450/450
bm25_score = 450/450
rrf_score = 450/450
```

Best offline candidate:

```text
weighted_dense_bm25_dw_0.75
```

Candidate result:

```text
baseline_top1_page_hit_rate = 0.5333333333333333
candidate_top1_page_hit_rate = 0.6
delta_vs_baseline_top1_page_hit_rate = 0.06666666666666665
page_hit_at_k = 0.9111111111111111 -> 0.9111111111111111
source_hit_at_k = 1.0 -> 1.0
improved_top1_count = 4
worsened_top1_count = 1
```

## P.6 Candidate Validation

P.6 validated `weighted_dense_bm25_dw_0.75` case by case.

Artifacts:

- `scripts/validate_reranking_candidate_p6.py`
- `tests/unit/test_reranking_candidate_validation_p6.py`
- `docs/evaluation/retrieval_reranking_p6.md`
- `data/evaluation/retrieval_reranking_p6/`

Improved cases:

- `exp_v2_festi_009`
- `exp_v2_hill_002`
- `exp_v2_nikolaevsky_004`
- `exp_v2_nikolaevsky_015`

Worsened case:

- `exp_v2_hill_001`

P.6 decision:

```text
candidate_is_safe_for_production_recommendation = false
immediate_runtime_integration_recommended = false
recommended_next_step = manual_review_worsened_case_before_runtime_integration
```

## P.7 Manual Review Pack

P.7 prepared a manual review pack for the five changed top-1 cases.

Artifacts:

- `scripts/prepare_reranking_manual_review_p7.py`
- `tests/unit/test_reranking_manual_review_p7.py`
- `docs/evaluation/retrieval_reranking_p7.md`
- `data/evaluation/retrieval_reranking_p7/reranking_manual_review_pack.md`
- `data/evaluation/retrieval_reranking_p7/`

Manual review result for the worsened case `exp_v2_hill_001`:

- expected reference: `hill_doterra_essential_oils_chemistry.pdf`, page 5;
- baseline top-1: page 5, hit true;
- candidate top-1: page 14, hit false;
- baseline preview better answers why the chemical profile of an essential oil is useful;
- candidate moves top-1 to a less suitable fragment;
- this is a real regression, not an acceptable alternative reference.

## Final Decision

The offline candidate `weighted_dense_bm25_dw_0.75` is rejected for production runtime.

Final status:

```text
block = p_retrieval_reranking
status = completed_without_runtime_change
production_retrieval_changed = false
recommended_candidate = null
offline_candidate_found = weighted_dense_bm25_dw_0.75
offline_candidate_rejected_for_runtime = true
```

Reason:

```text
manual review found real worsened top1 case exp_v2_hill_001
```

Production retrieval/reranking should remain unchanged for defense/demo readiness.

## Explicitly Not Changed

- `.env`
- Qdrant data or collection
- ingestion/indexing
- full LLM evaluation
- Telegram runtime
- selected embedding model
- selected LLM model
- selected Qdrant collection
- production retrieval/reranking code
- answer generation prompt
- strict guard
- medical disclaimer
- feature flags or runtime integration

## Verification Commands

Focused P-block tests:

```powershell
python -m pytest tests/unit/test_retrieval_reranking_p1.py
python -m pytest tests/unit/test_reranking_experiments_p2.py
python -m pytest tests/unit/test_text_enriched_retrieval_snapshot_p3.py
python -m pytest tests/unit/test_text_reranking_experiments_p4.py
python -m pytest tests/unit/test_score_aware_reranking_p5.py
python -m pytest tests/unit/test_reranking_candidate_validation_p6.py
python -m pytest tests/unit/test_reranking_manual_review_p7.py
python -m pytest tests/unit/test_retrieval_reranking_p_final.py
```

Offline diagnostic commands:

```powershell
python -m scripts.analyze_retrieval_reranking_p1
python -m scripts.run_reranking_experiments_p2
python -m scripts.build_text_enriched_retrieval_snapshot_p3
python -m scripts.run_text_reranking_experiments_p4
python -m scripts.analyze_score_aware_reranking_p5
python -m scripts.validate_reranking_candidate_p6
python -m scripts.prepare_reranking_manual_review_p7
```

These commands are read-only with respect to Qdrant and do not call LLM generation.

## Remaining Limitations

- No production reranker was implemented in block P.
- Offline top-1 improvements do not automatically imply better final generated answers.
- Gold v2 has 45 answerable questions; future conclusions should be validated on a larger set.
- Chunk text still contains PDF/OCR extraction artifacts.
- Manual semantic faithfulness and answer quality review remain separate work.

## Future Work

Possible future directions:

- stronger reranker, for example a cross-encoder or learned reranker;
- feature-flagged reranker experiment only after new validation;
- manual analysis of gold questions with wrong or unstable top-1;
- improved chunking/page boundary handling;
- larger and more diverse gold dataset;
- corpus expansion through the prepared admin pipeline;
- separate evaluation of citation quality after any retrieval change.

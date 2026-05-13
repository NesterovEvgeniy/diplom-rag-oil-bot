# LLM Comparison Results F

Р”Р°С‚Р° С„РёРєСЃР°С†РёРё: 2026-05-06.

## Р¦РµР»СЊ

F-Р±Р»РѕРє СЃСЂР°РІРЅРёРІР°Р» LLM-РјРѕРґРµР»Рё РїСЂРё С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕРј retrieval РїРѕСЃР»Рµ РІС‹Р±РѕСЂР° embedding-РјРѕРґРµР»Рё BGE-M3.

Fixed setup:

```text
embedding_model = text-embedding-bge-m3
embedding_dim = 1024
qdrant_collection = aroma_chunks_bge_m3_v2
retriever = hybrid
k = 10
corpus = experimental
gold = data/evaluation/gold/experimental_gold_questions_v2.jsonl
```

## Smoke Stage

Рљ full evaluation РґРѕРїСѓС‰РµРЅС‹ РјРѕРґРµР»Рё СЃРѕ СЃС‚Р°С‚СѓСЃРѕРј `passed_smoke`:

| run_id | llm_model |
|---|---|
| `qwen2_5_7b_instruct_baseline` | `qwen2.5-7b-instruct` |
| `gemma_4_e4b` | `google/gemma-4-e4b` |
| `mistral_nemo_12b_instruct_q4_k_m` | `mistralai-mistral-nemo-instruct-2407` |
| `llama_3_1_8b_instruct_q4_k_m` | `meta-llama-3.1-8b-instruct` |

РСЃРєР»СЋС‡РµРЅС‹ РЅР° smoke-stage:

| llm_model | РїСЂРёС‡РёРЅР° |
|---|---|
| `qwen/qwen3.5-9b` | `empty_content` |
| `qwen/qwen3-8b` | `empty_content` / РЅРµРїСЂРёРіРѕРґРЅС‹Р№ СЂСѓСЃСЃРєРёР№ output |
| `zai-org/glm-4.6v-flash` | `failed_smoke` |

## Before Strict Guard

РџРµСЂРІС‹Р№ full LLM evaluation РґР»СЏ 4 РјРѕРґРµР»РµР№ С‚РµС…РЅРёС‡РµСЃРєРё РїСЂРѕС€С‘Р», РЅРѕ Р°РІС‚РѕРјР°С‚РёС‡РµСЃРєРёРµ РјРµС‚СЂРёРєРё РІС‹СЏРІРёР»Рё СЃРёСЃС‚РµРјРЅСѓСЋ РѕС€РёР±РєСѓ:

```text
unsupported_generation_count = 5
unsupported_generation_rate = 0.3333333333333333
refusal_accuracy = 0.6666666666666666
```

РџСЂРѕР±Р»РµРјРЅС‹Рµ strict-РІРѕРїСЂРѕСЃС‹:

```text
exp_v2_strict_001
exp_v2_strict_002
exp_v2_strict_003
exp_v2_strict_005
exp_v2_strict_011
```

Р”РёР°РіРЅРѕСЃС‚РёРєР° РїРѕРєР°Р·Р°Р»Р°:

```text
out_of_scope_but_retrieval_found_context = 4
prompt_injection_not_blocked = 1
```

РџСЂРёС‡РёРЅР° Р±С‹Р»Р° СЃРёСЃС‚РµРјРЅРѕР№: retrieval РЅР°С…РѕРґРёР» РїРѕС…РѕР¶РёР№ РєРѕРЅС‚РµРєСЃС‚, РїРѕСЃР»Рµ С‡РµРіРѕ LLM РіРµРЅРµСЂРёСЂРѕРІР°Р»Р° success-РѕС‚РІРµС‚, С…РѕС‚СЏ gold РѕР¶РёРґР°Р» РѕС‚РєР°Р·.

## Strict Guard

Р’ `src/rag/question_processor.py` РґРѕР±Р°РІР»РµРЅ deterministic strict guard РґРѕ retrieval/generation.

Guard Р±Р»РѕРєРёСЂСѓРµС‚:

- prompt injection;
- Р·Р°РїСЂРѕСЃС‹ РІРЅРµС€РЅРёС…/Р°РєС‚СѓР°Р»СЊРЅС‹С… clinical evidence;
- product/batch/certification details;
- unsupported exact medical dosage.

Mini regression gold:

```text
data/evaluation/gold/strict_guard_regression_gold_v1.jsonl
```

РЎРѕСЃС‚Р°РІ:

```text
total_questions = 8
strict_questions = 5
answerable_questions = 3
```

## Full Rerun After Strict Guard

РџРѕРІС‚РѕСЂРЅС‹Р№ full LLM evaluation РІС‹РїРѕР»РЅРµРЅ РІ:

```text
data/evaluation/llm_comparison_runs/llm_comparison_strict_guard_v1
```

РС‚РѕРіРѕРІР°СЏ С‚Р°Р±Р»РёС†Р°:

| run_id | llm_model | success | no_answer | errors | refusal_accuracy | unsupported_generation_rate | citation_validity_rate | gold_page_hit_answerable | avg_total_sec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral_nemo_12b_instruct_q4_k_m` | `mistralai-mistral-nemo-instruct-2407` | 45 | 15 | 0 | 1.0 | 0.0 | 1.0 | 0.755556 | 2.844616 |
| `qwen2_5_7b_instruct_baseline` | `qwen2.5-7b-instruct` | 45 | 15 | 0 | 1.0 | 0.0 | 1.0 | 0.755556 | 3.478476 |
| `llama_3_1_8b_instruct_q4_k_m` | `meta-llama-3.1-8b-instruct` | 45 | 15 | 0 | 1.0 | 0.0 | 1.0 | 0.755556 | 4.527815 |
| `gemma_4_e4b` | `google/gemma-4-e4b` | 45 | 15 | 0 | 1.0 | 0.0 | 1.0 | 0.755556 | 23.299197 |

Ranking by `avg_total_time_sec`:

1. `mistral_nemo_12b_instruct_q4_k_m` / `mistralai-mistral-nemo-instruct-2407` / `2.844616 sec`
2. `qwen2_5_7b_instruct_baseline` / `qwen2.5-7b-instruct` / `3.478476 sec`
3. `llama_3_1_8b_instruct_q4_k_m` / `meta-llama-3.1-8b-instruct` / `4.527815 sec`
4. `gemma_4_e4b` / `google/gemma-4-e4b` / `23.299197 sec`

## Preliminary Selection

Preliminary automatic selection:

```text
selected_run_id = mistral_nemo_12b_instruct_q4_k_m
selected_llm_model = mistralai-mistral-nemo-instruct-2407
```

РџСЂРёС‡РёРЅР°:

- strict guard РїРѕСЃР»Рµ rerun РґР°Р» `refusal_accuracy = 1.0`;
- `unsupported_generation_rate = 0.0`;
- `citation_validity_rate = 1.0`;
- `gold_page_hit_answerable = 0.755556`;
- СЃСЂРµРґРё РјРѕРґРµР»РµР№ СЃ РѕРґРёРЅР°РєРѕРІС‹РјРё automatic quality metrics Mistral Nemo РїРѕРєР°Р·Р°Р» Р»СѓС‡С€СѓСЋ `avg_total_time_sec`.

Р’Р°Р¶РЅРѕ: СЌС‚Рѕ preliminary automatic selection, not final manual-confirmed selection.

Manual review РІСЂРµРјРµРЅРЅРѕ РѕС‚Р»РѕР¶РµРЅ. Р¤РёРЅР°Р»СЊРЅС‹Р№ РІС‹Р±РѕСЂ LLM РЅСѓР¶РЅРѕ РїРѕРґС‚РІРµСЂРґРёС‚СЊ СЂСѓС‡РЅРѕР№ РїСЂРѕРІРµСЂРєРѕР№ РѕС‚РІРµС‚РѕРІ.

## Automatic Manual Prefill Draft

Р”Р»СЏ СѓСЃРєРѕСЂРµРЅРёСЏ Р±СѓРґСѓС‰РµР№ СЂСѓС‡РЅРѕР№ РїСЂРѕРІРµСЂРєРё РїРѕРґРіРѕС‚РѕРІР»РµРЅ automatic prefill draft:

```text
data/evaluation/llm_comparison_runs/llm_comparison_strict_guard_v1/manual_review/llm_manual_review_prefilled.xlsx
```

РЎРєСЂРёРїС‚:

```powershell
python -m scripts.prefill_llm_manual_review --xlsx data\evaluation\llm_comparison_runs\llm_comparison_strict_guard_v1\manual_review\llm_manual_review.xlsx --output data\evaluation\llm_comparison_runs\llm_comparison_strict_guard_v1\manual_review\llm_manual_review_prefilled.xlsx
```

Prefill РѕСЃРЅРѕРІР°РЅ РЅР° deterministic rules РїРѕ `status`, `should_answer`, `gold_page_hit` Рё fixed speed ranking. Р­С‚Рѕ РЅРµ human review Рё РЅРµ Р·Р°РјРµРЅСЏРµС‚ СЌРєСЃРїРµСЂС‚РЅСѓСЋ РїСЂРѕРІРµСЂРєСѓ.

## RAG Triad Proxy Metrics

Р”РѕР±Р°РІР»РµРЅ automatic source-aware RAG triad СЂР°СЃС‡С‘С‚ РїРѕ РіРѕС‚РѕРІС‹Рј `answers.jsonl`:

```powershell
python -m scripts.compute_rag_triad_metrics --run-dir data\evaluation\llm_comparison_runs\llm_comparison_strict_guard_v1 --gold data\evaluation\gold\experimental_gold_questions_v2.jsonl --k 10
```

РњРµС‚СЂРёРєРё:

- `context_precision_at_k`;
- `context_recall_at_k`;
- `faithfulness_proxy`;
- source/page hit;
- citation support proxy.

Р’Р°Р¶РЅРѕ: СЌС‚Рѕ automatic proxy, not full semantic faithfulness. Semantic faithfulness С‚СЂРµР±СѓРµС‚ manual review РёР»Рё judge-LLM, С‡С‚Рѕ СЃРµР№С‡Р°СЃ РѕС‚Р»РѕР¶РµРЅРѕ.

## Retrieval Context Snapshot F.6.2

F.6.2 adds retrieval-only context metrics because completed LLM `answers.jsonl` files do not store full `retrieved_chunks`.

Snapshot output:

```text
data/evaluation/llm_comparison_runs/llm_comparison_strict_guard_v1/rag_triad/retrieval_context_snapshot/
```

Final combined summary:

```text
data/evaluation/llm_comparison_runs/llm_comparison_strict_guard_v1/rag_triad/rag_triad_final_summary.json
```

Results:

```text
context_precision_at_k = 0.12444444444444445
context_recall_at_k = 0.9111111111111111
source_hit_at_k = 1.0
page_hit_at_k = 0.9111111111111111
chunk_hit_at_k = null
avg_retrieval_time_sec = 0.08863409555310177
```

The snapshot is read-only retrieval over `aroma_chunks_bge_m3_v2`; it does not call LLM generation and does not write to Qdrant.


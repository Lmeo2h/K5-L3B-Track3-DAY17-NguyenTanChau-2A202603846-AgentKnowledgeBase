# Benchmark results

25 questions · generator = MODEL_STRONG (`gemini-4-hydrogen`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 1.5 / 7.5 · fast 0.75 / 3.75

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 6% | 0% | 5.32 | 1.0 | 80 / 94 | 0.0008 | 0 |
| flat | 94% | 98% | 4.24 | 1.0 | 1017 / 75 | 0.0021 | 0 |
| agentic | 96% | 96% | 8.66 | 2.3 | 2238 / 118 | 0.0031 | 0 |
| wiki | 82% | 92% | 3.49 | 1.0 | 1969 / 63 | 0.0034 | 0 |
| graph | 74% | 78% | 3.51 | 1.0 | 2884 / 58 | 0.0048 | 0 |
| hybrid | 90% | 100% | 3.39 | 1.0 | 3064 / 74 | 0.0051 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 75% | 100% | 100% | 75% | 75% |
| conflict (n=1) | 0% | 100% | 100% | 100% | 50% | 50% |
| cross_component (n=3) | 0% | 100% | 100% | 67% | 67% | 100% |
| multi_hop (n=4) | 0% | 88% | 88% | 75% | 50% | 88% |
| single_hop (n=13) | 4% | 96% | 96% | 81% | 81% | 92% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 132 | 193570 / 52537 | 881.7 | 0.4866 |
| graph | 110 | 126825 / 39237 | 722.5 | 0.4845 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q02 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q03 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 0.5 | 0.5 |
| q04 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q05 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q06 | multi_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q09 | cross_component | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q10 | cross_component | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q11 | conflict | 0.0 | 1.0 | 1.0 | 1.0 | 0.5 | 0.5 |
| q12 | single_hop | 0.0 | 0.5 | 0.5 | 0.5 | 1.0 | 1.0 |
| q13 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 |
| q14 | cross_component | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| q15 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q16 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q17 | multi_hop | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| q18 | multi_hop | 0.0 | 0.5 | 0.5 | 0.5 | 0.0 | 0.5 |
| q19 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 0.5 | 0.5 |
| q20 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 0.0 | 1.0 |
| q21 | aggregation | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q22 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q23 | multi_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q24 | unanswerable | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.

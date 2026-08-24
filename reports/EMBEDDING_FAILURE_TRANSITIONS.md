# Embedding failure transitions

Paired development Recall@5 transitions compare MiniLM with `multilingual-e5-base`. Wins and regressions are both included.

## Counts

- challenger only: 34
- both correct: 58
- baseline only: 1

## Challenger-only wins

- `sec-000` — en, factual
- `sec-001` — en, paraphrase
- `sec-002` — en, table
- `sec-003` — en, hard_negative
- `sec-004` — vi, cross_lingual
- `sec-005` — en, factual
- `sec-009` — vi, cross_lingual
- `sec-015` — en, factual
- `sec-017` — en, table
- `sec-019` — vi, cross_lingual
- `sec-028` — en, hard_negative
- `sec-029` — vi, cross_lingual
- `sec-030` — en, factual
- `sec-034` — vi, cross_lingual
- `sec-045` — en, factual
- `sec-054` — vi, cross_lingual
- `sec-058` — en, hard_negative
- `sec-059` — vi, cross_lingual
- `sec-064` — vi, cross_lingual
- `sec-065` — en, factual
- `sec-070` — en, factual
- `sec-071` — en, paraphrase
- `sec-072` — en, table
- `sec-074` — vi, cross_lingual
- `sec-079` — vi, cross_lingual
- `sec-085` — en, factual
- `sec-087` — en, table
- `sec-098` — en, hard_negative
- `sec-099` — vi, cross_lingual
- `sec-100` — en, factual
- `sec-101` — en, paraphrase
- `sec-113` — en, hard_negative
- `sec-117` — en, table
- `sec-119` — vi, cross_lingual

## MiniLM-only wins

- `sec-047` — en, table

## Diagnosis

Challenger-only wins span query types cross_lingual, factual, hard_negative, paraphrase, table and languages en, vi. This supports gains from multilingual semantic mapping and cross-language alignment; factual/table wins also indicate improved entity, year, and row discrimination. Claims remain descriptive because labels are not double-annotated and the language subgroups are small.

# Fusion behavior

RRF adds 1/(60 + rank) from each component when the candidate is among that component’s first 100. A missing component contributes zero. The tables use full component ranks even when their contribution is zero.

## References excluded from the fused top ten

| Group | Configuration | Reaction | Reference | BM25 rank | Dense rank | RRF rank | BM25 contribution | Dense contribution |
|---|---|---|---|---:|---:|---:|---:|---:|
| shared | E | v2 | R01324 | 123 | 10 | 24 | 0.000000 | 0.014286 |
| shared | DE | v2 | R01324 | 123 | 10 | 24 | 0.000000 | 0.014286 |
| shared | A | v3 | R00267 | 568 | 2 | 30 | 0.000000 | 0.016129 |
| shared | A | v4 | R00267 | 568 | 2 | 30 | 0.000000 | 0.016129 |
| shared | Baseline | v7 | R00408 | 36 | 4 | 14 | 0.010417 | 0.015625 |
| shared | D | v7 | R00408 | 36 | 4 | 14 | 0.010417 | 0.015625 |
| shared | E | v7 | R00408 | 36 | 4 | 14 | 0.010417 | 0.015625 |
| shared | DE | v7 | R00408 | 36 | 4 | 14 | 0.010417 | 0.015625 |
| prespecified | Shared baseline | v7 | R00408 | 36 | 4 | 14 | 0.010417 | 0.015625 |
| shared | Baseline | v13 | R00365 | 170 | 6 | 25 | 0.000000 | 0.015152 |
| shared | D | v13 | R00365 | 170 | 6 | 25 | 0.000000 | 0.015152 |
| prespecified | Shared baseline | v13 | R00365 | 170 | 6 | 25 | 0.000000 | 0.015152 |

## The two A failures across fusion pairs

| Configuration | Reaction | BM25 | Dense | RRF | BM25 contribution | Dense contribution |
|---|---|---:|---:|---:|---:|---:|
| Shared baseline | v3 | 9146 | 849 | 404 | 0.000000 | 0.000000 |
| Shared AC | v3 | 4 | 2 | 2 | 0.015625 | 0.016129 |
| Shared ABC | v3 | 1 | 6 | 2 | 0.016393 | 0.015152 |
| Hybrid 1 | v3 | 1 | 2 | 1 | 0.016393 | 0.016129 |
| Hybrid 2 | v3 | 1 | 2 | 1 | 0.016393 | 0.016129 |
| Hybrid 3 | v3 | 2 | 2 | 3 | 0.016129 | 0.016129 |
| Hybrid 4 | v3 | 1 | 2 | 1 | 0.016393 | 0.016129 |
| Hybrid 5 | v3 | 4 | 2 | 2 | 0.015625 | 0.016129 |
| Exploratory 1 | v3 | 4 | 1 | 2 | 0.015625 | 0.016393 |
| Exploratory 2 | v3 | 1 | 2 | 1 | 0.016393 | 0.016129 |
| Shared baseline | v4 | 9146 | 849 | 404 | 0.000000 | 0.000000 |
| Shared AC | v4 | 4 | 2 | 2 | 0.015625 | 0.016129 |
| Shared ABC | v4 | 1 | 6 | 2 | 0.016393 | 0.015152 |
| Hybrid 1 | v4 | 1 | 2 | 1 | 0.016393 | 0.016129 |
| Hybrid 2 | v4 | 1 | 2 | 1 | 0.016393 | 0.016129 |
| Hybrid 3 | v4 | 2 | 2 | 3 | 0.016129 | 0.016129 |
| Hybrid 4 | v4 | 1 | 2 | 1 | 0.016393 | 0.016129 |
| Hybrid 5 | v4 | 4 | 2 | 2 | 0.015625 | 0.016129 |
| Exploratory 1 | v4 | 4 | 1 | 2 | 0.015625 | 0.016393 |
| Exploratory 2 | v4 | 1 | 2 | 1 | 0.016393 | 0.016129 |

## Rank degradation within and outside the top ten

| Group | Configuration | RRF below best component | Median positions lost among degraded references |
|---|---|---:|---:|
| shared | Baseline | 9 | 10 |
| shared | A | 3 | 28 |
| shared | AC | 0 | — |
| shared | D | 9 | 10 |
| shared | E | 8 | 2.5 |
| shared | DE | 8 | 2.5 |
| shared | ACD | 0 | — |
| shared | ACE | 0 | — |
| shared | ACDE | 0 | — |
| prespecified | Shared baseline | 9 | 10 |
| prespecified | Shared AC | 0 | — |
| prespecified | Shared ABC | 3 | 1 |
| prespecified | Hybrid 1 | 0 | — |
| prespecified | Hybrid 2 | 0 | — |
| prespecified | Hybrid 3 | 3 | 1 |
| prespecified | Hybrid 4 | 1 | 1 |
| prespecified | Hybrid 5 | 0 | — |
| exploratory | Exploratory 1 | 2 | 1.0 |
| exploratory | Exploratory 2 | 0 | — |

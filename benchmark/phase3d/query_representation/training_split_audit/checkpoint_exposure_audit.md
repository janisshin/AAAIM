# Phase 3B epoch-1 exposure

The historical run considered 3,497 assigned training reactions across
21 clusters. It excluded 31 reactions with no accepted catalog document
and used all 3,466 remaining reactions as positive training queries. All
21 clusters contributed. The dataset contains 1,567 distinct positive
documents and 10,398 explicit negatives, consisting of 6,932 BM25
and 3,466 seeded random negatives. The epoch-1 training record shows
3,466 examples, 434 updates and zero skipped updates. The epoch
layout contains every example exactly once.

The audit rebuilt the ordered examples including model-visible query
strings, accepted positives, negatives, and negative ranks. Its
dataset SHA-256 matches the historical manifest exactly
(`142c9f0d404531cf2a8c59ddfabdc80a2858dddd4656a1becc1fb5c0ff292a05`).
The selected `best.pt` and completed `epoch_1.pt` both match
`8773b04f09916889b74c956e708044fe2c653fa764fe73c422ecc376ecae81c1`.
The rebuild frames mixed inputs by key and decodes only training
payloads. It uses the historical declared full-file digests as report
metadata, then verifies the independently rebuilt example digest.
[Rebuild record](historical_rebuild.json) [Provenance](provenance.json)

| Proposed development set | Direct query exposure | Distinct accepted IDs | Historical positive IDs | Positive on another query | Historical negative IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 731/732 | 680 | 679 | 575 | 425 |
| Inside 15–25% size band | 866/866 | 282 | 282 | 259 | 194 |
| Smaller and balanced | 280/280 | 97 | 97 | 88 | 74 |
| Two long-query clusters | 1,723/1,726 | 963 | 960 | 697 | 599 |

For the recommended partition, 535 accepted development IDs also
appeared as positives and 407 appeared as negatives on historical
queries in the newly proposed fit clusters. Positive IDs and negative
IDs across different queries can overlap. These counts show that a
fresh cluster-separated run can still share catalog documents across
fit and development even though no development query enters its fit.
Negative overlap refers to the historical negative lists. It does not
predict the exact overlap of a newly regenerated fit-only list.
[Full exposure counts by partition and side](checkpoint_exposure_summary.csv)

The selected checkpoint used the **969 external validation reactions**
to compare epochs 0–3. The historical hierarchy used exact
reaction-micro Recall@1, then exact Recall@10, unseen-target Recall@10,
and the earlier epoch. Phase 3D.7b also used this validation benchmark
to compare Q0–Q3 and recommend Q2. The 969 reactions remain an
established development benchmark for the project. This audit did not
decode their labels or use their retrieval results for the split or the
selection rules. The final independent evaluation remains held out.

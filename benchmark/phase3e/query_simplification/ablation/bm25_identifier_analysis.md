# BM25 identifier analysis

Production BM25 used k1=1.2, b=0.75, and the unchanged 12,312-document index.
Representative tokenizations are CHEBI:10744 → ['chebi:10744'], CHEBI:13357 → ['chebi:13357'], CHEBI:15378 → ['chebi:15378'], CHEBI:5584 → ['chebi:5584'], CHEBI:15377 → ['chebi:15377']. The accession and numeric suffix are a single token.
Of 3083 distinct P1 accession strings, 0 occur as exact indexed tokens.
The document-frequency table records all observed accessions and other indexed tokens affected by removal.

Across 991 queries, 0 had changed indexed query-term frequencies,
0 changed shared-term accumulation order,
0 had any exact score difference, and 0 changed BM25 Top-10 ordering.
The scorer performs identical operations whenever indexed terms, frequencies and iteration order agree.
The score-change table enumerates all queries with changed indexed terms, frequencies or accumulation order.

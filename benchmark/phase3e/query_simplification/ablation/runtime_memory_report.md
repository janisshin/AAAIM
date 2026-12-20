# Runtime and memory

The experiment used CPU float32, eight PyTorch threads, four BLAS threads, single-query encoding and the verified
archived document matrix. A0 component seconds were {'bm25': 21.314715399993474, 'dense': 36.533060900003875, 'rrf': 3.1707864999916637}.
The paired identifier-free pass took {'bm25': 13.802250600008847, 'dense': 21.11482670001078, 'rrf': 3.1698534000170184} seconds by component,
including reuse of 383 identical BM25 and 383 identical dense
queries. Mixed-arm fusion timings were {'A1': 3.46678189999966, 'A2': 3.469748399999844} seconds.
Elapsed time through the ranking freeze was 126.8 s and reporting took
15.4 s. Ranking peak working set was 1.37 GiB.
Report peak working set was 1.76 GiB.
The component totals include full-catalog scoring and ordering. They exclude process startup and independent reporting.

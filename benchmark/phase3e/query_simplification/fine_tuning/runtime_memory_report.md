# Runtime and memory

T3 training epoch time totaled 341.8 s for 10,398 example exposures
(30.4 examples/s). Archived Q2 recorded 200.3 s
(51.9 examples/s). Peak allocated/reserved training VRAM was
2.02/2.19 GiB for T3
and 2.09/2.24 GiB for Q2.

Validation ranking took 124.2 s and May ranking took 3.2 s.
The new document encoding totaled 84.2 s and query encoding totaled 6.4 s.
P0 lexical scoring took 17.6 s, with identical queries reused.
Analysis and publication took 17.2 s. Component timings include actual synchronization.
The same GPU model and CUDA series were used. Concurrent workloads and installed library or driver versions
limit throughput comparisons. Four new checkpoint-specific document matrices were verified against their respective
weight digests and checked for finite unit-norm vectors.

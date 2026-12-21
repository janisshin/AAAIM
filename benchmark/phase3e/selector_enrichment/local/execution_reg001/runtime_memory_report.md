# Runtime and GPU memory

| Model | Session wall time | Load | Median request latency | Input tokens | Output tokens | Peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen | 0.975 h | 9.6 s | 31.0 s | 456,200 | 35,273 | 3660 / 5278 MiB |
| metabollm | 1.174 h | 10.8 s | 37.2 s | 456,200 | 28,480 | 3892 / 5312 MiB |

Summed model-session wall time was 2.149 hours. It includes model loading, generation, synchronization, validation, and immediate ledger persistence. It excludes preflight hashing and tokenization, process transitions and reporting. Request records include initial and peak CUDA allocated/reserved memory. Both models used fresh processes and the frozen RTX 3070 NF4/BF16 greedy profiles. No paid requests were sent.

| method | query | encoder | pooling | execution |
| --- | --- | --- | --- | --- |
| R1 | Q0 original | none | none | historical BM25 k1=1.2 b=0.75 native regex |
| R2 | Q0 original | BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181 | CLS + L2; max512 | CPU float32; original default batch4; actual initial cache-build batch/threads unavailable |
| R3 | Q0 original | BAAI/bge-small-en-v1.5@5e62ea33e012fda8c02802b906664c915ebd1bb1 epoch0 | CLS + L2; max256 | historical CUDA FP16 autocast batch64 |
| R4 | Q0 original | selected epoch1; checkpoint SHA256 8773b04f09916889b74c956e708044fe2c653fa764fe73c422ecc376ecae81c1 | CLS + L2; max256 | historical CUDA FP16 autocast batch64; validation selected epoch1 of 0-3 |
| R5 | Q0/Q0 original | R4 | component scores | RRF k60 depth100; catalog zero-tail; KEGG ascending ties |
| R6 | P1 mapped compounds + complete EC lexical enrichment | none | none | BM25 k1=1.2 b=0.75; accepted runtime |
| R7 | Q2 compact canonical names | same original epoch1 as R4 | CLS + L2; max256 | CPU FP32; document batch64 query batch1; Torch8 BLAS4 threads |
| R8 | P1/Q2 | R7 | component ranks | RRF k60 depth100; score round12; catalog zero-tail; KEGG ascending ties; top10 selection evidence |

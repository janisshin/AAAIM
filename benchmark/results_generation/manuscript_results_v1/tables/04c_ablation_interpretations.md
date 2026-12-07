| comparison | interpretation |
| --- | --- |
| R4 minus R3 | matched initializer/query comparison, one training run, validation-selected epoch |
| R5 minus R1 | historical hybrid using fixed original components |
| R5 minus R4 | historical hybrid using fixed original components |
| R6 minus R1 | query enrichment configuration comparison; execution eras differ |
| R7 minus R4 | query enrichment plus CUDA FP16/batch64 to CPU FP32/query1 change |
| R8 minus R5 | both enriched queries and dense execution differ |
| R8 minus R6 | fixed-component fusion comparison |
| R8 minus R7 | fixed-component fusion comparison |

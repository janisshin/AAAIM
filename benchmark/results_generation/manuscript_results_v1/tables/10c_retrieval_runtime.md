| population | method | seconds | queries | scope | device | peak_allocated_bytes | peak_reserved_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | R1 | 16.67 | 969 | historical rank/query stage; document cache construction excluded or not separately measured | CPU | NA | NA |
| validation | R2 | 333.464 | 969 | historical rank/query stage; document cache construction excluded or not separately measured | cpu | NA | NA |
| validation | R3 | 15.2112844 | 969 | historical rank/query stage; document cache construction excluded or not separately measured | cuda | 382363136 | 461373440 |
| validation | R4 | 15.3431885 | 969 | historical rank/query stage; document cache construction excluded or not separately measured | cuda | 665053696 | 729808896 |
| validation | R5 | NA | 969 | separate historical fusion runtime unavailable | CPU | NA | NA |
| validation | R6 | 21.1149008999 | NA | archived final integration stage; mixed integration workload and separate public dry-run; not a validation-only end-to-end estimate | CPU | NA | NA |
| validation | R7 | 28.7904968001 | NA | archived final integration stage; mixed integration workload and separate public dry-run; not a validation-only end-to-end estimate | CPU | NA | NA |
| validation | R8 | 3.24850519994 | NA | archived final integration stage; mixed integration workload and separate public dry-run; not a validation-only end-to-end estimate | CPU | NA | NA |
| heldout | R1 | 25.7692422 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |
| heldout | R6 | 26.8616833 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |
| heldout | R7 | 69.2710924 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |
| heldout | R2 | 435.6247876 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |
| heldout | R3 | 3.11133259999 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |
| heldout | R4 | 2.98750430001 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |
| heldout | R5 | 4.23266159999 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |
| heldout | R8 | 4.2937641 | 1350 | query/rank stage with cached document matrices; R5/R8 fusion only; excludes catalog embedding construction | CPU float32 | NA | NA |

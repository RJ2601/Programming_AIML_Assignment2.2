# Loop vs vectorised (NumCompute-Stream)

Best of repeated runs (seconds per call), seed 42.

| Operation | n | Loop (s) | Vectorised (s) | Speed-up |
| --- | ---: | ---: | ---: | ---: |
| best_split (gini) | 200 | 0.02813 | 0.00068 | 41.2x |
| best_split (gini) | 500 | 0.06461 | 0.00108 | 59.6x |
| best_split (gini) | 1,000 | 0.08421 | 0.00166 | 50.8x |
| tree predict (depth 8) | 1,000 | 0.00308 | 0.00024 | 13.0x |
| StreamingStats (10 chunks) | 1,000 | 0.00007 | 0.00040 | 0.2x |
| confusion matrix (10 chunks) | 1,000 | 0.00005 | 0.00009 | 0.6x |
| tree predict (depth 8) | 10,000 | 0.03277 | 0.00137 | 24.0x |
| StreamingStats (10 chunks) | 10,000 | 0.00074 | 0.00045 | 1.6x |
| confusion matrix (10 chunks) | 10,000 | 0.00050 | 0.00013 | 4.0x |
| tree predict (depth 8) | 100,000 | 0.38766 | 0.02873 | 13.5x |
| StreamingStats (10 chunks) | 100,000 | 0.00759 | 0.00108 | 7.0x |
| confusion matrix (10 chunks) | 100,000 | 0.00508 | 0.00052 | 9.7x |

Environment: python 3.14.5, numpy 2.5.4, os Windows 11, machine AMD64, processor Intel64 Family 6 Model 170 Stepping 4, GenuineIntel, cpu_count 18

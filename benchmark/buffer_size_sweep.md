# buffer_size sweep

15,216 rows streamed in chunks of 100; pipeline: SimpleImputer -> StandardScaler -> DecisionTreeClassifier(max_depth=5).

| buffer_size | final cum. accuracy | mean chunk accuracy | retrains | total retrain (s) | mean retrain (s) | peak memory (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.765 | 0.765 | 152 | 2.768 | 0.0182 | 4 |
| 250 | 0.770 | 0.771 | 50 | 1.242 | 0.0248 | 25 |
| 500 | 0.791 | 0.791 | 30 | 2.129 | 0.0710 | 43 |
| 1,000 | 0.813 | 0.814 | 15 | 0.960 | 0.0640 | 92 |
| 2,000 | 0.826 | 0.827 | 7 | 0.484 | 0.0691 | 190 |

Environment: python 3.14.5, numpy 2.5.4, os Windows 11, machine AMD64, processor Intel64 Family 6 Model 170 Stepping 4, GenuineIntel, cpu_count 18

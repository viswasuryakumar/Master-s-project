### Table 1 - Same-hosts, later-time test (F1 / episode recall / median msgs to detect / false alarms per 1k)
| Window | Approach | F1 | Episode recall | Median latency (msgs) | False alarms /1k |
|---|---|---|---|---|---|
| 5 | keyword rule (current) | 0.446±0.085 | 0.599±0.098 | 5.600±0.800 | 4.625±0.509 |
| 5 | streaming feature sets | 0.956±0.002 | 1.000±0.000 | 2.200±0.245 | 2.470±0.350 |
| 10 | keyword rule (current) | 0.510±0.085 | 0.649±0.100 | 5.300±0.872 | 19.087±1.448 |
| 10 | streaming feature sets | 0.925±0.004 | 1.000±0.000 | 4.200±0.400 | 4.851±0.522 |
| 20 | keyword rule (current) | 0.532±0.081 | 0.587±0.117 | 10.500±2.490 | 8.695±4.877 |
| 20 | streaming feature sets | 0.849±0.009 | 1.000±0.000 | 6.900±1.356 | 8.986±0.693 |
| 40 | keyword rule (current) | 0.494±0.068 | 0.588±0.101 | 12.500±0.775 | 20.886±6.019 |
| 40 | streaming feature sets | 0.706±0.020 | 1.000±0.000 | 7.700±1.249 | 16.437±0.891 |

### Table 2 - Unseen faulty hosts (F1)
| Window | keyword | all features | without identity | severity only | identity only |
|---|---|---|---|---|---|
| 5 | 0.470±0.025 | 0.953±0.002 | 0.954±0.003 | 0.577±0.028 | 0.000±0.000 |
| 10 | 0.537±0.023 | 0.925±0.003 | 0.925±0.003 | 0.646±0.032 | 0.000±0.000 |
| 20 | 0.553±0.025 | 0.853±0.008 | 0.852±0.008 | 0.626±0.026 | 0.000±0.000 |
| 40 | 0.517±0.020 | 0.694±0.011 | 0.695±0.013 | 0.495±0.038 | 0.000±0.000 |

### Table 3 - Feature-group ablation (F1 on later-time test, retrained without the group)
| Window | all | -identity | -severity | -templates | -numeric |
|---|---|---|---|---|---|
| 5 | 0.956±0.002 | 0.957±0.002 | 0.957±0.001 | 0.742±0.029 | 0.867±0.037 |
| 10 | 0.925±0.004 | 0.924±0.004 | 0.925±0.005 | 0.820±0.033 | 0.842±0.038 |
| 20 | 0.849±0.009 | 0.848±0.006 | 0.847±0.007 | 0.818±0.015 | 0.777±0.036 |
| 40 | 0.706±0.020 | 0.700±0.028 | 0.709±0.022 | 0.678±0.023 | 0.634±0.029 |

### Table 4 - Split protocol (F1 of the same model)
| Window | random split of overlapping windows | chronological split |
|---|---|---|
| 5 | 0.954±0.006 | 0.956±0.002 |
| 10 | 0.930±0.006 | 0.925±0.004 |
| 20 | 0.896±0.005 | 0.849±0.009 |
| 40 | 0.884±0.007 | 0.706±0.020 |
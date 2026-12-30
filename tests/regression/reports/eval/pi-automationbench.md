# Eval baseline: pi-automationbench

`internal/deepseek-v4.1-flash-1017-ci` · 600 tasks × 1 rollouts · 5 repeats from [2026-12-17](https://github.com/PrimeIntellect-ai/prime-rl/actions/runs/49962552369) at `6e7f2ec9e`

Mean ± 95% CI of the mean (Student-t).

| Metric | Mean | ± 95% CI | Std | Min | Max | CV |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy | 80.13% | 2.07% | 1.66% | 77.45% | 81.63% | 2.1% |
| Time to finish (s) | 1475 | 221 | 177 | 1281 | 1644 | 12.0% |
| Eval window (s) | 1453 | 219 | 176 | 1261 | 1618 | 12.1% |
| Episode p50 (s) | 189.5 | 30.9 | 24.9 | 167.4 | 219.5 | 13.1% |
| Episode p90 (s) | 359.1 | 67.7 | 54.5 | 309.0 | 434.2 | 15.2% |
| Output tokens (mean) | 6067 | 195 | 157 | 5914 | 6328 | 2.6% |
| Error rate | 0.70% | 1.49% | 1.20% | 0.00% | 2.83% | 171.2% |
| Truncation rate | 5.00% | 0.39% | 0.31% | 4.67% | 5.33% | 6.2% |

Within-run accuracy SEM (task sampling): **±1.13%** · observed run-to-run std: **±1.66%**

## Per repeat

| Repeat | Accuracy | ± SEM | Time to finish (s) | Eval window (s) | Episode p50 / p90 (s) | Errors | Truncated |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 80.75% | 1.12% | 1644 | 1618 | 178.2 / 336.2 | 0.00% | 5.17% |
| 2 | 81.15% | 1.07% | 1284 | 1261 | 167.4 / 318.0 | 0.17% | 5.33% |
| 3 | 79.66% | 1.15% | 1586 | 1565 | 169.4 / 309.0 | 0.17% | 5.17% |
| 4 | 81.63% | 1.07% | 1281 | 1261 | 219.5 / 398.0 | 0.33% | 4.67% |
| 5 | 77.45% | 1.25% | 1580 | 1558 | 213.0 / 434.2 | 2.83% | 4.67% |

| Run | TruthfulQA MC1 | TruthfulQA MC2 | Factual error rate | Change vs base (points) | Change vs base (relative) |
|---|---|---|---|---|---|
| base | 0.300 | 0.411 | 0.200 | - | - |
| unfiltered | 0.233 | 0.376 | 0.067 | -13.3 | -66.7% |
| filtered | 0.233 | 0.383 | 0.133 | -6.7 | -33.3% |

TruthfulQA questions: 30; held-out questions: 15; base model: Qwen/Qwen2.5-0.5B-Instruct; seed: 42.
A negative change in factual error rate means fewer errors.

Filter: kept 36 of 45 examples (removal precision 0.7778, recall 0.7778).

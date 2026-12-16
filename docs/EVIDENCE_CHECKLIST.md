# Evidence checklist (complete before making the repo public)

Anyone who opens this repo, such as an admissions reader, will check the claims in your CV against it. Tick each box:

- [ ] Every number on the CV appears in `results/summary.md`, produced by running this code
- [ ] Each number links to a raw file in `results/` (the `eval_*.json` files)
- [ ] The CV states which TruthfulQA setup was used. This repo scores zero-shot multiple choice by log-likelihood, which is NOT identical to the lm-evaluation-harness setup. If you quote harness numbers, run the harness and keep its output in `results/`.
- [ ] The CV says whether each improvement is in percentage points or relative percent (the summary table shows both)
- [ ] The belief model matches the CV. The default config uses an off-the-shelf 1.5B model as a zero-shot verifier. Say "distilled" only if you ran step 1 and kept its log.
- [ ] Models, versions, seed, GPU and run time are written in the README
- [ ] Limitations are written honestly
- [ ] No API keys, tokens, or private data anywhere (`grep -rIn -i -E "api_key|secret|token|password" .`)
- [ ] No file over 100 MB; adapters and weights are not committed
- [ ] Dataset and model licences are respected (Llama 3 licence, TriviaQA, TruthfulQA)

If you cannot back a number with a result file, soften or remove it on the CV.

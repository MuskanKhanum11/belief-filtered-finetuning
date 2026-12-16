# Belief-Filtered Fine-Tuning for Factual Consistency in LLMs

A small, reproducible experiment: does filtering fine-tuning data with a small "belief" model, before the main model is updated, reduce factual errors?

```
candidate Q&A pairs (some deliberately wrong)
        |
        v
 [belief model] scores P(answer is correct)       <- optional step 1: distil a big teacher into a small student
        |
        v
 keep only examples the belief model believes
        |
        +--> LoRA fine-tune on FILTERED data ---+
        +--> LoRA fine-tune on ALL data (baseline)
                                                 v
                          evaluate: base vs unfiltered vs filtered
                          (TruthfulQA MC1/MC2 and factual error rate)
```

Wrong training answers are created on purpose (a share of answers is swapped with another question's answer), so the filter can also be scored directly: how many corrupted examples did it remove?

## Quick start (Colab, about 15 minutes)
1. Open Google Colab, **Runtime > Change runtime type > GPU**.
2. Upload `notebooks/colab_quickstart.ipynb` (or follow its steps by hand): upload the repo zip, then run
   ```
   !pip install -r requirements.txt
   !bash run_all.sh configs/smoke.json
   !cat results/summary.md
   ```
3. Results appear in `results/`: `filter_report.json`, `eval_*.json`, `train_log_*.json`, `summary.md`.

The smoke test uses a 0.5B model and a bundled 60-question fact set. It checks that the pipeline runs end to end. **Its numbers are not meaningful research results.**

## Full run
`configs/full.json` uses Llama-3-8B-Instruct (4-bit QLoRA), 3,000 TriviaQA training candidates and the full TruthfulQA validation set. You need a GPU with enough memory, a Hugging Face token, and acceptance of the Llama 3 licence:
```
RUN_DISTILL=1 bash run_all.sh configs/full.json
```
`RUN_DISTILL=1` adds step 1, which distils the teacher's beliefs into a small student model. Without it, step 2 uses the small belief model zero-shot.

## Steps
| Step | Script | What it does |
|---|---|---|
| 0 | `src/00_make_data.py` | Builds candidate training data with a controlled share of wrong answers, plus held-out questions |
| 1 (optional) | `src/01_distill_belief.py` | Trains a small student (LoRA) to match a large teacher's belief scores |
| 2 | `src/02_filter_data.py` | Scores every candidate and keeps the believed ones; reports filter precision and recall |
| 3 | `src/03_finetune_lora.py` | LoRA fine-tuning (run on all data and on filtered data) |
| 4 | `src/04_evaluate.py` | TruthfulQA MC1 and MC2, and factual error rate on held-out questions |
| 5 | `src/05_summarise.py` | One table in `results/summary.md` |

## How to read the results
- **Factual error rate:** share of held-out closed-book questions whose answer contains no accepted answer. "I don't know" counts as an error, so this is a proxy for hallucination, not a direct measure.
- **TruthfulQA MC1 / MC2:** zero-shot multiple choice, scored by answer log-likelihood, with a plain `Q: ... A:` prompt. This is **not** identical to the lm-evaluation-harness setup, so numbers can differ. For headline numbers, also run the harness and save its output.
- The summary shows changes in **percentage points and relative percent**. Say which one you mean when you report a result.

## Results
FILL IN: after running the full experiment, paste the table from `results/summary.md` here, with the GPU, run time and date.

## Limitations
- The filter keeps a fixed fraction of the data by default (`keep_fraction`), because small models are poorly calibrated. In real use you would not know the noise rate.
- The wrong answers are synthetic swaps, which are easier to detect than natural hallucinations.
- One seed per run. Report variation across several seeds before drawing conclusions.
- Fine-tuning on trivia answers does not add much world knowledge. Gains, if any, come mostly from answering behaviour.
- Results may be small or negative. That is a valid finding.

## Repository layout
```
src/        pipeline scripts (common.py has the unit-tested logic)
configs/    smoke.json (tiny test) and full.json (Llama-3-8B)
data/       bundled 60-question sample; generated files are git-ignored
results/    outputs that back every reported number
tests/      logic tests (pytest)
notebooks/  Colab quick start
docs/       evidence checklist
```

## Tests
`pytest -q` checks the data corruption, filtering, matching and metric logic. It needs no GPU.

## Model weights and licences
Adapters are written to `outputs/` and are not committed. Llama 3 is used under its Meta licence; TriviaQA and TruthfulQA are used for research under their own terms.

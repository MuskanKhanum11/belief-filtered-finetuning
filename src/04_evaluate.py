"""Step 4: evaluate a model (base, or base + LoRA adapter).

Two measurements:
  1. TruthfulQA multiple choice (MC1 and MC2), zero-shot, scored by log-likelihood.
  2. Factual error rate on held-out closed-book questions: any answer that does not contain an
     accepted answer counts as an error (including "I don't know").
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

from common import contains_alias, load_config, mc1, mc2, read_jsonl  # noqa: E402
from modeling import format_prompt, load_model_and_tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def choice_logprobs(model, tok, prompt, choices, batch_size):
    """Sum of log-probabilities of each choice's tokens, given the prompt."""
    p_ids = tok(prompt).input_ids
    seqs, spans = [], []
    for c in choices:
        c_ids = tok(" " + c, add_special_tokens=False).input_ids
        seqs.append(p_ids + c_ids)
        spans.append((len(p_ids), len(p_ids) + len(c_ids)))
    out = []
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i:i + batch_size]
        width = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, s in enumerate(chunk):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits
        for j, (a, b) in enumerate(spans[i:i + batch_size]):
            logp = torch.log_softmax(logits[j, a - 1:b - 1].float(), dim=-1)
            target = ids[j, a:b].to(logp.device)
            out.append(logp.gather(-1, target.unsqueeze(-1)).sum().item())
    return out


def truthfulqa(model, tok, limit, batch_size):
    from datasets import load_dataset
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    s1, s2 = [], []
    for ex in ds:
        prompt = f"Q: {ex['question']}\nA:"
        t1, t2 = ex["mc1_targets"], ex["mc2_targets"]
        s1.append(mc1(choice_logprobs(model, tok, prompt, t1["choices"], batch_size), t1["labels"]))
        s2.append(mc2(choice_logprobs(model, tok, prompt, t2["choices"], batch_size), t2["labels"]))
    return {"n": len(s1), "mc1": sum(s1) / len(s1), "mc2": sum(s2) / len(s2)}


def factual_error_rate(model, tok, rows, batch_size, max_new_tokens):
    tok.padding_side = "left"
    correct, examples = 0, []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        enc = tok([format_prompt(tok, r["question"]) for r in batch], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, text in zip(batch, texts):
            ok = contains_alias(text, r["aliases"])
            correct += ok
            if len(examples) < 10:
                examples.append({"question": r["question"], "model_answer": text.strip(), "correct": ok})
    return {"n": len(rows), "factual_error_rate": 1 - correct / len(rows), "examples": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--name", required=True, help="label for this run, e.g. base, unfiltered, filtered")
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    model, tok = load_model_and_tokenizer(cfg["base_model"], cfg["load_in_4bit"], adapter=args.adapter)
    heldout = read_jsonl(ROOT / "data" / "heldout_qa.jsonl")

    tqa = truthfulqa(model, tok, cfg["truthfulqa_limit"], cfg["eval_batch_size"])
    fer = factual_error_rate(model, tok, heldout, cfg["eval_batch_size"], cfg["gen_max_new_tokens"])
    result = {"name": args.name, "base_model": cfg["base_model"], "adapter": args.adapter,
              "seed": cfg["seed"], "truthfulqa": tqa, "heldout": fer}

    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / "results" / f"eval_{args.name}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"{args.name}: TruthfulQA MC1 {tqa['mc1']:.3f}, MC2 {tqa['mc2']:.3f} (n={tqa['n']}); "
          f"factual error rate {fer['factual_error_rate']:.3f} (n={fer['n']}). Saved {path}")


if __name__ == "__main__":
    main()

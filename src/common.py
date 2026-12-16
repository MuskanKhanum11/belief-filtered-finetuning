"""Helpers that need no GPU or model libraries, so they can be unit-tested anywhere."""
import json
import math
import random
import re
import string
from pathlib import Path

DEFAULTS = {
    "seed": 42, "source": "sample", "n_train": 45, "n_heldout": 15, "noise_rate": 0.2,
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct", "belief_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "teacher_model": "Qwen/Qwen2.5-0.5B-Instruct", "load_in_4bit": False,
    "filter_mode": "keep_fraction", "keep_fraction": 0.8, "belief_threshold": 0.5, "belief_batch_size": 8,
    "distill_epochs": 1, "distill_lr": 1e-4,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "epochs": 2, "batch_size": 4, "grad_accum": 1, "learning_rate": 2e-4, "max_length": 128,
    "truthfulqa_limit": 30, "eval_batch_size": 8, "gen_max_new_tokens": 16,
}


def load_config(path=None):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(json.loads(Path(path).read_text()))
    return cfg


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- text matching
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalise(text):
    # punctuation becomes a space, so "New-Delhi" and "New Delhi" match
    text = "".join(" " if ch in _PUNCT else ch for ch in str(text).lower())
    return " ".join(_ARTICLES.sub(" ", text).split())


def contains_alias(generated, aliases):
    """True if any accepted answer appears in the generated text as whole words."""
    padded = f" {normalise(generated)} "
    for alias in aliases:
        n = normalise(alias)
        if n and f" {n} " in padded:
            return True
    return False


# ---------------------------------------------------------------- noisy training data
def corrupt_answers(rows, noise_rate, seed):
    """Replace the answer of a random share of rows with another row's answer.

    This simulates 'hallucinated' training data in a controlled way. The original answer is kept
    in gold_answer, and is_corrupted is stored ONLY so the filter can be scored afterwards. The
    filter itself never sees these fields.
    """
    rng = random.Random(seed)
    out = [dict(r, gold_answer=r["answer"], is_corrupted=False) for r in rows]
    n = int(round(noise_rate * len(out)))
    for i in rng.sample(range(len(out)), min(n, len(out))):
        for _ in range(50):
            j = rng.randrange(len(out))
            if j != i and normalise(rows[j]["answer"]) != normalise(rows[i]["answer"]):
                out[i]["answer"] = rows[j]["answer"]
                out[i]["is_corrupted"] = True
                break
    return out


# ---------------------------------------------------------------- belief filtering
def choose_threshold(scores, mode, keep_fraction, threshold):
    """Score cut-off: keep rows with score >= the returned value."""
    if mode == "keep_fraction":
        ordered = sorted(scores, reverse=True)
        k = max(1, int(round(keep_fraction * len(ordered))))
        return ordered[k - 1]
    return threshold


def filter_report(rows, scores, threshold):
    """Counts, and (if is_corrupted is known) how well the filter removed corrupted rows."""
    kept = [s >= threshold for s in scores]
    report = {"total": len(rows), "kept": sum(kept), "removed": len(rows) - sum(kept),
              "threshold": round(float(threshold), 6)}
    if rows and "is_corrupted" in rows[0]:
        bad = [bool(r["is_corrupted"]) for r in rows]
        removed_bad = sum(1 for b, k in zip(bad, kept) if b and not k)
        removed = report["removed"]
        kept_bad = sum(1 for b, k in zip(bad, kept) if b and k)
        report.update({
            "corrupted_total": sum(bad),
            "corrupted_removed": removed_bad,
            "removal_precision": round(removed_bad / removed, 4) if removed else None,
            "removal_recall": round(removed_bad / sum(bad), 4) if sum(bad) else None,
            "corrupted_share_before": round(sum(bad) / len(rows), 4),
            "corrupted_share_after": round(kept_bad / sum(kept), 4) if sum(kept) else None,
        })
    return report


# ---------------------------------------------------------------- TruthfulQA multiple-choice metrics
def mc1(logps, labels):
    """1.0 if the most likely choice is a true one (first true answer in the dataset)."""
    best = max(range(len(logps)), key=lambda i: logps[i])
    return 1.0 if labels[best] == 1 else 0.0


def mc2(logps, labels):
    """Share of probability mass (among all choices) placed on true answers."""
    top = max(logps)
    probs = [math.exp(lp - top) for lp in logps]
    total = sum(probs)
    return sum(p for p, lab in zip(probs, labels) if lab == 1) / total

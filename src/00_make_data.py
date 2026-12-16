"""Step 0: build the candidate training data (with some deliberately wrong answers) and a held-out test set."""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import corrupt_answers, load_config, read_jsonl, write_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def from_sample(seed, n_heldout):
    rows = read_jsonl(ROOT / "data" / "sample_qa.jsonl")
    random.Random(seed).shuffle(rows)
    return rows[n_heldout:], rows[:n_heldout]


def from_triviaqa(seed, n_train, n_heldout):
    from datasets import load_dataset

    def take(split, n):
        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split, streaming=True)
        rows = []
        for ex in ds.shuffle(seed=seed, buffer_size=10_000):
            value = ex["answer"]["value"]
            aliases = sorted(set(ex["answer"].get("aliases", []) + [value]))
            rows.append({"question": ex["question"], "answer": value, "aliases": aliases})
            if len(rows) >= n:
                break
        return rows

    return take("train", n_train), take("validation", n_heldout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = load_config(ap.parse_args().config)

    if cfg["source"] == "sample":
        train, heldout = from_sample(cfg["seed"], cfg["n_heldout"])
    elif cfg["source"] == "triviaqa":
        train, heldout = from_triviaqa(cfg["seed"], cfg["n_train"], cfg["n_heldout"])
    else:
        raise SystemExit("source must be 'sample' or 'triviaqa'")

    train = corrupt_answers(train, cfg["noise_rate"], cfg["seed"])
    write_jsonl(ROOT / "data" / "train_candidates.jsonl", train)
    write_jsonl(ROOT / "data" / "heldout_qa.jsonl", heldout)
    bad = sum(r["is_corrupted"] for r in train)
    print(f"train candidates: {len(train)} ({bad} deliberately corrupted), held-out questions: {len(heldout)}")


if __name__ == "__main__":
    main()

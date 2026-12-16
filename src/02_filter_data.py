"""Step 2: score every candidate with the belief model and keep only the examples it believes."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import choose_threshold, filter_report, load_config, read_jsonl, write_jsonl  # noqa: E402
from modeling import load_model_and_tokenizer, score_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--adapter", default=None, help="distilled belief adapter from step 1 (optional)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    rows = read_jsonl(ROOT / "data" / "train_candidates.jsonl")
    model, tok = load_model_and_tokenizer(cfg["belief_model"], False, adapter=args.adapter)
    scores = score_pairs(model, tok, [(r["question"], r["answer"]) for r in rows], cfg["belief_batch_size"])

    threshold = choose_threshold(scores, cfg["filter_mode"], cfg["keep_fraction"], cfg["belief_threshold"])
    scored = [dict(r, belief_score=round(s, 6)) for r, s in zip(rows, scores)]
    kept = [r for r, s in zip(scored, scores) if s >= threshold]

    report = filter_report(rows, scores, threshold)
    report.update({"belief_model": cfg["belief_model"], "adapter": args.adapter,
                   "filter_mode": cfg["filter_mode"]})

    write_jsonl(ROOT / "data" / "train_scored.jsonl", scored)
    write_jsonl(ROOT / "data" / "train_filtered.jsonl", kept)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "filter_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

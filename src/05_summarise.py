"""Step 5: merge the evaluation files into one table, results/summary.md."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["base", "unfiltered", "filtered"]


def load_results():
    found = {}
    for p in (ROOT / "results").glob("eval_*.json"):
        r = json.loads(p.read_text())
        found[r["name"]] = r
    names = [n for n in ORDER if n in found] + sorted(n for n in found if n not in ORDER)
    return [found[n] for n in names]


def main():
    results = load_results()
    if not results:
        raise SystemExit("No results/eval_*.json files found. Run step 4 first.")
    base = next((r for r in results if r["name"] == "base"), None)

    lines = ["| Run | TruthfulQA MC1 | TruthfulQA MC2 | Factual error rate | Change vs base (points) | Change vs base (relative) |",
             "|---|---|---|---|---|---|"]
    for r in results:
        t, h = r["truthfulqa"], r["heldout"]
        err = h["factual_error_rate"]
        if base and r["name"] != "base" and base["heldout"]["factual_error_rate"] > 0:
            b = base["heldout"]["factual_error_rate"]
            pts, rel = f"{(err - b) * 100:+.1f}", f"{(err - b) / b * 100:+.1f}%"
        else:
            pts = rel = "-"
        lines.append(f"| {r['name']} | {t['mc1']:.3f} | {t['mc2']:.3f} | {err:.3f} | {pts} | {rel} |")

    notes = [f"\nTruthfulQA questions: {results[0]['truthfulqa']['n']}; held-out questions: {results[0]['heldout']['n']}; "
             f"base model: {results[0]['base_model']}; seed: {results[0]['seed']}.",
             "A negative change in factual error rate means fewer errors."]
    fr = ROOT / "results" / "filter_report.json"
    if fr.exists():
        rep = json.loads(fr.read_text())
        notes.append(f"\nFilter: kept {rep['kept']} of {rep['total']} examples "
                     f"(removal precision {rep.get('removal_precision')}, recall {rep.get('removal_recall')}).")

    text = "\n".join(lines + notes) + "\n"
    (ROOT / "results" / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

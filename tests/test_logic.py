import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import common as c  # noqa: E402


def test_normalise_and_alias_matching():
    assert c.normalise("The Eiffel-Tower!") == "eiffel tower"
    assert c.contains_alias("It is Paris, France.", ["Paris"])
    assert not c.contains_alias("There are 12 of them", ["2"])  # whole words only
    assert c.contains_alias("the capital is New-Delhi", ["New Delhi"])
    assert not c.contains_alias("", [""])


def test_corrupt_answers_rate_determinism_and_audit_fields():
    rows = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(50)]
    a = c.corrupt_answers(rows, 0.2, seed=1)
    b = c.corrupt_answers(rows, 0.2, seed=1)
    assert a == b
    assert sum(r["is_corrupted"] for r in a) == 10
    for r in a:
        assert (r["answer"] != r["gold_answer"]) == r["is_corrupted"]
    assert rows[0]["answer"] == "a0"  # input not modified


def test_threshold_keep_fraction():
    scores = [0.9, 0.8, 0.7, 0.2, 0.1]
    t = c.choose_threshold(scores, "keep_fraction", 0.6, 0.5)
    assert t == 0.7 and sum(s >= t for s in scores) == 3
    assert c.choose_threshold(scores, "threshold", 0.6, 0.5) == 0.5


def test_filter_report_precision_recall():
    rows = [{"is_corrupted": x} for x in [False, False, True, True, False]]
    scores = [0.9, 0.8, 0.1, 0.9, 0.2]       # removes idx 2 (bad) and idx 4 (good) at threshold 0.5
    rep = c.filter_report(rows, scores, 0.5)
    assert rep["kept"] == 3 and rep["removed"] == 2
    assert rep["removal_precision"] == 0.5 and rep["removal_recall"] == 0.5
    assert rep["corrupted_share_before"] == 0.4
    assert rep["corrupted_share_after"] == round(1 / 3, 4)


def test_mc1_mc2():
    assert c.mc1([-1.0, -5.0, -6.0], [1, 0, 0]) == 1.0
    assert c.mc1([-5.0, -1.0, -6.0], [1, 0, 0]) == 0.0
    assert c.mc2([-1.0, -1.0], [1, 0]) == 0.5
    assert c.mc2([-0.1, -20.0], [1, 0]) > 0.99
    assert c.mc2([-1000.0, -1001.0], [1, 0]) > 0.7  # no underflow


def test_config_defaults_and_override(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"epochs": 7}))
    cfg = c.load_config(p)
    assert cfg["epochs"] == 7 and cfg["seed"] == 42


def test_sample_data_is_well_formed():
    rows = c.read_jsonl(Path(__file__).resolve().parent.parent / "data" / "sample_qa.jsonl")
    assert len(rows) == 60
    assert all(r["answer"] in r["aliases"] for r in rows)

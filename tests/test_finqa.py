"""Tests for the FinQA DSL interpreter and scoring.

Run:  python -m pytest tests -q          (unit tests, no network)
      python tests/test_finqa.py --gold-dir <dir with train/dev/test.json>
            -> executes every gold program in the official data and reports agreement
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks import finqa  # noqa: E402

TABLE = [["", "2023", "2022"], ["revenue", "$ 125", "$ 100"], ["net income", "$ 20", "( 5 )"]]


def test_basic_program():
    r = finqa.run_program("subtract(125, 100), divide(#0, 100)")
    assert r["ok"] and abs(r["value"] - 0.25) < 1e-12


def test_constants_and_percent():
    assert finqa.run_program("multiply(const_100, 2.5%)")["value"] == 2.5
    assert finqa.run_program("add(const_m1, 1)")["value"] == 0


def test_table_ops():
    assert finqa.run_program("table_sum(revenue, none)", TABLE)["value"] == 225
    assert finqa.run_program("table_average(revenue, none)", TABLE)["value"] == 112.5
    assert finqa.run_program("table_max(revenue, none)", TABLE)["value"] == 125


def test_greater():
    assert finqa.run_program("greater(3, 2)")["value"] == "yes"
    assert not finqa.run_program("greater(3, 2), add(#0, 1)")["ok"]


def test_rejects_unsafe_or_bad():
    for bad in ["__import__('os').system('x')", "add(1, 2); exit()", "eval(1, 2)", "add(1)",
                "divide(1, 0)", "add(#3, 1)", "exp(10, 1000)", "", "add(1, 2) add(3, 4)",
                "add(abc, 2)", "add(1, 2)" * 400]:
        assert not finqa.run_program(bad)["ok"], bad


def test_extract_program():
    assert finqa.extract_program_text("Program: add(1, 2)\nblah") == "add(1, 2)"
    assert finqa.extract_program_text("```\nProgram: add(1, 2), EOF\n```") == "add(1, 2)"


def test_explain_bundle():
    out = finqa.explain("subtract(125, 100), divide(#0, 100)",
                        "What was the percentage increase in revenue?")
    assert out["answer"] == "25%"
    assert out["calculation"] == "(125 - 100) / 100"
    assert out["execution_status"] == "ok"


def test_scoring():
    ex = {"id": "x", "question": "what percent", "table": [], "gold_program": "divide(1, 4)",
          "gold_exe_ans": "0.25", "gold_answer": "25%", "n_steps": 1, "uses_table_op": False}
    r = finqa.score_prediction(ex, "Program: divide(1, 4)")
    assert r["execution_correct"] and r["answer_exact"] and r["program_exact"]
    r = finqa.score_prediction(ex, "Program: divide(1, 5)")
    assert not r["execution_correct"] and r["category"] == "wrong_value"
    r = finqa.score_prediction(ex, "I think 25%")
    assert r["category"] == "parse_error"


def test_parse_table_text():
    rows = finqa.parse_table_text("| | 2023 | 2022 |\n|---|---|---|\n| revenue | 125 | 100 |")
    assert rows == [["", "2023", "2022"], ["revenue", "125", "100"]]
    assert finqa.parse_table_text("a\t1\t2") == [["a", "1", "2"]]


def check_gold(gold_dir: str) -> int:
    bad_total = 0
    for split in ["train", "dev", "test"]:
        data = json.load(open(os.path.join(gold_dir, f"{split}.json"), encoding="utf-8"))
        fails, mism = [], []
        for ex in data:
            qa = ex["qa"]
            r = finqa.run_program(qa["program"], ex["table"])
            if not r["ok"]:
                fails.append((ex["id"], qa["program"], r["error"]))
            elif not finqa.execution_match(r["value"], str(qa["exe_ans"])):
                mism.append((ex["id"], qa["program"], r["value"], qa["exe_ans"]))
        n = len(data)
        print(f"{split}: {n} gold programs | exec failures {len(fails)} | value mismatches {len(mism)} "
              f"| agreement {(n - len(fails) - len(mism)) / n:.4%}")
        for f in fails[:5]:
            print("   FAIL", f)
        for m in mism[:5]:
            print("   MISMATCH", m)
        bad_total += len(fails) + len(mism)
    return bad_total


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-dir", required=True)
    check_gold(ap.parse_args().gold_dir)

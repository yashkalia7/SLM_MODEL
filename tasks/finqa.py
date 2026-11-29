"""FinQA program-generation task.

The model is trained to emit a FinQA reasoning *program* (the dataset's own
annotation), e.g.::

    Program: subtract(125, 100), divide(#0, 100)

The program is then parsed and executed by the safe interpreter in this module
(no eval/exec of model output, ever). Human-readable reasoning and the
calculation expression are rendered deterministically from the executed steps,
so the explanation shown to users always matches the arithmetic actually
performed.

Pure-Python, dependency-free module: it is shipped to Kaggle, to the Hugging
Face Space and used locally.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

# --------------------------------------------------------------------------
# Program DSL
# --------------------------------------------------------------------------
BINARY_OPS = ("add", "subtract", "multiply", "divide", "exp", "greater")
TABLE_OPS = ("table_max", "table_min", "table_sum", "table_average")
ALL_OPS = BINARY_OPS + TABLE_OPS

MAX_STEPS = 12
MAX_PROGRAM_CHARS = 2000
MAX_ABS_VALUE = 1e18
MAX_EXPONENT = 100

SYSTEM_PROMPT = (
    "You are FinQuery, a financial reasoning assistant. Read the financial report "
    "context and table, then write a FinQA program that computes the answer to the question.\n"
    "Program rules:\n"
    "- Operations: add(a, b), subtract(a, b), multiply(a, b), divide(a, b), exp(a, b), "
    "greater(a, b), table_sum(row, none), table_average(row, none), table_max(row, none), "
    "table_min(row, none).\n"
    "- Arguments are numbers copied from the context or table (for example 5829 or 3.8%), "
    "constants such as const_100 or const_1000, or #n to reuse the result of step n (the first step is #0). "
    "Table operations take the exact row name from the table.\n"
    "- Separate steps with ', '. Reply with exactly one line: Program: <program>"
)


class ProgramError(ValueError):
    """Raised when a program cannot be parsed or executed safely."""


@dataclass
class Step:
    op: str
    args: list


_STEP_RE = re.compile(r"\s*([a-z_]+)\s*\(([^()]*)\)\s*")
_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")


def extract_program_text(generated: str) -> str:
    """Pull the program out of raw model output (first line after 'Program:')."""
    if not isinstance(generated, str):
        return ""
    text = generated.strip()
    m = re.search(r"program\s*:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        text = m.group(1)
    text = text.strip().splitlines()[0] if text.strip() else ""
    text = text.strip().strip("`").strip()
    # FinQA's tokenised program format sometimes ends with EOF
    text = re.sub(r",?\s*EOF\s*$", "", text)
    return text


def parse_program(text: str) -> list:
    if not isinstance(text, str) or not text.strip():
        raise ProgramError("empty program")
    if len(text) > MAX_PROGRAM_CHARS:
        raise ProgramError("program too long")
    text = text.strip().rstrip(",").strip()
    steps, pos = [], 0
    while pos < len(text):
        m = _STEP_RE.match(text, pos)
        if not m:
            raise ProgramError(f"cannot parse program near: {text[pos:pos + 40]!r}")
        op = m.group(1).lower()
        if op not in ALL_OPS:
            raise ProgramError(f"unknown operation '{op}'")
        args = [a.strip() for a in m.group(2).split(",")]
        if op in TABLE_OPS:
            # row names may contain commas; the last arg is always 'none'
            if len(args) >= 2 and args[-1].lower() == "none":
                args = [", ".join(args[:-1]).strip(), "none"]
            elif len(args) == 1:
                args = [args[0], "none"]
        if len(args) != 2:
            raise ProgramError(f"{op} expects 2 arguments, got {len(args)}")
        steps.append(Step(op, args))
        if len(steps) > MAX_STEPS:
            raise ProgramError("too many steps")
        pos = m.end()
        if pos < len(text):
            if text[pos] != ",":
                raise ProgramError(f"expected ',' between steps near: {text[pos:pos + 20]!r}")
            pos += 1
    if not steps:
        raise ProgramError("empty program")
    return steps


def parse_number(token: str) -> float:
    """FinQA-compatible numeric parsing (mirrors the upstream str_to_num)."""
    t = token.strip().lower()
    if t.startswith("const_"):
        c = t[len("const_"):]
        if c == "m1":
            return -1.0
        if c.isdigit():
            return float(c)
        raise ProgramError(f"unknown constant '{token}'")
    t = t.replace(",", "").replace("$", "").strip()
    pct = t.endswith("%")
    if pct:
        t = t[:-1].strip()
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", t):
        raise ProgramError(f"not a number: '{token}'")
    v = float(t)
    return v / 100.0 if pct else v


def _norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _cell_number(cell: str) -> Optional[float]:
    c = str(cell).replace("$", "").strip()
    c = c.split("(")[0].strip()
    try:
        return parse_number(c)
    except ProgramError:
        return None


def _find_row(table: list, name: str) -> list:
    target = _norm_name(name)
    rows = [r for r in (table or []) if r]
    exact = [r for r in rows if _norm_name(r[0]) == target]
    if exact:
        return exact[-1]  # upstream FinQA executor keeps the last matching row
    pref = [r for r in rows if _norm_name(r[0]).startswith(target) or target.startswith(_norm_name(r[0]) or "\0")]
    if len(pref) == 1:
        return pref[0]
    raise ProgramError(f"table row not found: '{name}'")


def _check(v: float) -> float:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v) or abs(v) > MAX_ABS_VALUE):
        raise ProgramError("numeric overflow / invalid result")
    return v


def execute_program(steps: list, table: Optional[list] = None) -> tuple:
    """Execute parsed steps. Returns (final_value, list_of_step_values).

    Only the whitelisted operations above are supported; arguments are parsed as
    literals or references. Nothing is ever passed to eval/exec.
    """
    results: list = []

    def value(arg: str):
        a = arg.strip()
        if a.startswith("#"):
            try:
                idx = int(a[1:])
            except ValueError:
                raise ProgramError(f"bad reference '{a}'")
            if idx < 0 or idx >= len(results):
                raise ProgramError(f"reference '{a}' points to a future or missing step")
            return results[idx]
        return parse_number(a)

    for i, st in enumerate(steps):
        if st.op in TABLE_OPS:
            row = _find_row(table, st.args[0])
            nums = [n for n in (_cell_number(c) for c in row[1:]) if n is not None]
            if not nums:
                raise ProgramError(f"row '{st.args[0]}' has no numeric cells")
            if st.op == "table_max":
                r = max(nums)
            elif st.op == "table_min":
                r = min(nums)
            elif st.op == "table_sum":
                r = sum(nums)
            else:
                r = sum(nums) / len(nums)
            results.append(_check(float(r)))
            continue
        a, b = value(st.args[0]), value(st.args[1])
        if isinstance(a, str) or isinstance(b, str):
            raise ProgramError("cannot do arithmetic on a yes/no result")
        if st.op == "add":
            r = a + b
        elif st.op == "subtract":
            r = a - b
        elif st.op == "multiply":
            r = a * b
        elif st.op == "divide":
            if b == 0:
                raise ProgramError("division by zero")
            r = a / b
        elif st.op == "exp":
            if abs(b) > MAX_EXPONENT:
                raise ProgramError("exponent too large")
            try:
                r = a ** b
            except (OverflowError, ZeroDivisionError):
                raise ProgramError("invalid exponentiation")
            if isinstance(r, complex):
                raise ProgramError("complex result")
        elif st.op == "greater":
            r = "yes" if a > b else "no"
        else:  # pragma: no cover - guarded by parser
            raise ProgramError(f"unsupported op {st.op}")
        results.append(r if isinstance(r, str) else _check(float(r)))
    return results[-1], results


def run_program(text: str, table: Optional[list] = None) -> dict:
    """Parse + execute; never raises. Returns a status dict."""
    try:
        steps = parse_program(text)
    except ProgramError as e:
        return {"ok": False, "stage": "parse", "steps": None, "values": None, "value": None, "error": str(e)}
    try:
        final, values = execute_program(steps, table)
        return {"ok": True, "stage": "done", "steps": steps, "values": values, "value": final, "error": None}
    except ProgramError as e:
        return {"ok": False, "stage": "execute", "steps": steps, "values": None, "value": None, "error": str(e)}


# --------------------------------------------------------------------------
# Rendering: answer, reasoning, calculation
# --------------------------------------------------------------------------
_SYMBOL = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "^"}
_VERB = {"add": "Add", "subtract": "Subtract", "multiply": "Multiply", "divide": "Divide", "exp": "Raise"}


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.5f}".rstrip("0").rstrip(".")


def _arg_display(a: str, values: list) -> str:
    a = a.strip()
    if a.startswith("#"):
        return _fmt(values[int(a[1:])])
    if a.lower().startswith("const_"):
        return _fmt(parse_number(a))
    return a


def is_percent_question(question: str) -> bool:
    return bool(re.search(r"percent|percentage|%|\bpct\b|\bmargin\b|growth rate", question or "", flags=re.IGNORECASE))


def format_answer(value, question: str, steps: Optional[list] = None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if is_percent_question(question):
        scaled = any(
            s.op == "multiply" and any(x.strip().lower() == "const_100" or x.strip() == "100" for x in s.args)
            for s in (steps or [])
        )
        shown = value if scaled else value * 100
        return f"{round(shown, 2):g}%"
    if abs(value) >= 1000:
        return f"{round(value, 2):,.2f}".rstrip("0").rstrip(".")
    return f"{round(value, 4):g}"


def calculation_expression(steps: list) -> str:
    exprs: list = []
    for st in steps:
        def sub(a):
            a = a.strip()
            if a.startswith("#"):
                return exprs[int(a[1:])]
            if a.lower().startswith("const_"):
                return _fmt(parse_number(a))
            return a
        if st.op in TABLE_OPS:
            fn = st.op.replace("table_", "")
            exprs.append(f"{fn}(row '{st.args[0]}')")
        elif st.op == "greater":
            exprs.append(f"({sub(st.args[0])} > {sub(st.args[1])})")
        else:
            exprs.append(f"({sub(st.args[0])} {_SYMBOL[st.op]} {sub(st.args[1])})")
    out = exprs[-1]
    if out.startswith("(") and out.endswith(")"):
        out = out[1:-1]
    return out


def reasoning_text(steps: list, values: list) -> str:
    lines = []
    for i, (st, v) in enumerate(zip(steps, values)):
        a0 = _arg_display(st.args[0], values)
        if st.op in TABLE_OPS:
            fn = {"table_max": "maximum", "table_min": "minimum", "table_sum": "sum", "table_average": "average"}[st.op]
            lines.append(f"Step {i + 1}: take the {fn} of the table row '{st.args[0]}' = {_fmt(v)}.")
            continue
        a1 = _arg_display(st.args[1], values)
        refs = [f"step {int(a.strip()[1:]) + 1}" for a in st.args if a.strip().startswith("#")]
        note = f" (uses the result of {', '.join(refs)})" if refs else ""
        if st.op == "greater":
            lines.append(f"Step {i + 1}: is {a0} greater than {a1}? {v}{note}.")
        else:
            lines.append(f"Step {i + 1}: {a0} {_SYMBOL[st.op]} {a1} = {_fmt(v)}{note}.")
    return "\n".join(lines)


def explain(program_text: str, question: str, table: Optional[list] = None) -> dict:
    """Execute a program and return the user-facing answer bundle."""
    run = run_program(program_text, table)
    if not run["ok"]:
        return {
            "answer": "",
            "reasoning": "",
            "calculation": "",
            "program": program_text,
            "execution_status": f"failed: {run['error']}",
            "value": None,
        }
    return {
        "answer": format_answer(run["value"], question, run["steps"]),
        "reasoning": reasoning_text(run["steps"], run["values"]),
        "calculation": calculation_expression(run["steps"]),
        "program": program_text,
        "execution_status": "ok",
        "value": run["value"],
    }


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------
def table_to_text(table: list) -> str:
    return "\n".join(" | ".join(str(c).strip() for c in row) for row in (table or []))


def parse_table_text(text: str) -> list:
    """Parse user-supplied table text (pipe, tab or comma separated) into rows."""
    rows = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"[|\-:\s+]+", line):  # skip markdown separator rows
            continue
        if "|" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
        elif "\t" in line:
            cells = [c.strip() for c in line.split("\t")]
        else:
            cells = [c.strip() for c in re.split(r",(?=\s*[^\d\s])|,\s{1,}(?=\D)", line)] if "," in line else [line]
        rows.append(cells)
    return rows


def build_user_prompt(context_sentences: list, table: list, question: str) -> str:
    ctx = "\n".join(s.strip() for s in context_sentences if s and s.strip())
    parts = []
    parts.append("Context:\n" + (ctx if ctx else "(none)"))
    parts.append("Table:\n" + (table_to_text(table) if table else "(none)"))
    parts.append("Question: " + question.strip())
    return "\n\n".join(parts)


def fit_prompt(
    pre: list,
    post: list,
    table: list,
    question: str,
    count_tokens: Optional[Callable[[str], int]],
    budget: Optional[int],
    protected_text: Iterable[int] = (),
) -> tuple:
    """Build the prompt, dropping context sentences (never the question) until it
    fits the token budget. `protected_text` holds indices into pre+post that
    must be kept (used only for *training* data, from gold annotations)."""
    sents = list(pre) + list(post)
    keep = list(range(len(sents)))
    rows = list(table or [])
    protected = set(protected_text)

    def render():
        return build_user_prompt([sents[i] for i in keep], rows, question)

    prompt = render()
    if not count_tokens or not budget:
        return prompt, False
    truncated = False
    while count_tokens(prompt) > budget:
        removable = [i for i in keep if i not in protected]
        if removable:
            keep.remove(removable[-1])
        elif len(rows) > 1:
            rows = rows[:-1]
        else:
            # last resort: hard character cut of the context
            prompt = prompt[: max(200, int(len(prompt) * 0.9))]
            truncated = True
            if count_tokens(prompt) <= budget:
                break
            continue
        truncated = True
        prompt = render()
    return prompt, truncated


# --------------------------------------------------------------------------
# Dataset loading (official FinQA release, pinned commit, checksum verified)
# --------------------------------------------------------------------------
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_splits(dataset_cfg: dict, cache_dir: str) -> dict:
    """Load FinQA train/validation/test.

    The `ibm/FinQA` Hub repo is a loading script that downloads the official
    JSON files from github.com/czyssrs/FinQA; script-based datasets are no
    longer executable with current `datasets` releases, so we download the
    exact same files (pinned commit + SHA-256) through `datasets`' download
    manager and build a DatasetDict with the same field mapping.
    """
    os.makedirs(cache_dir, exist_ok=True)
    files = {}
    try:
        from datasets import DownloadConfig, DownloadManager

        dm = DownloadManager(download_config=DownloadConfig(cache_dir=cache_dir))
        files = dm.download({k: v["url"] for k, v in dataset_cfg["files"].items()})
    except Exception as e:  # datasets missing or offline cache issue -> urllib
        print(f"[data] datasets DownloadManager unavailable ({type(e).__name__}); using urllib")
        for split, spec in dataset_cfg["files"].items():
            dest = os.path.join(cache_dir, f"finqa_{split}.json")
            if not os.path.exists(dest):
                urllib.request.urlretrieve(spec["url"], dest)
            files[split] = dest
    out = {}
    for split, spec in dataset_cfg["files"].items():
        path = files[split]
        digest = _sha256(path)
        if spec.get("sha256") and digest != spec["sha256"]:
            raise RuntimeError(f"checksum mismatch for FinQA {split}: {digest}")
        with open(path, encoding="utf-8") as f:
            out[split] = json.load(f)
    return out


def raw_to_hf_record(ex: dict) -> dict:
    """Same field mapping as the ibm/FinQA loading script (+ fields we need)."""
    qa = ex["qa"]
    return {
        "id": ex["id"],
        "pre_text": ex["pre_text"],
        "post_text": ex["post_text"],
        "table": ex["table"],
        "question": qa["question"],
        "answer": qa.get("answer", ""),
        "final_result": str(qa["steps"][-1]["res"]) if qa.get("steps") else "",
        "program": qa["program"],
        "program_re": str(qa.get("program_re", "")),
        "exe_ans": str(qa.get("exe_ans")),
        "gold_inds": dict(qa.get("gold_inds", {})),
    }


def _gold_text_indices(gold_inds: dict) -> list:
    idx = []
    for k in gold_inds or {}:
        m = re.fullmatch(r"text_(\d+)", k)
        if m:
            idx.append(int(m.group(1)))
    return idx


def _gold_value(exe_ans: str):
    s = str(exe_ans).strip().lower()
    if s in ("yes", "no"):
        return s
    try:
        return float(s)
    except ValueError:
        return None


def to_example(rec: dict, split: str, prompt_cfg: dict, count_tokens=None) -> dict:
    budget = prompt_cfg.get("max_prompt_tokens")
    protected = _gold_text_indices(rec["gold_inds"]) if split == "train" else []
    prompt, truncated = fit_prompt(rec["pre_text"], rec["post_text"], rec["table"], rec["question"],
                                   count_tokens, budget, protected)
    return {
        "id": rec["id"],
        "split": split,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "target": "Program: " + rec["program"].strip(),
        "question": rec["question"],
        "table": rec["table"],
        "gold_program": rec["program"].strip(),
        "gold_exe_ans": rec["exe_ans"],
        "gold_answer": rec["answer"],
        "n_steps": len(re.findall(r"[a-z_]+\(", rec["program"])),
        "uses_table_op": any(op in rec["program"] for op in TABLE_OPS),
        "prompt_truncated": truncated,
    }


def few_shot_messages(train_examples: list, n: int) -> list:
    """Deterministic few-shot demos from the TRAIN split (for the base model)."""
    if n <= 0:
        return []
    pool = sorted((e for e in train_examples if not e["uses_table_op"]), key=lambda e: (len(e["prompt"]), e["id"]))
    chosen = []
    for want in (2, 1, 3):  # one 2-step and one 1-step demo first, then fill
        for e in pool:
            if e["n_steps"] == want and e not in chosen:
                chosen.append(e)
                break
        if len(chosen) >= n:
            break
    for e in pool:
        if len(chosen) >= n:
            break
        if e not in chosen:
            chosen.append(e)
    msgs = []
    for e in chosen:
        msgs.append({"role": "user", "content": e["prompt"]})
        msgs.append({"role": "assistant", "content": e["target"]})
    return msgs


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _norm_program(p: str) -> str:
    return re.sub(r"\s+", "", (p or "").lower())


def _parse_gold_answer(ans: str):
    """-> (kind, number, is_pct, decimals) for the human-written gold answer."""
    s = (ans or "").strip().lower()
    if not s:
        return None
    if s in ("yes", "no"):
        return ("bool", s, False, 0)
    is_pct = "%" in s
    m = _NUM_RE.search(s.replace(",", "").replace("$", ""))
    if not m:
        return None
    num_s = m.group(0)
    decimals = len(num_s.split(".")[1]) if "." in num_s else 0
    return ("num", float(num_s), is_pct, decimals)


def answer_exact_match(pred, gold_answer: str) -> Optional[bool]:
    """Pred matches the human-written answer at the gold's own precision
    (allowing the x100 fraction/percentage scaling). None if gold is empty."""
    g = _parse_gold_answer(gold_answer)
    if g is None:
        return None
    if g[0] == "bool":
        return isinstance(pred, str) and pred == g[1]
    if pred is None or isinstance(pred, str):
        return False
    _, gnum, _, dec = g
    for cand in (pred, pred * 100):
        if round(cand, dec) == round(gnum, dec):
            return True
    return False


def numerical_match(pred, gold_exe: str, rel_tol: float = 0.01) -> bool:
    """Within 1% of the gold executed answer (allowing x100 scaling)."""
    g = _gold_value(gold_exe)
    if g is None or pred is None:
        return False
    if isinstance(g, str) or isinstance(pred, str):
        return pred == g
    for cand in (pred, pred * 100, pred / 100):
        if math.isclose(cand, g, rel_tol=rel_tol, abs_tol=1e-4):
            return True
    return False


def execution_match(pred, gold_exe: str) -> bool:
    """FinQA-style execution accuracy: executed value == gold executed value
    (rounded to 5 decimals)."""
    g = _gold_value(gold_exe)
    if g is None or pred is None:
        return False
    if isinstance(g, str) or isinstance(pred, str):
        return pred == g
    return round(pred, 5) == round(g, 5) or math.isclose(pred, g, rel_tol=1e-6, abs_tol=1e-9)


def score_prediction(ex: dict, generated: str) -> dict:
    program = extract_program_text(generated)
    run = run_program(program, ex.get("table"))
    value = run["value"]
    exe = execution_match(value, ex["gold_exe_ans"]) if run["ok"] else False
    num = numerical_match(value, ex["gold_exe_ans"]) if run["ok"] else False
    exact = answer_exact_match(value, ex["gold_answer"]) if run["ok"] else (
        None if _parse_gold_answer(ex["gold_answer"]) is None else False)
    if not program:
        category = "no_program"
    elif not run["ok"]:
        category = "parse_error" if run["stage"] == "parse" else "execution_error"
    elif exe:
        category = "correct"
    elif num:
        category = "approximately_correct"
    else:
        category = "wrong_value"
    return {
        "id": ex["id"],
        "question": ex["question"],
        "generated": generated,
        "program": program,
        "gold_program": ex["gold_program"],
        "program_valid": run["ok"],
        "error": run["error"],
        "value": value,
        "answer": format_answer(value, ex["question"], run["steps"]) if run["ok"] else "",
        "gold_exe_ans": ex["gold_exe_ans"],
        "gold_answer": ex["gold_answer"],
        "execution_correct": exe,
        "numerical_correct": num,
        "answer_exact": exact,
        "program_exact": _norm_program(program) == _norm_program(ex["gold_program"]),
        "n_steps": ex["n_steps"],
        "uses_table_op": ex["uses_table_op"],
        "prompt_truncated": ex.get("prompt_truncated", False),
        "category": category,
    }


def summarize(results: list) -> dict:
    n = len(results)
    if n == 0:
        return {"n": 0}

    def rate(key, subset=None):
        rs = results if subset is None else subset
        vals = [r[key] for r in rs if r[key] is not None]
        return round(sum(bool(v) for v in vals) / len(vals), 4) if vals else None

    exact_vals = [r for r in results if r["answer_exact"] is not None]
    by_steps = {}
    for k in sorted({min(r["n_steps"], 3) for r in results}):
        sub = [r for r in results if min(r["n_steps"], 3) == k]
        by_steps[("3+" if k == 3 else str(k)) + "_steps"] = {"n": len(sub), "execution_accuracy": rate("execution_correct", sub)}
    tab = [r for r in results if r["uses_table_op"]]
    cats = {}
    for r in results:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    return {
        "n": n,
        "execution_accuracy": rate("execution_correct"),
        "numerical_accuracy": rate("numerical_correct"),
        "exact_answer_accuracy": rate("answer_exact"),
        "exact_answer_n": len(exact_vals),
        "program_exact_match": rate("program_exact"),
        "program_valid_rate": rate("program_valid"),
        "by_steps": by_steps,
        "table_op_questions": {"n": len(tab), "execution_accuracy": rate("execution_correct", tab) if tab else None},
        "error_categories": cats,
    }


# --------------------------------------------------------------------------
# Data card helpers
# --------------------------------------------------------------------------
DATASET_CITATION = """@inproceedings{chen2021finqa,
  title={FinQA: A Dataset of Numerical Reasoning over Financial Data},
  author={Chen, Zhiyu and Chen, Wenhu and Smiley, Charese and Shah, Sameena and Borova, Iana and Langdon, Dylan and Moussa, Reema and Beane, Matt and Huang, Ting-Hao and Routledge, Bryan R and Wang, William Yang},
  booktitle={Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  pages={3697--3711},
  year={2021}
}"""


def make_json_safe(obj: Any):
    if isinstance(obj, Step):
        return {"op": obj.op, "args": obj.args}
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj

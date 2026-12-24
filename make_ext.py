"""Puzzles from two public sets, turned into the kit's format.

python make_ext.py --synlogic <folder with easy.parquet and hard.parquet> --riddlebench <parquet file> --out ext

SynLogic (MiniMaxAI/SynLogic, MIT): extra TRAINING types. Only short English puzzles with one short answer are kept: made-up operators,
ciphers and web of lies. The grid games, long lists and answers that need a table are left out.
Every kept answer was confirmed by solving the puzzle again from its text (ext_checks.py).
RiddleBench (ai4bharat/RiddleBench, CC): real exam puzzles, used only as an extra TEST, never for training."""
import argparse, ast, json, operator, os, random, re
from collections import Counter
from itertools import product
from decimal import Decimal, InvalidOperation
import pandas as pd
from evaluate import normalize_answer
from ext_checks import cipher_ok, solve_operators

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod}
CJK = re.compile("[\u3000-\u9fff]")


def value(n):
    """Work out plain arithmetic without running any code from the data set."""
    if isinstance(n, ast.Expression): return value(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)): return -value(n.operand) if isinstance(n.op, ast.USub) else value(n.operand)
    if isinstance(n, ast.Call) and getattr(n.func, "id", "").lower() == "abs" and len(n.args) == 1: return abs(value(n.args[0]))
    if isinstance(n, ast.BinOp):
        a, b = value(n.left), value(n.right)
        if isinstance(n.op, ast.Pow) and abs(a) < 1000 and 0 <= b <= 6: return a ** b
        if type(n.op) in OPS: return OPS[type(n.op)](a, b)
    raise ValueError("not plain arithmetic")


def operators(d):
    q, ans = d["question"], str(d["answer"])
    m = re.search(r"(Define .*?)Please calculate the value of the expression: (.+?)(?: according| using| based| and |, | with|\. Please|$)", q, re.S)
    if not re.fullmatch(r"-?\d{1,5}", ans) or not m: return None
    expr = d["metadata"]["expression"].strip()
    if m.group(2).strip().rstrip(".") != expr: return None
    if not re.search(r"[^\x00-\x7f]", expr): return None  # the made-up operator is not used
    if abs(value(ast.parse(d["metadata"]["simplified_expr"], mode="eval")) - int(ans)) > 1e-9: return None
    rules = m.group(1).strip().replace("，", ", ").replace("；", ";").replace("。", ".").replace("：", ": ")
    return f"{rules}\nWork out {expr}\nAnswer with just the integer.", ans, "integer"


def cipher(d):
    q, m = d["question"], re.fullmatch(r"\[\[([A-Za-z]+|\d+)\]\]", str(d["answer"]))
    if not m or "### Question:" not in q: return None
    ask = re.search(r"Please provide the (encrypted|decrypted) answer", q)
    if not ask: return None
    body = re.sub(r"### Instructions:.*?(?=### Cipher Rule)", "", q[:ask.start()], flags=re.S).strip()
    return f"{body}\n\nGive the {ask.group(1)} text. Answer with just that text, without spaces.", m.group(1), "sequence"


def lies_answers(question):
    """Every set of answers that fits the clues, found by trying all combinations. None if a name can't be matched to a place."""
    body, ask = re.split(r"\n(?=Questions?:|Please answer)|(?=Questions: )", question, maxsplit=1)
    S = [s.strip() for s in re.split(r"\.\s*", body.split("Clues:")[-1].replace("\n", " ")) if s.strip()]
    at = {m[2]: m[1] for s in S if (m := re.fullmatch(r"(\w+) is at the ([\w ]+)", s))}
    who = lambda x: at.get(x[len("the person at the "):], x) if x.startswith("the person at the ") else x
    says, fact = [], []
    for s in S:
        if m := re.fullmatch(r"(.+?) says (.+?) (tells the truth|lies)", s): says.append((who(m[1]), who(m[2]), m[3] != "lies"))
        elif m := re.fullmatch(r"(.+?) (always tells the truth|never lies|tells the truth|is always honest|never tells the truth|always lies|lies)", s):
            fact.append((who(m[1]), m[2] in ("always tells the truth", "never lies", "tells the truth", "is always honest")))
        elif m := re.fullmatch(r"Don't trust anything (.+?) says", s): fact.append((who(m[1]), False))
        elif m := re.fullmatch(r"(?:You )?can trust everything (.+?) says", s, re.I): fact.append((who(m[1]), True))
    Q = [who(x) for x in re.findall(r"Does (.+?) tell the truth\?", ask)]
    P = sorted({x for s in says for x in s[:2]} | {f[0] for f in fact} | set(Q))
    if any(p.startswith("the person") for p in P) or len(P) > 14: return None
    out = set()
    for v in product((False, True), repeat=len(P)):
        T = dict(zip(P, v))
        if all(T[a] == b for a, b in fact) and all(T[a] == (T[b] == c) for a, b, c in says): out.add(", ".join("yes" if T[q] else "no" for q in Q))
    return out


def lies(d):
    q = re.split(r"\n(?:Think|Analyze|Reason|Please think)[^\n]*step", d["question"])[0].strip()
    if "The answer is" in q or not re.fullmatch(r"(yes|no)(, (yes|no))*", d["answer"]): return None
    if len(q) > 2500 or lies_answers(q) != {d["answer"]}: return None  # keep only puzzles whose answer we could confirm
    return f"{q}\nAnswer with yes or no for each question in order, separated by commas.", d["answer"], "sequence"


def synlogic(folder, cap, chars):
    out, why, seen = [], Counter(), set()
    f = pd.concat([pd.read_parquet(f"{folder}/{l}.parquet", columns=["data_source", "extra_info"]) for l in ("easy", "hard")])
    for fam, sources, fn in (("sl_operators", ("operation", "space_reasoning"), operators), ("sl_cipher", ("cipher",), cipher), ("sl_web_of_lies", ("web_of_lies",), lies)):
        rows = []
        for e in f[f.data_source.isin(sources)].extra_info:
            d = json.loads(e["game_data_str"])
            if CJK.search(d["question"].replace("，", "").replace("；", "").replace("。", "").replace("：", "")): why[fam, "not English"] += 1; continue
            try: r = fn(d)
            except (ValueError, SyntaxError, ZeroDivisionError, KeyError, TypeError): r = None
            if not r or not normalize_answer(r[1], r[2]): why[fam, "unsuitable"] += 1; continue
            if len(r[0]) > chars: why[fam, "too long"] += 1; continue
            try: good = {"sl_operators": lambda: solve_operators(r[0]) == int(r[1]), "sl_cipher": lambda: bool(cipher_ok(r[0], r[1]))}.get(fam, lambda: True)()
            except (ValueError, ZeroDivisionError, OverflowError, StopIteration): good = False
            if not good: why[fam, "answer not confirmed"] += 1; continue
            if r[0] in seen: why[fam, "repeat"] += 1; continue
            seen.add(r[0]); rows.append(r)
        random.Random(0).shuffle(rows)
        out += [{"id": f"{fam}-{i:04d}", "family": fam, "difficulty": 0, "answer_type": t, "question": q, "answer": a, "solution": ""} for i, (q, a, t) in enumerate(rows[:cap])]
    return out, why


def riddlebench(path):
    out, seen, why = [], set(), Counter()
    for _, r in pd.read_parquet(path).iterrows():
        q, a = r.question.strip(), str(r.answer).strip()
        if " ".join(q.split()) in seen: why["repeat"] += 1; continue
        seen.add(" ".join(q.split()))
        letter = bool(re.fullmatch(r"[A-Ea-e]", a)) and bool(re.search(r"\b[Aa]\s*[.)]", q))
        if letter: fam = {"blood relations": "blood", "seating task": "seating"}.get(r.type, "coding"); q += "\nAnswer with just the letter of the correct option."; t = "name"
        else:
            try: Decimal(a)
            except InvalidOperation: why["answer not a letter or number"] += 1; continue
            fam = "series"; q = re.sub(r"Please only give the answer in numerical format and only reply with the answer\.\s*", "", q) + "\nAnswer with just the number."; t = "decimal"
        out.append({"id": f"rb-{r.id}", "family": f"rb_{fam}", "split": "exam", "difficulty": 0, "answer_type": t, "question": q, "answer": a, "solution": ""})
    return out, why


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synlogic", required=True); ap.add_argument("--riddlebench", required=True); ap.add_argument("--out", default="ext")
    ap.add_argument("--cap", type=int, default=600); ap.add_argument("--chars", type=int, default=2500)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, (rows, why) in (("synlogic", synlogic(a.synlogic, a.cap, a.chars)), ("exam", riddlebench(a.riddlebench))):
        with open(f"{a.out}/{name}.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(name, len(rows), dict(Counter(r["family"] for r in rows)), "left out:", dict(why))

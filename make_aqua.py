"""Real aptitude questions from AQuA-RAT (deepmind/aqua_rat, Apache-2.0), turned into the kit's format: ext/aptitude.jsonl.

python make_aqua.py --parquet <raw/train parquet> [--n 1200]
AQuA-RAT holds crowd-written explanations, some with a wrong or unexplained option marked. A question is kept only if the marked option is one
plain number that the explanation really reaches: some written sum there gives that number, every written sum there is right, and no other
option is reached. The options are removed, so the model must work the number out and cannot guess a letter."""
import argparse, ast, json, os, random, re
from collections import Counter
import pandas as pd
from make_ext import value

UNIT = r"(%|km/hr|km/h|kmph|kmhr|km|m/s|m|cm|meters?|metres?|days?|hours?|hrs?|minutes?|mins?|min|seconds?|secs?|sec|years?|yrs|kg|litres?|liters?|rupees|men|sq\.?\s?m|sq\.?\s?cm)?"
OPT = re.compile(r"[A-E]\)\s*(Rs\.?|\$|₹)?\s*(-?\d[\d,]*(?:\.\d+)?)\s*" + UNIT + r"\.?", re.I)
SUM = re.compile(r"(?<![\w.)/^%])((?:\(|-)*\d[\d.()+\-*/ ]*[+\-*/][\d.()+\-*/ ]*[\d)])\s*%?\s*=\s*(?:Rs\.?|\$)?\s*(-?\d+(?:\.\d+)?)(?![\d/*^(+]|\s*[/*^(+x×-]|\.\d)")
BAD = re.compile(r"which of the following|following|none of|options?\b|figure|diagram|graph|table|shown|above|approximat|nearest|closest|how many .* and how many|\?.*\?|respectively|must be|could be|can be|cannot|\bratio\b|effect|gain or loss|profit or loss|loss or gain|loss or profit|_{2,}", re.I | re.S)


def number(s):
    m = OPT.fullmatch(s.strip())
    if not m: return None
    t = m.group(2)
    if "," in t and not re.fullmatch(r"-?\d{1,3}(,\d{2,3})*(\.\d+)?", t): return None
    return float(t.replace(",", "")), (m.group(1) or m.group(3) or "").lower().strip(".")


SAID = {"%": r"percent|%", "km/hr": "KMH", "km/h": "KMH", "kmph": "KMH", "kmhr": "KMH", "m/s": r"m/s|metres? per sec|meters? per sec|m/sec"}


def unit_missing(q, unit):
    """A speed or a percentage needs its unit in the question, otherwise two answers would be right."""
    asked = re.split(r"(?<=[.,])\s", q)[-1]
    said = SAID.get(unit, "")
    if said == "KMH": said = r"km/hr|km/h|kmph|kmhr|km per hour|kilometers per hour"
    if said: return not re.search(said, asked, re.I)
    if re.search(r"speed|rate|fast", asked, re.I) and not re.search(r"km|m/s|mph|miles|percent|%|per ", asked, re.I): return True
    if re.search(r"area|length|distance|long|height|time", asked, re.I) and unit == "" and re.search(r"\bcm\b.*\bm\b|\bm\b.*\bkm\b|\bkm\b.*\bm\b|\bm\b.*\bcm\b", q): return True
    return False


def sums(text):
    """(left side worked out, right side written) for each plain sum in the explanation."""
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text).replace("×", "*").replace("÷", "/").replace("–", "-").replace("−", "-").replace("[", "(").replace("]", ")")
    t = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", " * ", t)
    out = []
    for l, r in SUM.findall(t):
        try: out.append((value(ast.parse(re.sub(r"(?<![\d.])0+(?=\d)", "", l).strip(), mode="eval")), float(r), len(r.split(".")[1]) if "." in r else 0))
        except Exception: pass
    return out


def convert(q, options, correct, why):
    q = " ".join(q.split())
    o = [number(x) for x in options]
    i = "ABCDE".find(correct)
    if i < 0 or i >= len(o) or None in o or len({x[0] for x in o}) != len(o): return None, "options are not five different numbers"
    unit, o = o[i][1], [x[0] for x in o]
    if not 60 <= len(q) <= 600 or not q.endswith("?") or not q[0].isupper() or q.isupper() or BAD.search(q) or not q.isascii(): return None, "question unclear without its options"
    if unit_missing(q, unit): return None, "unit not said in the question"
    S, a = sums(why), o[i]
    if not S: return None, "no sum to check"
    if any(abs(l - r) > 0.51 * 10 ** -d for l, r, d in S): return None, "a sum in the explanation is wrong"
    got = {r for _, r, _ in S}
    if a not in got: return None, "explanation does not reach the marked answer"
    if any(x in got for x in o if x != a): return None, "explanation also reaches another option"
    if S[-1][1] != a: return None, "the answer is not the last sum"
    if re.search(rf"(?<![\d.]){re.escape(f'{a:g}')}(?![\d.])", q): return None, "the answer is a number in the question"
    return (q, f"{a:.10f}".rstrip("0").rstrip(".")), "kept"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet", required=True); ap.add_argument("--n", type=int, default=1200); ap.add_argument("--out", default="ext/aptitude.jsonl")
    a = ap.parse_args()
    words = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    exam = {words(json.loads(l)["question"])[:80] for l in open("ext/exam.jsonl")}
    why, seen, rows = Counter(), {}, []
    for r in pd.read_parquet(a.parquet).itertuples():
        x, reason = convert(r.question, list(r.options), r.correct, r.rationale)
        if x:
            k = re.sub(r"\d+(\.\d+)?", "#", words(x[0]))       # one per wording: the set repeats questions with other numbers
            if words(x[0])[:80] in exam: reason = "also in the exam test"
            elif k in seen: reason = "same wording as another"
            else: seen[k] = 1; rows.append(x)
        why[reason] += 1
    print(dict(why.most_common()))
    random.Random(0).shuffle(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for i, (q, t) in enumerate(rows[:a.n]):
            f.write(json.dumps({"id": f"aptitude-{i:04d}", "family": "aptitude", "difficulty": 0, "answer_type": "decimal" if "." in t else "integer",
                                "question": q + ("\nAnswer with just the number." if "." in t else "\nAnswer with just the integer."), "answer": t, "solution": ""}, ensure_ascii=False) + "\n")
    print("written", min(len(rows), a.n), "of", len(rows))

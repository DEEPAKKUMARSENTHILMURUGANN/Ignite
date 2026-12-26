"""Puzzles that already come with a worked solution, so no teacher run is needed: ext/ready_teacher.jsonl.

<python with pandas> make_ready.py --parquet <data/train.parquet of huggingface.co/datasets/udgamlabs/verified-math-solutions>
Udgam Verified Math Solutions (Apache-2.0; problems from GSM8K train, MIT): solutions written by gpt-oss-120b, kept there only if they reach the
known answer. We keep one per problem (the shortest of at least 200 characters), check its last answer again, check every plain sum written in it, and end it with the
kit's ANSWER line. The file has the format of self_data.py's output."""
import argparse, json, random, re
from fractions import Fraction as Fr
from evaluate import extract_answer, normalize_answer
import make_more

NUM = r"\d[\d,]*(?:\.\d+)?"


def sums_ok(t):
    """False if a plain 'a op b (op c) = d' in the text is wrong (rounded results may be off by 0.01)."""
    t = re.sub(r"\\times|\\cdot|×|·", "*", t); t = re.sub(r"÷|\\div", "/", t); t = re.sub(r"[−–]", "-", t); t = re.sub(r"\\[,;!]|\\\$|[$*]{2,}|\u202f|\u00a0", " ", t).replace("$", "")
    for e, d in re.findall(rf"(?<![\w.,+\-*/)=(%}}] )(?<![\w.,+\-*/)=(%}}])({NUM}(?:\s*[+\-*/]\s*{NUM})+)\s*=\s*({NUM})(?![\d%/]|\s*[*/+\-(\\])", t):
        try: v = eval(re.sub(rf"{NUM}", lambda m: f"Fr('{m[0].replace(',', '')}')", e), {"__builtins__": {}, "Fr": Fr})
        except (ZeroDivisionError, SyntaxError, ValueError): return False
        if abs(v - Fr(d.replace(",", ""))) > Fr(1, 100): return False
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet", required=True); a = ap.parse_args()
    import pandas as pd
    D = pd.read_parquet(a.parquet); test = {" ".join(json.loads(l)["question"].split()) for p in ("rg/bench", "ext/exam") for l in open(p + ".jsonl")}; rows, bad, n = [], 0, D.gsm8k_index.nunique()
    for i, d in D.groupby("gsm8k_index"):
        S = []
        for r in d.itertuples():
            s = re.sub(r"\n*\**Final answer:?\**:?[^\n]*\s*$", "", r.solution.strip(), flags=re.I).strip(); s = re.sub(r"\s*[*#]*\s*Final answer:?\s*[*:]*\s*$", "", s, flags=re.I).strip()
            if len(s) < 200 or len(s) > 1400 or "ANSWER" in s: continue
            if not sums_ok(s): bad += 1; continue
            S.append(s)
        t = str(d.answer.iloc[0]).replace(",", ""); q = d.question.iloc[0].strip()
        if not S or not re.fullmatch(r"-?\d+", t) or " ".join(q.split()) in test: continue
        s = min(S, key=len) + f"\n\nANSWER: {t}"; assert normalize_answer(extract_answer(s), "integer") == normalize_answer(t, "integer")
        rows.append({"id": f"ready-gsm-{i:05d}-self0", "family": "gsm", "difficulty": 0, "answer_type": "integer", "question": q + "\nAnswer with just the integer.", "answer": t, "solution": s, "agree": len(d), "asked": 5, "top": True})
    rows = [r for r in rows if r["agree"] > 1]; random.Random(8).shuffle(rows); make_more.save("ext/ready_teacher.jsonl", rows)
    print("problems", n, "kept", len(rows), "solutions left out for a wrong sum", bad, "of", len(D), "mean length", sum(len(r["solution"]) for r in rows) // len(rows))

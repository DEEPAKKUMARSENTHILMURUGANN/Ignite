"""More varied puzzles from public sets, in the format of the kit (questions and answers only; a teacher model writes the solutions).

python make_more.py --parquet <AQuA-RAT raw/train parquet> --out ext/varied.jsonl
BIG-Bench Hard (github.com/suzgunmirac/BIG-Bench-Hard, MIT): 15 logic types. GSM8K train (github.com/openai/grade-school-math, MIT): word problems.
AQuA-RAT (deepmind/aqua_rat, Apache-2.0): aptitude questions beyond the 1,200 in ext/aptitude.jsonl, same checks as make_aqua.py."""
import argparse, json, random, re, subprocess, sys, urllib.request

BBH = "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/%s/bbh/%s.json"
GSM = "https://raw.githubusercontent.com/openai/grade-school-math/%s/grade_school_math/data/train.jsonl"
BBH_AT, GSM_AT = "9ee07bd481feebf959a6b59d61ea57bdcf30964d", "3101c7d5072418e28b9008a6636bde82a006892c"
TASKS = ("boolean_expressions date_understanding logical_deduction_three_objects logical_deduction_five_objects logical_deduction_seven_objects "
         "multistep_arithmetic_two navigate object_counting penguins_in_a_table reasoning_about_colored_objects temporal_sequences "
         "tracking_shuffled_objects_three_objects tracking_shuffled_objects_five_objects tracking_shuffled_objects_seven_objects web_of_lies").split()


def get(url):
    return urllib.request.urlopen(url, timeout=60).read().decode()


def bbh(t):
    for i, e in enumerate(json.loads(get(BBH % (BBH_AT, t)))["examples"]):
        q, a = e["input"].strip(), e["target"].strip()
        if re.fullmatch(r"\([A-R]\)", a): a, kind, ask = a[1], "name", "Answer with just the letter of the right option."
        elif re.fullmatch(r"-?\d+", a): kind, ask = "integer", "Answer with just the integer."
        elif a in ("True", "False", "Yes", "No"): kind, ask = "word", "Answer with just True or False." if a in ("True", "False") else "Answer with just Yes or No."
        else: continue
        yield {"id": f"bb_{t}-{i:04d}", "family": "bb_" + t, "difficulty": 0, "answer_type": kind, "question": q + "\n" + ask, "answer": a, "solution": ""}


def gsm(n):
    R = [json.loads(l) for l in get(GSM % GSM_AT).splitlines()]
    random.Random(0).shuffle(R); k = 0
    for i, r in enumerate(R):
        a = r["answer"].split("####")[1].strip().replace(",", "")
        if k == n or not re.fullmatch(r"-?\d+", a): continue
        k += 1
        yield {"id": f"gsm-{i:04d}", "family": "gsm", "difficulty": 0, "answer_type": "integer", "question": r["question"].strip() + "\nAnswer with just the integer.", "answer": a, "solution": ""}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet", required=True); ap.add_argument("--aqua", type=int, default=1500); ap.add_argument("--gsm", type=int, default=1000)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    norm = lambda q: " ".join(q.split())
    old = {norm(json.loads(l)["question"]) for f in ("ext/aptitude", "ext/exam") for l in open(f + ".jsonl")}
    subprocess.run([sys.executable, "make_aqua.py", "--parquet", a.parquet, "--n", "99999", "--out", a.out + ".aqua"], check=True)
    more = [r for r in map(json.loads, open(a.out + ".aqua")) if norm(r["question"]) not in old][:a.aqua]
    for r in more: r["id"] = r["id"].replace("aptitude-", "aptitude-b")
    rows, seen = [], set(old)
    for r in [r for t in TASKS for r in bbh(t)] + more + list(gsm(a.gsm)):
        if norm(r["question"]) not in seen: seen.add(norm(r["question"])); rows.append(r)
    random.Random(4).shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("varied puzzles", len(rows), "from AQuA", len(more), "types", len({r["family"] for r in rows}))

"""More varied puzzles from public sources meant for training, in the format of the kit (no solutions; a teacher model writes those).

<python with reasoning-gym==0.1.25> make_more.py --rg /tmp/rg.jsonl
python make_more.py --parquet <AQuA-RAT raw/train parquet> --rg-file /tmp/rg.jsonl --out ext/varied.jsonl
Reasoning Gym (github.com/open-thought/reasoning-gym, Apache-2.0): 14 types beyond make_rg.py. GSM8K train (github.com/openai/grade-school-math,
MIT): word problems. AQuA-RAT (deepmind/aqua_rat, Apache-2.0): aptitude questions beyond ext/aptitude.jsonl, same checks as make_aqua.py.
BIG-bench and BIG-Bench Hard are left out on purpose: their files say the data should never be used for training."""
import argparse, json, os, random, re, subprocess, sys, urllib.request

GSM = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl"
TYPES = {"ab": ("sequence", {"length": 7}), "acre": ("word", {}), "course_schedule": ("word", {"min_num_courses": 4, "max_num_courses": 7}), "isomorphic_strings": ("word", {}),
         "letter_jumble": ("name", {"max_words": 4}), "list_functions": ("sequence", {}), "number_filtering": ("sequence", {"max_numbers": 8}), "number_sorting": ("sequence", {"max_numbers": 7}),
         "spiral_matrix": ("sequence", {"max_n": 5}), "mahjong_puzzle": ("word", {"max_num_rounds": 14}), "calendar_arithmetic": ("", {}), "complex_arithmetic": ("sequence", {}),
         "ransom_note": ("word", {}), "arc_1d": ("sequence", {"max_size": 16})}
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def rgym(name, n):
    import reasoning_gym
    kind, opt = TYPES[name]; seen = set()
    for e in reasoning_gym.create_dataset(name, size=6 * n, seed=11, **opt):
        q, a = e["question"].strip(), str(e["answer"]).strip()
        k = kind or ("day" if a in DAYS else "integer" if re.fullmatch(r"-?\d+", a) else "word")
        if len(seen) == n or q in seen or not a or "\n" in a or len(a) > 90 or len(q) > 2000: continue
        seen.add(q)
        yield {"id": f"rv_{name}-{len(seen):04d}", "family": "rv_" + name, "difficulty": 0, "answer_type": k, "question": q, "answer": a, "solution": ""}


def gsm(n):
    R = [json.loads(l) for l in urllib.request.urlopen(GSM, timeout=60).read().decode().splitlines()]
    random.Random(0).shuffle(R); k = 0
    for i, r in enumerate(R):
        a = r["answer"].split("####")[1].strip().replace(",", "")
        if k == n or not re.fullmatch(r"-?\d+", a): continue
        k += 1
        yield {"id": f"gsm-{i:04d}", "family": "gsm", "difficulty": 0, "answer_type": "integer", "question": r["question"].strip() + "\nAnswer with just the integer.", "answer": a, "solution": ""}


def save(p, R):
    with open(p, "w") as f:
        for r in R: f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet"); ap.add_argument("--aqua", type=int, default=1500); ap.add_argument("--gsm", type=int, default=1000)
    ap.add_argument("--rg"); ap.add_argument("--rg-file", default=""); ap.add_argument("--out"); a = ap.parse_args()
    if a.rg: save(a.rg, [r for t in TYPES for r in rgym(t, 160)]); sys.exit()
    norm = lambda q: " ".join(q.split())
    load = lambda p: [json.loads(l) for l in open(p)]
    old = {norm(r["question"]) for f in ("ext/aptitude", "ext/exam") for r in load(f + ".jsonl")}
    subprocess.run([sys.executable, "make_aqua.py", "--parquet", a.parquet, "--n", "99999", "--out", a.out + ".aqua"], check=True)
    more = [r for r in load(a.out + ".aqua") if norm(r["question"]) not in old][:a.aqua]
    for r in more: r["id"] = r["id"].replace("aptitude-", "aptitude-b")
    rows, seen = [], set(old)
    for r in (load(a.rg_file) if os.path.exists(a.rg_file) else []) + more + list(gsm(a.gsm)):
        if norm(r["question"]) not in seen: seen.add(norm(r["question"])); rows.append(r)
    random.Random(4).shuffle(rows); save(a.out, rows)
    print("varied puzzles", len(rows), "from AQuA", len(more), "types", len({r["family"] for r in rows}))

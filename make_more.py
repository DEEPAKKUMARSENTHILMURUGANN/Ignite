"""More varied puzzles from public sources meant for training, in the format of the kit (no solutions; a teacher model writes those).

<python with reasoning-gym==0.1.25> make_more.py --rg /tmp/rg.jsonl
python make_more.py --parquet <AQuA-RAT raw/train parquet> --synlogic <folder with easy.parquet and hard.parquet> --rg-file /tmp/rg.jsonl --out ext/varied.jsonl
Reasoning Gym (github.com/open-thought/reasoning-gym, Apache-2.0): 16 types beyond make_rg.py. SynLogic (MiniMaxAI/SynLogic, MIT): logic grids with
one question each and bracket errors (every bracket answer checked again here). GSM8K train (github.com/openai/grade-school-math,
MIT): word problems. AQuA-RAT (deepmind/aqua_rat, Apache-2.0): aptitude questions beyond ext/aptitude.jsonl, same checks as make_aqua.py.
BIG-bench and BIG-Bench Hard are left out on purpose: their files say the data should never be used for training."""
import argparse, json, math, os, random, re, subprocess, sys, urllib.request

GSM = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl"
TYPES = {"ab": ("sequence", {"length": 7}), "acre": ("word", {}), "course_schedule": ("word", {"min_num_courses": 4, "max_num_courses": 7}), "isomorphic_strings": ("word", {}),
         "letter_jumble": ("name", {"max_words": 4}), "list_functions": ("sequence", {}), "number_filtering": ("sequence", {"max_numbers": 8}), "number_sorting": ("sequence", {"max_numbers": 7}),
         "spiral_matrix": ("sequence", {"max_n": 5}), "mahjong_puzzle": ("word", {"max_num_rounds": 14}), "calendar_arithmetic": ("", {}), "complex_arithmetic": ("sequence", {}),
         "ransom_note": ("word", {}), "arc_1d": ("sequence", {"max_size": 16}), "string_synthesis": ("sequence", {}), "fraction_simplification": ("sequence", {})}
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def rgym(name, n, seed=11):
    import reasoning_gym
    kind, opt = TYPES[name]; seen = set()
    for e in reasoning_gym.create_dataset(name, size=6 * n, seed=seed, **opt):
        q, a = e["question"].strip(), str(e["answer"]).strip()
        if name == "fraction_simplification":
            x, y = map(int, re.findall(r"\d+", q)[:2]); g = math.gcd(x, y)
            q, a = f"Simplify the fraction {x}/{y} to its lowest terms. Answer in the form a/b.", f"{x // g}/{y // g}"
        k = kind or ("day" if a in DAYS else "integer" if re.fullmatch(r"-?\d+", a) else "word")
        if len(seen) == n or q in seen or not a or "\n" in a or len(a) > 90 or len(q) > 2000: continue
        seen.add(q)
        yield {"id": f"rv_{name}-{len(seen):04d}", "family": "rv_" + name, "difficulty": 0, "answer_type": k, "question": q, "answer": a, "solution": ""}


def bracket_error(s):
    """First wrong position, length + 1 if brackets stay open, -1 if all match."""
    st, pair = [], dict(zip(")]}>", "([{<"))
    for i, c in enumerate(s, 1):
        if c in pair.values(): st.append(c)
        elif not st or st.pop() != pair[c]: return i
    return len(s) + 1 if st else -1


def synlogic(folder, zebra, other):
    import pandas as pd
    D = pd.concat([pd.read_parquet(f"{folder}/{f}.parquet") for f in ("easy", "hard")])
    N = dict(sl_zebra=zebra, sl_brackets=other); rng = random.Random(6); rows = list(D.itertuples()); rng.shuffle(rows)
    for r in rows:
        fam = {"zebra_puzzle": "sl_zebra", "dyck_language_errors": "sl_brackets"}.get(r.data_source)
        q = r.prompt[-1]["content"].split("<answer> answer here</answer>.")[-1].strip()
        if not fam or not N[fam] or re.search("[\u3000-\u9fff]", q) or len(q) > 2600: continue
        g = json.loads(r.extra_info["game_data_str"]); a, kind = g["answer"], "name"
        if fam == "sl_zebra":
            a = json.loads(a) if isinstance(a, str) else a; H, R = a["header"], a["rows"]
            if not 3 <= len(R) <= 5 or not 3 <= len(H) - 1 <= 5 or "Determine house" not in q: continue
            row, j = rng.choice(R), rng.randrange(2, len(H)); what = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", H[j]).lower()
            ask, a, kind = rng.choice([(f"In which house does {row[1]} live? Answer with just the house number.", row[0], "integer"), (f"What is the {what} of {row[1]}? Answer with just that value, written as in the lists above.", row[j], "name"),
                                       (f"Who is the person whose {what} is {row[j]}? Answer with just the name.", row[1], "name")])
            q = q[:q.index("Determine house")].strip() + "\n\n" + ask
        else:
            b = g["metadata"]["bracket_string"]; a, kind = str(a), "integer"
            if b not in q or str(bracket_error(b)) != a: continue
            q += "\nAnswer with just the integer."
        N[fam] -= 1
        yield {"id": f"{fam}-{N[fam]:04d}", "family": fam, "difficulty": 0, "answer_type": kind, "question": q, "answer": a, "solution": ""}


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
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet"); ap.add_argument("--synlogic"); ap.add_argument("--aqua", type=int, default=2600); ap.add_argument("--gsm", type=int, default=1000)
    ap.add_argument("--rg"); ap.add_argument("--rg-file", default=""); ap.add_argument("--out"); a = ap.parse_args()
    if a.rg: save(a.rg, [r for t in TYPES for r in rgym(t, 160)]); sys.exit()
    norm = lambda q: " ".join(q.split())
    load = lambda p: [json.loads(l) for l in open(p)]
    old = {norm(r["question"]) for f in ("ext/aptitude", "ext/exam") for r in load(f + ".jsonl")}
    subprocess.run([sys.executable, "make_aqua.py", "--parquet", a.parquet, "--n", "99999", "--out", a.out + ".aqua"], check=True)
    more = [r for r in load(a.out + ".aqua") if norm(r["question"]) not in old][:a.aqua]
    for r in more: r["id"] = r["id"].replace("aptitude-", "aptitude-b")
    rows, seen = [], set(old)
    for r in (load(a.rg_file) if os.path.exists(a.rg_file) else []) + list(synlogic(a.synlogic, 600, 400)) + more + list(gsm(a.gsm)):
        if norm(r["question"]) not in seen: seen.add(norm(r["question"])); rows.append(r)
    random.Random(4).shuffle(rows); save(a.out, rows)
    print("varied puzzles", len(rows), "from AQuA", len(more), "types", len({r["family"] for r in rows}))

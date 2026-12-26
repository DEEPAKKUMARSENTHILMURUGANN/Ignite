"""Extra puzzles for the runs of the other team members: ext/part_A.jsonl and ext/part_B.jsonl, solved by experiments/solve_part.py.

<python with reasoning-gym==0.1.25, pandas> make_parts.py --synlogic <folder with easy.parquet and hard.parquet> --kit <kit folder>
Same sources, licences and filters as make_rg.py and make_more.py, but a new Reasoning Gym seed (500023; nearby seeds give the same puzzles), the rest of GSM8K train and more
SynLogic puzzles. Nothing that is already in the training sets, the test puzzles or the exam test is repeated. The eight Reasoning Gym types
that the teacher model nearly always gets wrong are left out."""
import argparse, glob, json, random, re
from collections import Counter
import make_rg, make_more

WEAK = "binary_alternation caesar_cipher dice self_reference spell_backward string_manipulation string_splitting rotten_oranges".split()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--synlogic", required=True); ap.add_argument("--kit", required=True); a = ap.parse_args()
    norm = lambda q: " ".join(q.split())
    old = {norm(json.loads(l)["question"]) for p in glob.glob("ext/*.jsonl") + glob.glob("rg/*.jsonl") + glob.glob(a.kit + "/data/*.jsonl") if "/part_" not in p for l in open(p)}
    R = [r for t in (*make_rg.TYPES, *make_rg.MORE) if t not in WEAK for r in (make_rg.rows if t in make_rg.TYPES else make_rg.more_rows)(t, 230, 500023)]
    R += [r for t in make_more.TYPES for r in make_more.rgym(t, 350, 500023)]
    R += list(make_more.synlogic(a.synlogic, 1800, 1100)) + list(make_more.gsm(99999))
    rows, seen = [], set(old)
    for r in R:
        if norm(r["question"]) not in seen: seen.add(norm(r["question"])); rows.append({**r, "id": "p-" + r["id"]})
    assert len({r["id"] for r in rows}) == len(rows)
    random.Random(8).shuffle(rows)
    for i, n in enumerate("AB"): make_more.save(f"ext/part_{n}.jsonl", rows[i::2]); print("part", n, len(rows[i::2]), dict(Counter(r["family"] for r in rows[i::2])))

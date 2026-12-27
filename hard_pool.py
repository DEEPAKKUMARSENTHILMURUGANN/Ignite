"""Fresh puzzles of the eight kit types for finding what a trained model still gets wrong (used by experiments/bigger_run.py, HARD_POOL).

python hard_pool.py --kit <starter kit folder> --skip data/train.jsonl bench.jsonl ... --out pool.jsonl
Then the earlier model answers each puzzle twice (solve.py) and `wrong(pool, generations)` keeps those it missed at least once. They join the
training data with their correct worked solution. No puzzle of --skip (training rows, benchmark, exam questions) is in the pool."""
import argparse, json, random
from build_data import gen, load, dump

WEAK = ("blood", "calendar", "coding", "scheduling", "seating")
REST = ("arith", "direction", "series")
norm = lambda q: " ".join(q.split())


def wrong(pool, generations):
    """The pool rows that the model answered wrong at least once, and how many rows it answered at all."""
    from self_data import normalize_answer as N      # the version that survives very long numbers
    from solve import extract_answer
    ok = {}
    P = {r["id"]: r for r in pool}
    for g in generations:
        r = P[g["id"]]
        ok.setdefault(r["id"], []).append(N(extract_answer(g["text"]), r["answer_type"]) == N(r["answer"], r["answer_type"]))
    return [r for r in pool if r["id"] in ok and not all(ok[r["id"]])], len(ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True); ap.add_argument("--skip", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--more", type=int, default=0, help="also new puzzles of difficulty 3 (this many per weak type) and 2 (half as many)")
    ap.add_argument("--most", type=int, default=0, help="keep at most this many puzzles")
    a = ap.parse_args()
    stop = {norm(json.loads(l)["question"]) for p in a.skip for l in open(p)}
    kit, out, rng = load(f"{a.kit}/data/train.jsonl"), [], random.Random(a.seed)
    for fams, k, n4, n5 in ((WEAK, 800, 800, 800), (REST, 300, 300, 300)):
        for f in fams:
            left = [r for r in kit if r["family"] == f and norm(r["question"]) not in stop]
            out += rng.sample(left, min(k, len(left)))
        out += gen(fams, 4, n4, 1989 + a.seed) + gen(fams, 5, n5, 1989 + a.seed)
    if a.more: out += gen(WEAK, 3, a.more, 2989 + a.seed) + gen(WEAK, 2, a.more // 2, 2989 + a.seed)
    seen, rows = set(stop), []
    for r in out:
        if norm(r["question"]) not in seen: seen.add(norm(r["question"])); rows.append(r)
    assert len({r["id"] for r in rows}) == len(rows)
    rng.shuffle(rows); rows = rows[:a.most] if a.most else rows; dump(a.out, rows); print("pool", len(rows))

"""Build the training file and the local benchmark.

python build_data.py --kit <starter kit folder> --out data --holdout blood,coding      # model used for judging
python build_data.py --kit <starter kit folder> --out data_final --holdout ""          # final model, same recipe, all 8 types

Local benchmark (never trained on), scored with the official metric:
  seen    the trained puzzle types, taken from the kit's dev.jsonl
  harder  the trained puzzle types at difficulty 5 (training only goes up to 4)
  unseen  the held-out puzzle types: nothing of them is in any training file

train.jsonl has worked solutions. pool_rg.jsonl has Reasoning Gym puzzles with answers only, for self_data.py."""
import argparse, json, os, random
from collections import Counter
from puzzlegen import core, harder  # noqa: F401


def load(p): return [json.loads(l) for l in open(p)]


def dump(p, rows):
    with open(p, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def gen(fams, d, n, seed):
    out, seen = [], set()
    for f in fams:
        rng, k = random.Random(f"{seed}-{f}-{d}"), 0
        while k < n:
            r = core.make(f, rng, d)
            if r["question"] in seen: continue
            seen.add(r["question"]); k += 1
            out.append({"id": f"gen{seed}-{f}-d{d}-{k:05d}", **r})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", default="blood,coding")
    ap.add_argument("--rg-holdout", default="syllogism,zebra_puzzles,color_cube_rotation,leg_counting", help="Reasoning Gym types kept for testing")
    ap.add_argument("--kit-per-family", type=int, default=1000); ap.add_argument("--harder-per-family", type=int, default=600)
    ap.add_argument("--bench-per-family", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardest-per-family", type=int, default=0, help="also this many difficulty-5 puzzles of blood, direction, scheduling and seating; for the final model only, the benchmark's harder split is difficulty 5")
    ap.add_argument("--weak-kit", type=int, default=0, help="kit puzzles per type for the weak types blood, calendar, coding, scheduling and seating, instead of --kit-per-family")
    a = ap.parse_args()
    held = [f for f in a.holdout.split(",") if f]
    fams = sorted(core.REG)
    assert set(held) <= set(fams), held
    use = [f for f in fams if f not in held]
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    kit, train = load(f"{a.kit}/data/train.jsonl"), []
    for f in use:
        train += rng.sample([r for r in kit if r["family"] == f], max(a.kit_per_family, a.weak_kit if f in ("blood", "calendar", "coding", "scheduling", "seating") else 0))
    train += gen(use, 4, a.harder_per_family, a.seed)
    if a.hardest_per_family: train += gen([f for f in ("blood", "direction", "scheduling", "seating") if f in use], 5, a.hardest_per_family, 500 + a.seed)
    dev, bench = load(f"{a.kit}/data/dev.jsonl"), []
    for f in use: bench += [{**r, "split": "seen"} for r in [r for r in dev if r["family"] == f][:a.bench_per_family]]
    bench += [{**r, "split": "harder"} for r in gen(use, 5, a.bench_per_family, 1000 + a.seed)]
    for f in held: bench += [{**r, "split": "unseen"} for r in [r for r in dev if r["family"] == f][:2 * a.bench_per_family]]
    rgh = {"rg_" + x for x in a.rg_holdout.split(",") if x}
    pool, rgb = load("rg/pool.jsonl"), load("rg/bench.jsonl")
    assert rgh <= {r["family"] for r in pool}, rgh
    pool = [r for r in pool if r["family"] not in rgh]
    for f in sorted(rgh): bench += [{**r, "split": "unseen"} for r in [r for r in rgb if r["family"] == f][:a.bench_per_family]]
    q = {r["question"] for r in train + pool}
    lost = len(bench); bench = [r for r in bench if r["question"] not in q]; lost -= len(bench)
    assert not {r["family"] for r in train + pool} & (set(held) | rgh)
    rng.shuffle(train)
    dump(f"{a.out}/pool_rg.jsonl", pool); dump(f"{a.out}/train.jsonl", train); dump(f"{a.out}/bench.jsonl", bench)
    dump(f"{a.out}/bench_inputs.jsonl", [{"id": r["id"], "question": r["question"]} for r in bench])
    json.dump({"args": vars(a), "train": Counter(f"{r['family']}-d{r['difficulty']}" for r in train),
               "pool_rg": Counter(r["family"] for r in pool), "bench": Counter(f"{r['split']}/{r['family']}" for r in bench), "bench_rows_dropped_as_duplicates": lost},
              open(f"{a.out}/manifest.json", "w"), indent=1)
    print(len(train), "training rows;", len(pool), "Reasoning Gym rows;", len(bench), "benchmark rows; held out:", held + sorted(rgh), "; dropped duplicates:", lost)

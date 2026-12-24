"""Training data for the final model, reusing the self-generated solutions of a finished judge run (saves about 2 hours of GPU time).

python final_data.py --judge <judge output folder> --kit kit --model <base model> --out <work>/data_final

Only the types that were held out while judging still need self-generated solutions: blood relations, coding, the four Reasoning Gym
types and the two extra types close to them. Afterwards `pipeline.py final` finds all its data ready and goes straight to training."""
import argparse, json, os, random, subprocess, sys

HELD = ("blood", "coding")
HELD_RG = ("rg_syllogism", "rg_zebra_puzzles", "rg_color_cube_rotation", "rg_leg_counting", "rg_family_relationships", "rg_caesar_cipher")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True); ap.add_argument("--kit", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--gen-python", default=sys.executable)
    ap.add_argument("--per", type=int, default=833, help="puzzles tried per held-out kit type, as many as the other types had")
    a = ap.parse_args()
    subprocess.run([sys.executable, "build_data.py", "--kit", a.kit, "--out", a.out, "--holdout", "", "--rg-holdout", ""], check=True)
    load = lambda p: [json.loads(l) for l in open(p)]
    train = load(f"{a.out}/train.jsonl")
    need = [r for f in HELD for r in random.Random(1).sample([r for r in train if r["family"] == f], a.per)]
    need += [r for p in ("rg/pool.jsonl", "rg/more.jsonl") for r in load(p) if r["family"] in HELD_RG]
    with open(f"{a.out}/pool_need.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in need)
    subprocess.run([a.gen_python, "self_data.py", "--model", a.model, "--data", f"{a.out}/train.jsonl", "--n", "0",
                    "--extra", f"{a.out}/pool_need.jsonl", "--out", f"{a.out}/self_new.jsonl"], check=True)
    old = open(f"{a.judge}/data_judge/self.jsonl").read()
    with open(f"{a.out}/self.jsonl", "w") as f: f.write(old + open(f"{a.out}/self_new.jsonl").read())
    with open(f"{a.out}/self_more.jsonl", "w") as f: f.write(open(f"{a.judge}/data_judge/self_more.jsonl").read())
    for p in ("train", "self", "self_more"): print(p, sum(1 for _ in open(f"{a.out}/{p}.jsonl")), "rows")

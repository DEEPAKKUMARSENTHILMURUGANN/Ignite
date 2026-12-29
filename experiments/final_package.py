"""Puts the final package together: the weights of the entry and the training data of B, D and E, nothing else. No GPU needed.
Inputs: puzzle-model, training-b-2, training-d and the output of the notebook puzzle test 1 (training E). The output becomes the dataset with the final weights."""
import glob, gzip, hashlib, json, os, shutil, subprocess, sys
CHOICE = "E"          # or "average" (B and D averaged)
WANT = {"E": "2397b591e413e3fe859a4fd3be261a85b09200f607040f14f5c6f72740aeb2c7", "average": "d38eb93a8e954dc78beade236bcefc6ad3eea1ebda1c64eeee2e961b208cc7b1"}[CHOICE]
def sha(p): return hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()
RUN = {}
for p in glob.glob("/kaggle/input/**/submission_bigger/weights/base/model.safetensors", recursive=True):
    n = {"01be04": "B", "1080fe": "D", "2397b5": "E"}.get(sha(p)[:6])
    if n: RUN[n] = p.split("/submission_bigger/")[0]
print("RUNS", RUN, flush=True)
assert set(RUN) == {"B", "D", "E"}, "one of the inputs is missing: training-b-2, training-d, puzzle test 1"
W, OUT = "/submission_bigger/weights", "/kaggle/working/final"
os.makedirs(OUT, exist_ok=True)
if CHOICE == "E": shutil.copytree(RUN["E"] + W, OUT + "/weights", ignore=shutil.ignore_patterns("*.log", "*.jsonl"), dirs_exist_ok=True)
else:
    A = [f for f in glob.glob("/kaggle/input/**/average.py", recursive=True) if "/code/" not in f][0]
    subprocess.run([sys.executable, A, "--models", RUN["B"] + W, RUN["D"] + W, "--out", OUT + "/weights"], check=True)
F = OUT + "/weights/base/model.safetensors"
assert sha(F) == WANT, "the weights are not the tested ones, run this again"
b = open(F, "rb"); head = json.loads(b.read(int.from_bytes(b.read(8), "little"))); N = 0
for k, v in head.items():
    if k == "__metadata__": continue
    n = 1
    for d in v["shape"]: n *= d
    N += n
for n, r in RUN.items():
    os.makedirs(f"{OUT}/training_data/{n}", exist_ok=True)
    for f in ("gold", "teacher"):
        rows = open(f"{r}/data/{f}.jsonl", "rb").read()
        open(f"{OUT}/training_data/{n}/{f}.jsonl.gz", "wb").write(gzip.compress(rows, 9, mtime=0)); print("DATA", n, f, rows.count(b"\n"), "rows", flush=True)
open(OUT + "/README.md", "w").write(f"""# Small Brain, Big Reasoning: final weights and training data

The text part of Qwen/Qwen3.5-2B (Apache-2.0), fine-tuned on logic and aptitude puzzles and fully merged. The weights keep the licence Apache-2.0.
Changes to the original: vision part removed; fine-tuned with LoRA; adapter merged.

- Parameters: {N:,}
- SHA-256 of weights/base/model.safetensors: `{WANT}`
- Use: `python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/`
- training_data/: the puzzles and solutions that models B, D and E were trained on. Sources and licences are listed in the README of the code.
""")
for r, _, f in sorted(os.walk(OUT)):
    for x in sorted(f): print("FILE", sha(r + "/" + x), os.path.getsize(r + "/" + x), os.path.join(r, x))
print("PARAMETERS", N, "FINAL PACKAGE READY", CHOICE, flush=True)
try:          # the score of E with all 12 votes, from the saved answers of the notebook puzzle test 2
    GEN_ = [p for p in glob.glob("/kaggle/input/**/test_E_12/generations.jsonl", recursive=True)][0]
    K = [os.path.dirname(f) for f in glob.glob("/kaggle/input/**/solve.py", recursive=True) if "/code/" not in f and os.path.exists(os.path.dirname(f) + "/ext/fresh.jsonl")][0]
    shutil.copytree(K, "/tmp/code", dirs_exist_ok=True); os.chdir("/tmp/code"); sys.path.insert(0, "/tmp/code")
    subprocess.run([sys.executable, "build_data.py", "--kit", "/tmp/code/kit", "--out", "/tmp/bench_data"], check=True, stdout=subprocess.DEVNULL)
    import random
    from solve import extract_answer, vote
    from evaluate import score
    load = lambda p: [json.loads(l) for l in open(p)]
    X = load("ext/exam.jsonl")
    EXAM = [r for f in ("blood", "coding", "seating", "series") for r in random.Random(0).sample([r for r in X if r["family"] == "rb_" + f], 120)]
    g = {}
    for r in load(GEN_): g.setdefault(r["id"], []).append(r)
    for k in (4, 8, 12):
        p = {i: vote([extract_answer(x["text"]) for x in v[:k]], [1.0] * len(v[:k])) for i, v in g.items()}
        for part, Q in (("bench", load("/tmp/bench_data/bench.jsonl")), ("fresh", load("ext/fresh.jsonl")), ("exam", EXAM)):
            s, a, f = score(p, Q); print("RESULT E | votes", k, "|", part, round(s, 4), {x: round(y, 4) for x, y in a.items()}, {x: {c: round(d[0] / d[1], 3) for c, d in y.items()} for x, y in f.items()} if k == 12 else "", flush=True)
except Exception as e: print("12-vote score not worked out:", repr(e)[:300], flush=True)
print("ALL DONE", flush=True)

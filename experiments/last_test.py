"""The last test: every model answers the same 1,986 puzzles: the 1,186 test puzzles, 320 of 8 types no model trained on (ext/fresh.jsonl), and 480 exam puzzles.
That is about the size of the hidden test, so the first model's run with 24 votes is also the time check (rule: 120 minutes).
Inputs: the puzzle-model dataset and the outputs of the runs whose models are compared (any folder submission_*/weights).
CHECK = ["name", ...]: models that also check their own solutions (solve.py --check 1); each is scored with and without the checks.
Set MODELS = [("name", "part of the path of its weights, or two parts joined by + for their average", votes, "all", "fresh" or "probe"), ...] and TIPS = [text, ...] in the cell before this line:
import glob; exec(open(glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True)[0]).read())
The last model trained on blood relations, coding, cube rotation and the like, so its "unseen" number on the 1,186 is not a score on new types; "fresh" is."""
import glob, json, math, os, random, runpy, shutil, subprocess, sys, time
from collections import Counter
T0 = time.time()
os.chdir("/kaggle/working")
MK = [f for f in sorted(glob.glob("/kaggle/input/**/make_notebook.py", recursive=True), key=lambda f: "/code/" in f) if os.path.exists(os.path.dirname(f) + "/ext/fresh.jsonl")][0]
runpy.run_path(MK)
cells = [c["source"] for c in json.load(open("run_on_kaggle.ipynb"))["cells"] if c["cell_type"] == "code"]
cells[0] = "MODE = 'bigger'"
[exec(c, globals()) for c in cells[:-1]]
C = "/tmp/puzzle_code"; shutil.copytree(os.path.dirname(MK), C, dirs_exist_ok=True); os.chdir(C); sys.path.insert(0, C)
from solve import SYSTEM, check_votes, vote, extract_answer, param_count
from evaluate import score
load = lambda p: [json.loads(l) for l in open(p)]
os.makedirs(WORK, exist_ok=True)
subprocess.run([sys.executable, "build_data.py", "--kit", C + "/kit", "--out", WORK + "/bench_data"], check=True)
BENCH, NEW, X = load(WORK + "/bench_data/bench.jsonl"), load("ext/fresh.jsonl"), load("ext/exam.jsonl")
EXAM = [r for f in ("blood", "coding", "seating", "series") for r in random.Random(0).sample([r for r in X if r["family"] == "rb_" + f], 120)]     # the same 480 as in version 14
PROBE = load("ext/probe.jsonl")          # 20 puzzles of each kind in ext/steps.jsonl, never trained on
SETS = {"all": BENCH + NEW + EXAM, "fresh": NEW, "probe": PROBE}
for n, x in SETS.items(): open(f"{WORK}/{n}.jsonl", "w").writelines(json.dumps({k: r[k] for k in ("id", "question")}, ensure_ascii=False) + "\n" for r in x)
print("puzzles", len(BENCH), len(NEW), len(EXAM), flush=True)


def test(name, weights, votes, which, script="solve.py"):
    O = f"{WORK}/test_{name}".replace(" ", "_"); t = time.time()
    try: subprocess.run([GEN, script, "--input", f"{WORK}/{which}.jsonl", "--output-dir", O, "--weights-dir", weights, "--samples", str(votes), "--engine", "vllm", "--check", str(int(name in globals().get("CHECK", [])))], check=True, timeout=7200)
    except Exception as e: print("TEST FAILED", name, repr(e)[:300], flush=True); os.system("pkill -9 -f [s]olve.py; pkill -9 -f VLL[M]; sleep 8"); return
    print("TIME", name, round((time.time() - t) / 60, 1), "minutes for", len(SETS[which]), "puzzles, at most", votes, "votes", flush=True)
    g = {}
    for r in load(O + "/generations.jsonl"): g.setdefault(r["id"], []).append(r)
    yes = {(r["id"], r["sample"]) for v in g.values() for r in v if "yes" in r}; g = {i: [x for x in v if "checks" not in x] for i, v in g.items()}
    done = max(map(len, g.values()))
    for w in (0.5, 1, 2) if yes else ():          # w: how much the model's own yes/no counts
        p = {i: vote([extract_answer(x["text"]) for x in v], check_votes(v, w)) for i, v in g.items()}
        for part, Q in (("bench", BENCH), ("fresh", NEW), ("exam", EXAM), ("probe", PROBE)):
            if Q[0]["id"] in g: s, a, f = score(p, Q); print("RESULT", name, "| votes", done, "self-check", w, "|", part, round(s, 4), {x: round(y, 4) for x, y in a.items()}, flush=True)
    if yes:
        A = {r["id"]: r for r in BENCH + NEW + EXAM + PROBE}; from evaluate import normalize_answer as N; hit = Counter()
        for i, v in g.items():
            for x in v:
                if "yes" in x: ok = N(extract_answer(x["text"]), A[i]["answer_type"]) == N(A[i]["answer"], A[i]["answer_type"]); hit["right" if ok else "wrong", "yes" if x["yes"] > .5 else "no"] += 1
        print("SELF-CHECK", name, dict(hit), flush=True)
    for k, c in [(k, c) for k in (1, 4, 8, 16, 24) if k <= done for c in ((0,) if k == 1 else (0, 5, 15))]:      # c: weight of an answer = exp(c x mean log-probability of its tokens)
        p = {i: vote([extract_answer(x["text"]) for x in v[:k]], [math.exp(c * x.get("logprob", 0)) for x in v[:k]]) for i, v in g.items()}
        for part, Q in (("bench", BENCH), ("fresh", NEW), ("exam", EXAM), ("probe", PROBE)):
            if Q[0]["id"] not in g: continue
            s, a, f = score(p, Q)
            print("RESULT", name, "| votes", k, "sure", c, "|", part, round(s, 4), {x: round(y, 4) for x, y in a.items()}, {x: {c: round(d[0] / d[1], 3) for c, d in y.items()} for x, y in f.items()} if k == done and not c else "", "blank", sum(not p[r["id"]] for r in Q), flush=True)


for name, path, votes, which in MODELS:
    if path == "untrained":
        w = "/tmp/q35text"
        S = snapshot_download("Qwen/Qwen3.5-2B", local_dir="/tmp/q35", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        subprocess.run([GEN, "-c", "import torch\nfrom transformers import AutoModelForCausalLM as A, AutoTokenizer as T\nA.from_pretrained('/tmp/q35', dtype=torch.float16).save_pretrained('/tmp/q35text'); T.from_pretrained('/tmp/q35').save_pretrained('/tmp/q35text')"], check=True)
    else:
        ALL = [p for p in glob.glob("/kaggle/input/**/weights", recursive=True) if os.path.isdir(p + "/base")]
        if "+" in path:                              # "part of path a+part of path b": test the average of the two models
            two = [[p for p in ALL if x in p] for x in path.split("+")]; w = []
            if all(len(x) == 1 for x in two): w = [f"/tmp/avg_{name}".replace(" ", "_")]; subprocess.run([GEN, "average.py", "--models", *[x[0] for x in two], "--out", w[0]], check=True)
        else: w = sorted(p for p in ALL if path in p)
        print("MODEL", name, w, flush=True)
        if len(w) != 1: print("TEST FAILED", name, "needs exactly one folder", flush=True); continue
        w = w[0]
    print("PARAMS", name, param_count(w if path == "untrained" else w + "/base"), flush=True)
    test(name, w, votes, which)
for i, tips in enumerate(globals().get("TIPS", [])):      # the same tips for every puzzle, tried on the first model
    s = open("solve.py").read()
    new = s.replace('SYSTEM = ("', 'SYSTEM = (' + json.dumps(tips + " ") + ' "', 1); assert new != s
    open("solve_tips.py", "w").write(new)
    w = [p for p in glob.glob("/kaggle/input/**/weights", recursive=True) if MODELS[0][1] in p and os.path.isdir(p + "/base")][0]
    test(f"{MODELS[0][0]} tips{i}", w, 4, "all", "solve_tips.py")
print("RUN FINISHED", round(time.time() - T0))

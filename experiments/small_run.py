"""Small extra training (called E): goes on from B and D averaged with 3,000 new puzzles of the eight kit types (375 each, difficulty 1 to 5, answers checked
by check_data.py) and about 3,000 old solutions of the other types, so that those are not forgotten. Then the usual test, 4 votes. None of the test puzzles is trained on.
Inputs: puzzle-model (version 12), training-b-2 and training-d. This file can be pasted as the whole cell."""
import glob, hashlib, os, shutil, textwrap
FINAL, DRY_RUN, SEED, STOP_MINUTES, LR, CONTINUE = True, False, 7, 75, 5e-5, True
CODE_ = [os.path.dirname(os.path.dirname(f)) for f in glob.glob("/kaggle/input/**/experiments/resume_run.py", recursive=True) if "/code/" not in f]
P = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if glob.glob(p + "/base/model.safetensors")]
SHA = {hashlib.file_digest(open(p + "/base/model.safetensors", "rb"), "sha256").hexdigest()[:6]: p for p in P}
print("INPUTS", CODE_, SHA, flush=True)
assert len(CODE_) == 1, "update puzzle-model to version 12"
PAIR = [SHA["01be04"], SHA["1080fe"]]          # stops here if B or D is missing
FROM = os.path.dirname(os.path.dirname(PAIR[1])) + "/data"
SRC = open(CODE_[0] + "/experiments/bigger_run.py").read()
part = lambda a, b: SRC[SRC.index(a):SRC.index(b)]
exec(SRC[:SRC.index('py("build_data.py", "--kit", KIT, "--out", D')])          # packages, base model, folders, benchmark
exec(part("load = lambda", "HELD = "))          # load, norm, guarded, FRESH
exec(part("stop = {", "os.makedirs(WORK + \"/teacher\""))
subprocess.run([GEN, "average.py", "--models", *PAIR, "--out", "/tmp/start/weights"], check=True)
V, CK = ["/tmp/start/weights"], []
os.makedirs(D, exist_ok=True)
OLD_G, OLD_T = load(FROM + "/gold.jsonl"), load(FROM + "/teacher.jsonl")
from build_data import gen as new_puzzles
from clearer import clearer
# all 6,000 candidates below were solved again beforehand (check_data.py and experiments/resolve_kit.py): no wrong answer; in these a second simple rule also fits, so they are left out
UNCLEAR = ["gen7789-coding-d2-00066", "gen7789-coding-d4-00090", "gen7789-coding-d4-00133", "gen7789-coding-d5-00078", "gen7789-series-d1-00019", "gen7789-series-d1-00074", "gen7789-series-d1-00119", "gen7789-series-d2-00137", "gen7789-series-d3-00128", "gen7789-series-d4-00022", "gen7789-series-d4-00039", "gen7789-series-d5-00117"]
fams, taken, G, c = sorted({r["family"] for r in OLD_G}), stop | {norm(r["question"]) for r in OLD_G + OLD_T}, [], Counter()
CAND = [r for d in (1, 2, 3, 4, 5) for r in new_puzzles(fams, d, 150, 7789)]
assert hashlib.sha256("\n".join(r["id"] + r["question"] + r["answer"] + r["solution"] for r in CAND).encode()).hexdigest()[:16] == "9f96f066222049d6", "these are not the puzzles that were checked"
for r in CAND:
        q, d = norm(r["question"]), r["difficulty"]
        if q not in taken and r["id"] not in UNCLEAR and c[r["family"], d] < 75: taken.add(q); c[r["family"], d] += 1; G.append(r)
open(D + "/new.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in G)
py("check_data.py", D + "/new.jsonl")          # solves every new puzzle again from its text; stops here if one answer is wrong
G = [{**r, "solution": clearer(r)[0]} for r in G]
rr, by, T = random.Random(7), {}, []
rr.shuffle(OLD_T)
for r in OLD_T:
    if norm(r["question"]) not in stop and r["family"] not in FRESH: by.setdefault(r["family"], []).append(r)
for i in range(400):          # one of each type in turn
    for f in sorted(by):
        if i < len(by[f]) and len(T) < 3000: T.append(by[f][i])
assert not {norm(r["question"]) for r in G + T} & stop and not {r["family"] for r in G + T} & FRESH
print("SMALL new puzzles", len(G), dict(Counter(r["family"] for r in G)), "old solutions", len(T), "types", len({r["family"] for r in G + T}), flush=True)
assert len(G) >= 2800 and len(T) == 3000
for f, x in (("gold", G), ("teacher", T)): open(f"{D}/{f}.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in x)
exec("try:\n" + part("    NG, NT = len(G)", 'print("RUN FINISHED")'))
E = WORK + "/submission_bigger/weights"
assert os.path.exists(E + "/base/model.safetensors"), "the training did not finish, see the message above"
os.system("pkill -9 -f VLL[M]")
LT = open(CODE_[0] + "/experiments/last_test.py").read(); MK = CODE_[0] + "/make_notebook.py"; import math
exec(LT[LT.index('C = "/tmp/puzzle_code"'):LT.index("for name, path, votes, which in MODELS")])          # the usual test puzzles and test()
FIX = [('        self.llm = LLM(model=path, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.88, seed=seed)\n', '        for i, seqs in enumerate((256, 128, 64)):          # fewer puzzles at once if the GPU has less free memory than expected\n            try: self.llm = LLM(model=path, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.88, max_num_seqs=seqs, seed=seed); return\n            except Exception as e:\n                if i == 2: raise\n                print("vLLM did not start with", seqs, "puzzles at once:", repr(e)[:200], flush=True); time.sleep(10)\n'), ('        left = limit * 60 - (time.time() - t_start)\n', '        left = limit * 60 - (time.time() - t_start)\n        if done: n = max(1, min(n, int(left / (last * 1.15 + 1e-9))))          # a smaller last round if a full one does not fit\n'), ('    ap.add_argument("--per-round", type=int, default=3); ap.add_argument("--temperature", type=float, default=0.6)\n', '    ap.add_argument("--per-round", type=int, default=3); ap.add_argument("--temperature", type=float, default=1.0)\n'), ('            env["CUDA_VISIBLE_DEVICES"] = str(k % n_gpu)\n', '            env["CUDA_VISIBLE_DEVICES"] = [x.strip() for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",")][k % n_gpu] if os.environ.get("CUDA_VISIBLE_DEVICES") else str(k % n_gpu)          # keeps a choice of GPU made outside\n')]          # the corrected solve.py: right GPU, fewer puzzles at once when memory is short, temperature 1.0
s = open("solve.py").read()
for old, new in FIX:
    assert s.count(old) == 1; s = s.replace(old, new)
open("solve_final.py", "w").write(s)
test("E", E, 4, "all", "solve_final.py")
print("SMALL TRAINING FINISHED", round((time.time() - START) / 60), "minutes", flush=True)

"""Training 6 (called D): training 3's (B's) data again, from the untrained Qwen3.5-2B and with another random seed, plus the 19 kinds with written-out steps.
Why: B, with the widest mix (190 types), was the first model that beat the untrained one on types it never saw (0.47 against 0.40). A second wide model can be averaged with B (average.py).
Inputs: puzzle-model (version 12) and training-b-2 (B's output, for its data). This file can be pasted as the whole cell."""
import glob, os, shutil, textwrap
FINAL, DRY_RUN, SEED, STOP_MINUTES = True, False, 2, 480
CODE_ = [os.path.dirname(os.path.dirname(f)) for f in glob.glob("/kaggle/input/**/experiments/resume_run.py", recursive=True) if "/code/" not in f]
FROM = [os.path.dirname(f) for f in glob.glob("/kaggle/input/**/bigger/data/teacher.jsonl", recursive=True) if "training-b" in f]
print("INPUTS", CODE_, FROM, flush=True)
assert len(CODE_) == 1, "update puzzle-model to version 12"
assert len(FROM) == 1, "attach training-b-2 and only that one"
SRC = open(CODE_[0] + "/experiments/bigger_run.py").read()
part = lambda a, b: SRC[SRC.index(a):SRC.index(b)]
exec(SRC[:SRC.index('py("build_data.py", "--kit", KIT, "--out", D')])          # packages, base model, folders, benchmark
exec(part("load = lambda", "HELD = "))          # load, norm, guarded, FRESH
exec(part("stop = {", "os.makedirs(WORK + \"/teacher\""))
os.makedirs(D, exist_ok=True)
G, T, CK, V = load(FROM[0] + "/gold.jsonl"), load(FROM[0] + "/teacher.jsonl"), [], []
from sums import wrong_sum
from solve import extract_answer as last_answer
from self_data import normalize_answer as plain
from clearer import plain_ending
seen = {norm(r["question"]) for r in G + T}
X = [r for r in load(C + "/ext/steps.jsonl") if norm(r["question"]) not in seen and not wrong_sum(r["solution"]) and plain(last_answer(r["solution"]), r["answer_type"]) == plain(r["answer"], r["answer_type"]) != ""]
T += [{**r, "solution": plain_ending(r)} for r in X]
G, T = [[r for r in x if norm(r["question"]) not in stop and r["family"] not in FRESH] for x in (G, T)]
print("WIDE kit rows", len(G), "solutions", len(T), "of them with steps", len(X), "types", len({r["family"] for r in G + T}), flush=True)
assert len(G) > 20000 and len(T) > 28000
for f, x in (("gold", G), ("teacher", T)): open(f"{D}/{f}.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in x)
exec("try:\n" + part("    NG, NT = len(G)", 'print("RUN FINISHED")'))
print("RUN FINISHED")

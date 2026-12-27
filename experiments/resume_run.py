"""Goes on with a training of bigger_run.py that broke: takes its data and its last checkpoint from an attached output, trains the rest, merges and saves the model.
Inputs: puzzle-model and the broken run's output (only that one). SEED must be the seed of the broken run.
Cell: import glob; SEED = 1; exec(open([f for f in glob.glob("/kaggle/input/**/experiments/resume_run.py", recursive=True) if "/code/" not in f][0]).read())"""
import glob, os, shutil, textwrap
FINAL, DRY_RUN, STOP_MINUTES = True, False, globals().get("STOP_MINUTES", 400)
OLDRUN = [p[:-len("/runs/q35/ckpt")] for p in glob.glob("/kaggle/input/**/runs/q35/ckpt", recursive=True)]
assert len(OLDRUN) == 1, ("attach exactly one broken run", OLDRUN)
SRC = open([f for f in glob.glob("/kaggle/input/**/experiments/bigger_run.py", recursive=True) if "/code/" not in f][0]).read()
part = lambda a, b: SRC[SRC.index(a):SRC.index(b)]
exec(SRC[:SRC.index('py("build_data.py", "--kit", KIT, "--out", D')])          # packages, base model, folders, benchmark
exec(part("load = lambda", "FRESH = "))          # load, norm, guarded
for x in ("data", "runs"): shutil.copytree(OLDRUN[0] + "/" + x, WORK + "/" + x, dirs_exist_ok=True)
G, T, CK, V = load(D + "/gold.jsonl"), load(D + "/teacher.jsonl"), [], []
print("RESUME", OLDRUN[0], "kit rows", len(G), "solutions", len(T), os.listdir(WORK + "/runs/q35/ckpt"), flush=True)
exec("try:\n" + part("    NG, NT = len(G)", 'print("RUN FINISHED")'))
print("RUN FINISHED")

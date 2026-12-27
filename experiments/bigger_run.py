"""One Kaggle run: a teacher (Qwen3-4B) solves the extra puzzles, Qwen3.5-2B trains on the kit data plus the correct solutions, then
FINAL = False scores it on the 1,186 test puzzles (some types held out), FINAL = True trains on all types and does the dry run.
Cell: import glob; FINAL = False; exec(open(glob.glob("/kaggle/input/**/experiments/bigger_run.py", recursive=True)[0]).read())"""
import glob, json, os, runpy, shutil, signal, subprocess, sys, time
START = time.time()
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.chdir("/kaggle/working")
runpy.run_path([f for f in sorted(glob.glob("/kaggle/input/**/make_notebook.py", recursive=True), key=lambda f: "/code/" in f) if os.path.exists(os.path.dirname(f) + "/ext/varied.jsonl")][0])
cells = [c["source"] for c in json.load(open("run_on_kaggle.ipynb"))["cells"] if c["cell_type"] == "code"]
cells[0] = "MODE = 'bigger'"
[exec(c, globals()) for c in cells[:-1]]
os.chdir(CODE)
sys.path.insert(0, CODE)
os.makedirs(WORK, exist_ok=True)
M = "/tmp/q35text"
S = snapshot_download("Qwen/Qwen3.5-2B", local_dir="/tmp/q35", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
subprocess.run(["uv", "pip", "install", "-q", "--python", GEN, "peft==0.22.*", "accelerate"], check=True)
open("/tmp/conv.py", "w").write("import sys, torch\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\nm = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float16)\nm.save_pretrained(sys.argv[2]); AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])\nprint('PARAMS', type(m).__name__, m.config.model_type, sum(p.numel() for p in m.parameters()))\nprint('MODULES', sorted({n.split('.')[-1] for n, x in m.named_modules() if isinstance(x, torch.nn.Linear)}))\n")
subprocess.run([GEN, "/tmp/conv.py", S, M], check=True)
from solve import param_count, weight_hashes
from evaluate import score, load_predictions
print("PARAMS in files", param_count(M))
assert param_count(M) <= 2_000_000_000, "too big"
T0 = time.time()
import random, traceback
from collections import Counter
K0 = os.path.dirname(sorted(glob.glob("/kaggle/input/**/ext/varied.jsonl", recursive=True), key=lambda f: "/code/" in f)[0])[:-4]
C = "/tmp/puzzle_code"; shutil.copytree(K0, C, dirs_exist_ok=True); os.chdir(C); sys.path.insert(0, C); KIT = C + "/kit"
D, B = WORK + "/data", WORK + "/bench_data"
py = lambda *a: subprocess.run([sys.executable, *a], check=True)
py("build_data.py", "--kit", KIT, "--out", B)
h = ["--holdout", "", "--rg-holdout", ""] if FINAL else []
py("build_data.py", "--kit", KIT, "--out", D, "--kit-per-family", str(globals().get("KIT_PER", 2000)), "--harder-per-family", "1000", "--hardest-per-family", str(globals().get("HARDEST", 0)) if FINAL else "0", "--weak-kit", str(globals().get("WEAK_KIT", 0)), *h)
load = lambda p: [json.loads(l) for l in open(p)]
norm = lambda q: " ".join(q.split())


def guarded(*a, quiet=240, first=900, tries=15):
    """Runs the training and starts it again from its last checkpoint when it stops or when no step ends for `quiet` seconds (a run once froze at 40% and used up three GPU hours)."""
    beat = R + "/beat"
    for i in range(tries):
        if os.path.exists(beat): os.remove(beat)
        t, p = time.time(), subprocess.Popen([GEN, *a], start_new_session=True)
        while p.poll() is None:
            time.sleep(5)
            if time.time() - (os.path.getmtime(beat) if os.path.exists(beat) else t + first - quiet) > quiet and not os.path.exists(R + "/adapter"): print("TRAINING IS STUCK, starting again from the last checkpoint", flush=True); break
        if p.poll() == 0: return
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        os.system("pkill -9 -f [t]rain_sft.py"); time.sleep(20)
        print("training try", i + 1, "ended at step", open(beat).read() if os.path.exists(beat) else 0, "exit", p.poll(), "checkpoints", os.listdir(R + "/ckpt") if os.path.isdir(R + "/ckpt") else [], flush=True)
        shutil.rmtree(R + "/adapter", ignore_errors=True)
    raise RuntimeError("training did not finish")


FRESH = {r["family"] for r in load(C + "/ext/fresh.jsonl")}     # never trained on, so the last model also has a score on new types
HELD = FRESH if FINAL else FRESH | {"blood", "coding", "sl_cipher", "sl_zebra"} | {"rg_" + x for x in ("syllogism", "zebra_puzzles", "color_cube_rotation", "leg_counting", "family_relationships", "caesar_cipher")}
stop = {norm(r["question"]) for r in load(B + "/bench.jsonl")} | {norm(r["question"]) for r in load(C + "/ext/exam.jsonl")} | {norm(r["question"]) for r in load(C + "/rg/bench.jsonl")} | {norm(r["question"]) for r in load(C + "/ext/fresh.jsonl")} | {norm(r["question"]) for r in load(C + "/ext/probe.jsonl")}
os.makedirs(WORK + "/teacher", exist_ok=True)
OLD = [p for p in glob.glob("/kaggle/input/**/teacher/*.jsonl", recursive=True) if "/code/" not in p]
for p in OLD: shutil.copy(p, WORK + "/teacher")
assert globals().get("SOLVE", True) or any(os.path.basename(p).startswith("varied") for p in OLD), "attach the output of version 23 or 24"
JOBS, DONE = [], {json.loads(l)["id"] for p in OLD if p.endswith("_in.jsonl") and p.replace("_in.jsonl", ".jsonl") in OLD for l in open(p)}
if not any(os.path.basename(p).startswith("varied") for p in OLD):
    V = load("ext/varied.jsonl"); print("varied", len(V), dict(Counter(r["family"] for r in V)), flush=True)
    JOBS += [("varied%d" % i, V[i:i + 1600], "3", "1") for i in range(0, len(V), 1600)]
if globals().get("LOST"):          # puzzles of part K whose solutions were lost when the checking stopped with an error
    V = [r for r in load("ext/lost.jsonl") if r["family"] not in HELD]; print("lost puzzles", len(V), flush=True)
    JOBS += [("lost%d" % i, V[i:i + 1000], "3", "1") for i in range(0, len(V), 1000)]
WEAK = {"rg_" + x for x in ("binary_alternation", "caesar_cipher", "dice", "self_reference", "spell_backward", "string_manipulation", "string_splitting", "rotten_oranges")}
R = [r for f in ("rg/pool", "rg/more") for r in load(f + ".jsonl") if r["family"] not in WEAK and r["id"] not in DONE]; random.Random(3).shuffle(R); print("already tried", len(DONE), "left", len(R), flush=True)
if len(R) > 500 and globals().get("SOLVE", True): JOBS += [("rest%d_%d" % (len(OLD), i), R[i:i + 1500], "2", "2") for i in range(0, len(R), 1500)]
if JOBS: snapshot_download("Qwen/Qwen3-4B", local_dir="/tmp/t4", allow_patterns=["*.json", "*.safetensors", "*.txt"])
for n, x, k, per in JOBS:
    left, I, X = 4.3 * 3600 - (time.time() - T0), f"{WORK}/teacher/{n}_in.jsonl", f"{WORK}/teacher/{n}.jsonl"
    if left < 600: print("SKIPPED", n, flush=True); continue
    open(I, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in x)
    try: subprocess.run([GEN, "self_data.py", "--model", "/tmp/t4", "--data", I, "--n", str(len(x)), "--k", k, "--per", per, "--out", X, "--engine", "vllm"], check=True, timeout=left)
    except Exception as e: print("SOLVING FAILED", n, repr(e)[:300], flush=True); os.system("pkill -9 -f [s]elf_data.py; pkill -9 -f VLL[M]; sleep 8"); continue
    S = load(X); print("SOLVED", n, len({r["id"].split("-self")[0] for r in S}), "of", len(x), "solutions", len(S), "agreed", sum(r["top"] and r["agree"] > 1 for r in S), "at", round(time.time() - T0), flush=True)
shutil.rmtree("/tmp/t4", ignore_errors=True)
try:
    seen, T, cut, CK = set(), [], [], []
    from sums import wrong_sum
    from solve import extract_answer as last_answer
    from self_data import normalize_answer as plain
    right = lambda r: plain(last_answer(r["solution"]), r["answer_type"]) == plain(r["answer"], r["answer_type"]) != ""
    for p in sorted(glob.glob(WORK + "/teacher/*.jsonl")) + ([C + "/ext/steps.jsonl"] if globals().get("STEPS") else []):
        if p.endswith("_in.jsonl"): continue
        for r in load(p):
            k = (norm(r["question"]), r["solution"])
            if r["family"] in HELD or k in seen: continue
            if (r["family"] in ("aptitude", "gsm", "sl_zebra", "sl_brackets") or r["family"].startswith("rv_")) and not (r["top"] and r["agree"] > 1): continue
            seen.add(k)
            if globals().get("STEPS") and (wrong_sum(r["solution"]) or not right(r)): cut.append(r["family"]); continue          # right answer, but a wrong sum on the way
            T.append(r)
    if cut: print("left out for a wrong sum or an unreadable answer", len(cut), dict(Counter(cut)), flush=True)
    G = load(D + "/train.jsonl"); n = len(G) + len(T)
    V = sorted(p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if globals().get("BEST", "") in p)
    if globals().get("CONTINUE"): assert len(V) == 1 and os.path.isdir(V[0] + "/base"), ("CONTINUE needs exactly one earlier model, set BEST to a part of its path", V)
    HARD = set()
    if globals().get("HARD_POOL") and V:          # the earlier model answers fresh puzzles twice; those it misses join the training data
        try:
            H = WORK + "/hard"; os.makedirs(H, exist_ok=True); t = time.time()
            open(H + "/skip.jsonl", "w").writelines(json.dumps({"question": q}) + "\n" for q in stop)
            py("hard_pool.py", "--kit", KIT, "--skip", D + "/train.jsonl", H + "/skip.jsonl", "--out", H + "/pool.jsonl", "--seed", str(globals().get("POOL_SEED", 11)), "--more", str(globals().get("POOL_MORE", 0)), "--most", str(globals().get("POOL_MOST", 0)))
            pool = load(H + "/pool.jsonl"); open(H + "/in.jsonl", "w").writelines(json.dumps({"id": r["id"], "question": r["question"]}) + "\n" for r in pool)
            subprocess.run([GEN, "solve.py", "--input", H + "/in.jsonl", "--output-dir", H + "/out", "--weights-dir", V[-1], "--samples", "2", "--per-round", "1", "--time-limit", str(globals().get("POOL_MINUTES", 80)), "--engine", "vllm"], check=True, timeout=9000)
            from hard_pool import wrong
            X, m = wrong(pool, load(H + "/out/generations.jsonl")); G += X; n += len(X); HARD = {r["id"] for r in X}
            if globals().get("CHECK"):          # the same tries teach the model to check a solution
                from check import rows as checks
                CK = checks(pool, load(H + "/out/generations.jsonl"), CHECK); print("CHECKS", len(CK), dict(Counter(r["answer"] for r in CK)), flush=True)
            open(H + "/hard.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in X)
            print("HARD", len(X), "of", m, dict(Counter((r["family"], r["difficulty"]) for r in X)), round(time.time() - t), "s", flush=True)
        except Exception: print("HARD POOL FAILED, training goes on without it", traceback.format_exc()[-800:], flush=True); os.system("pkill -9 -f [s]olve.py; pkill -9 -f VLL[M]; sleep 8")
    if globals().get("CONTINUE"):          # train the earlier model further: everything it hasn't seen, plus a part of the old rows so that it forgets nothing
        P0 = os.path.dirname(os.path.dirname(V[0])) + "/data/"; was = {norm(r["question"]) for f in ("gold", "teacher") for r in load(P0 + f + ".jsonl")}; rr = random.Random(5); rr.shuffle(G); rr.shuffle(T)
        weak = ("blood", "calendar", "coding", "scheduling", "seating"); c, g0 = Counter(), []
        for r in G:
            if r["id"] in HARD: g0.append(r); continue
            k = (norm(r["question"]) in was, r["family"]); lim = globals().get("OLD_PER", 800) if k[0] else 2000 if r["family"] in weak else 700
            if c[k] < lim: c[k] += 1; g0.append(r)
        c2, t0_ = Counter(), []
        for r in T:
            k = (norm(r["question"]) in was, r["family"])
            if not k[0] or c2[k] < 60: c2[k] += 1; t0_.append(r)
        print("CONTINUE from", V[0], "kit rows", len(G), "->", len(g0), "(missed", len(HARD), "new", sum(v for k, v in c.items() if not k[0]), "old", sum(v for k, v in c.items() if k[0]), ") solutions", len(T), "->", len(t0_), "of them new", sum(v for k, v in c2.items() if not k[0]), flush=True)
        G, T = g0, t0_; n = len(G) + len(T)
    if globals().get("CLEARER"):          # the same puzzles and answers, with the small steps of the kit's solutions written out
        from clearer import clearer, plain_ending
        T = [{**r, "solution": plain_ending(r)} for r in T]
        x = [clearer(r) for r in G]; G = [{**r, "solution": s} for r, (s, k) in zip(G, x)]; print("solutions with more steps", sum(k > 0 for s, k in x), "of", len(G), flush=True)
    G, T = [[r for r in x if norm(r["question"]) not in stop] for x in (G, T)]
    if globals().get("GSM_CAP"):          # school maths stays a small part of the mix
        x = [r for r in T if r["family"] == "gsm"]; random.Random(4).shuffle(x); T = [r for r in T if r["family"] != "gsm"] + x[:GSM_CAP]
    assert not {r["family"] for r in G + T} & HELD
    print("gold", len(G), "teacher", len(T), "dropped as test puzzles", n - len(G) - len(T), dict(Counter(r["family"] for r in T)), flush=True)
    assert len(T) > 2000, "too few teacher solutions"
    for f, x in (("gold", G), ("teacher", T), ("check", CK)): open(f"{D}/{f}.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in x)
    NG, NT = len(G), len(T); del G, T          # the training reads the files
    R, U = WORK + "/runs/q35", WORK + "/submission_bigger"; W = U + "/weights/base"
    gen = lambda *a: subprocess.run([GEN, *a], check=True)
    M0 = V[0] + "/base" if globals().get("CONTINUE") else M
    guarded("-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", "train_sft.py", "--model", M0, "--train", D + "/gold.jsonl", D + "/teacher.jsonl", *([D + "/check.jsonl"] if CK else []), "--out", R, "--seed", str(globals().get("SEED", 0)), "--lr", str(globals().get("LR", 1e-4)), "--stop-at", str(START + 60 * STOP_MINUTES if globals().get("STOP_MINUTES") else 0))
    gen("merge.py", "--model", M0, "--adapter", R + "/adapter", "--alpha", "1.0", "--out", W)
    shutil.rmtree(R + "/ckpt", ignore_errors=True); shutil.copytree(R + "/logs", U + "/logs", dirs_exist_ok=True)
    N = param_count(W); assert N <= 2_000_000_000, N
    r = json.load(open(U + "/logs/run_summary.json")); r["merged_weight_sha256"], r["parameters"], r["recipe"] = weight_hashes(W), N, f"Qwen3.5-2B text part, {NG} kit-type + {NT} teacher solutions, merged at 1.0"
    json.dump(r, open(U + "/logs/run_summary.json", "w"), indent=1); print("SUMMARY", N, r["merged_weight_sha256"], flush=True)
    if FINAL and not globals().get("DRY_RUN", True): print("dry run skipped: last_test.py runs this model", flush=True)
    elif FINAL:
        I = KIT + "/data/dev_unlabeled.jsonl"
        gen("solve.py", "--input", I, "--output-dir", U + "/dry_run", "--weights-dir", U + "/weights", "--time-limit", "47", "--engine", "vllm")
        py("validate.py", U + "/dry_run/predictions.csv", I, U + "/dry_run/generations.jsonl")
    else:
        from solve import vote, extract_answer
        O = WORK + "/bench_out"; gen("solve.py", "--input", B + "/bench_inputs.jsonl", "--output-dir", O, "--weights-dir", U + "/weights", "--samples", "4", "--time-limit", "100", "--engine", "vllm")
        g, Q = {}, load(B + "/bench.jsonl")
        for r in load(O + "/generations.jsonl"): g.setdefault(r["id"], []).append(r)
        for k in (1, 4):
            s, p, f = score({i: vote([extract_answer(x["text"]) for x in v[:k]]) for i, v in g.items()}, Q)
            print("VOTES", k, round(s, 4), {a: round(b, 4) for a, b in p.items()}, {a: {c: round(d[0] / d[1], 3) for c, d in b.items()} for a, b in f.items()}, "tokens", sum(x["n_tokens"] for v in g.values() for x in v[:k]) / len(g), flush=True)
except Exception: print("TRAINING FAILED", traceback.format_exc()[-1500:], flush=True)
print("RUN FINISHED")

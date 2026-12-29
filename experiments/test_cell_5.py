"""Final comparison: B and D averaged, D alone, and B, D and version 29 (A2) averaged; 4 votes each.
Inputs: puzzle-model, puzzle-model-comparison-run (version 8), training-b-2 and training-d."""
import glob, hashlib, os, time
MODELS = []
P = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if glob.glob(p + "/base/model.safetensors")]
SHA = {hashlib.file_digest(open(p + "/base/model.safetensors", "rb"), "sha256").hexdigest()[:6]: p for p in P}
print("MODELS FOUND", SHA, flush=True)
B_DIR, D_DIR = SHA["01be04"], SHA["1080fe"]          # stops here if one of the two models is missing
THIRD = SHA.get("ea447d")
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
FIX = [('        self.llm = LLM(model=path, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.88, seed=seed)\n', '        for i, seqs in enumerate((256, 128, 64)):          # fewer puzzles at once if the GPU has less free memory than expected\n            try: self.llm = LLM(model=path, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.88, max_num_seqs=seqs, seed=seed); return\n            except Exception as e:\n                if i == 2: raise\n                print("vLLM did not start with", seqs, "puzzles at once:", repr(e)[:200], flush=True); time.sleep(10)\n'), ('        left = limit * 60 - (time.time() - t_start)\n', '        left = limit * 60 - (time.time() - t_start)\n        if done: n = max(1, min(n, int(left / (last * 1.15 + 1e-9))))          # a smaller last round if a full one does not fit\n'), ('    ap.add_argument("--per-round", type=int, default=3); ap.add_argument("--temperature", type=float, default=0.6)\n', '    ap.add_argument("--per-round", type=int, default=3); ap.add_argument("--temperature", type=float, default=1.0)\n'), ('            env["CUDA_VISIBLE_DEVICES"] = str(k % n_gpu)\n', '            env["CUDA_VISIBLE_DEVICES"] = [x.strip() for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",")][k % n_gpu] if os.environ.get("CUDA_VISIBLE_DEVICES") else str(k % n_gpu)          # keeps a choice of GPU made outside\n')]          # the corrected solve.py: right GPU, fewer puzzles at once when memory is short, temperature 1.0
s = open("solve.py").read()
for old, new in FIX:
    assert s.count(old) == 1; s = s.replace(old, new)
open("solve_final.py", "w").write(s)
def average(out, *m):
    subprocess.run([GEN, "average.py", "--models", *m, "--out", out], check=True)
    print("SHA", out, hashlib.file_digest(open(out + "/base/model.safetensors", "rb"), "sha256").hexdigest(), flush=True)
average("/tmp/bd", B_DIR, D_DIR)
test("B and D averaged", "/tmp/bd", 4, "all", "solve_final.py")
test("D", D_DIR, 4, "all", "solve_final.py")
if THIRD: average("/tmp/bda", B_DIR, D_DIR, THIRD); test("B, D and A2 averaged", "/tmp/bda", 4, "all", "solve_final.py")
print("COMPARISON FINISHED", flush=True)

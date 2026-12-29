"""Final comparison: training D alone, averaged with B, and averaged with B and version 29 (A2).
Inputs: puzzle-model, puzzle-model-comparison-run (version 8), training-b-2 and training-d."""
import glob, hashlib
MODELS = []
P = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if glob.glob(p + "/base/model.safetensors")]
SHA = {hashlib.file_digest(open(p + "/base/model.safetensors", "rb"), "sha256").hexdigest()[:6]: p for p in P}
print("MODELS FOUND", SHA, flush=True)
B_DIR = SHA["01be04"]; NEWEST = [p for h, p in SHA.items() if h not in ("01be04", "ea447d", "33d900")]
assert len(NEWEST) == 1, "attach training-d"
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
s = open("solve.py").read(); assert s.count("default=0.6") == 1
open("solve_hot.py", "w").write(s.replace("default=0.6", "default=1.0"))
sets = {"B and D averaged": [B_DIR, NEWEST[0]]}
if "ea447d" in SHA: sets["B, D and A2 averaged"] = [B_DIR, NEWEST[0], SHA["ea447d"]]
for name, m in sets.items():
    out = "/tmp/avg%d" % len(m); subprocess.run([GEN, "average.py", "--models", *m, "--out", out], check=True)
    print("SHA of", name, hashlib.file_digest(open(out + "/base/model.safetensors", "rb"), "sha256").hexdigest(), flush=True)
test("B and D averaged", "/tmp/avg2", 4, "all", "solve_hot.py")
test("D", NEWEST[0], 4, "all", "solve_hot.py")
if "ea447d" in SHA: test("B, D and A2 averaged", "/tmp/avg3", 4, "all", "solve_hot.py")
print("COMPARISON FINISHED", flush=True)

"""Night of 28 December, on a member's account: practice run of the entry on ONE GPU, and 16 votes for version 24 and for its average with training B.
Inputs: puzzle-model, puzzle-model-comparison-run (version 7, which holds version 24) and training-b-2."""
import glob, hashlib, os, time
MODELS = []
P = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if os.path.exists(p + "/base/model.safetensors")]
SHA = {hashlib.file_digest(open(p + "/base/model.safetensors", "rb"), "sha256").hexdigest()[:6]: p for p in P}
print("MODELS FOUND", SHA, flush=True)
V24_DIR, B_DIR = SHA["33d900"], SHA["01be04"]          # stops here if one of the two models is missing
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
text = open("solve.py").read(); assert text.count("default=0.6") == 1
open("solve_hot.py", "w").write(text.replace("default=0.6", "default=1.0"))
hot = open("solve_hot.py").read(); assert hot.count("default=95") == 1
open("solve_long.py", "w").write(hot.replace("default=95", "default=112"))          # only so that this test reaches 16 votes; the entry keeps 95 minutes
subprocess.run([GEN, "average.py", "--models", V24_DIR, B_DIR, "--out", "/tmp/half"], check=True)
DEV = glob.glob(C + "/kit/**/dev_unlabeled.jsonl", recursive=True)[0]
# 1. the entry exactly as the organisers start it, on GPU 0, while GPU 1 tests the average with 4 votes
began = time.time()
entry = subprocess.Popen([GEN, "solve_hot.py", "--input", DEV, "--output-dir", "/kaggle/working/practice", "--weights-dir", V24_DIR], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
test("V24 and B averaged", "/tmp/half", 4, "all", "solve_hot.py")
del os.environ["CUDA_VISIBLE_DEVICES"]
print("PRACTICE exit code", entry.wait(), "after", round((time.time() - began) / 60, 1), "minutes", flush=True)
subprocess.run([GEN, "validate.py", "/kaggle/working/practice/predictions.csv", DEV, "/kaggle/working/practice/generations.jsonl"])
# 2. 16 votes for both
test("V24 16", V24_DIR, 16, "all", "solve_long.py")
test("V24 and B averaged 16", "/tmp/half", 16, "all", "solve_long.py")
print("NIGHT FINISHED", flush=True)

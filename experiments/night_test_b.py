"""Practice run of the entry with model B on ONE GPU, as the organisers start it, then 16 votes for B on our test.
Inputs: puzzle-model and training-b-2 (others do no harm). Runs in the notebook "puzzle test b"."""
import glob, hashlib, os, time
MODELS = []
P = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if os.path.exists(p + "/base/model.safetensors")]
SHA = {hashlib.file_digest(open(p + "/base/model.safetensors", "rb"), "sha256").hexdigest()[:6]: p for p in P}
print("MODELS FOUND", SHA, flush=True)
B_DIR = SHA["01be04"]          # stops here if model B is missing
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
text = open("solve.py").read(); assert text.count("default=0.6") == 1
open("solve_hot.py", "w").write(text.replace("default=0.6", "default=1.0"))
hot = open("solve_hot.py").read(); assert hot.count("default=95") == 1
open("solve_long.py", "w").write(hot.replace("default=95", "default=112"))          # only so that this test reaches 16 votes; the entry keeps 95 minutes
DEV = glob.glob(C + "/kit/**/dev_unlabeled.jsonl", recursive=True)[0]
# 1. the entry exactly as the organisers start it, on GPU 0, while GPU 1 tests B with 4 votes at the lower temperature 0.6
began = time.time()
entry = subprocess.Popen([GEN, "solve_hot.py", "--input", DEV, "--output-dir", "/kaggle/working/practice", "--weights-dir", B_DIR], env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
test("B temperature 0.6", B_DIR, 4, "all", "solve.py")
del os.environ["CUDA_VISIBLE_DEVICES"]
print("PRACTICE exit code", entry.wait(), "after", round((time.time() - began) / 60, 1), "minutes", flush=True)
subprocess.run([GEN, "validate.py", "/kaggle/working/practice/predictions.csv", DEV, "/kaggle/working/practice/generations.jsonl"])
# 2. 16 votes
test("B 16", B_DIR, 16, "all", "solve_long.py")
print("NIGHT FINISHED", flush=True)

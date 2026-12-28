import glob, hashlib
MODELS = []
P = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if glob.glob(p + "/base/model.safetensors")]
SHA = {hashlib.file_digest(open(p + "/base/model.safetensors", "rb"), "sha256").hexdigest()[:6]: p for p in P}
print("MODELS FOUND", SHA, flush=True)
A2_DIR, B_DIR = SHA["ea447d"], SHA["01be04"]          # stops here if one of the two models is missing or old
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
s = open("solve.py").read(); new = s.replace('"--temperature", type=float, default=0.6', '"--temperature", type=float, default=1.0'); assert new != s
open("solve_hot.py", "w").write(new)
subprocess.run([GEN, "average.py", "--models", A2_DIR, B_DIR, "--out", "/tmp/half"], check=True)
test("B", B_DIR, 4, "all", "solve_hot.py")
test("A2 and B averaged", "/tmp/half", 4, "all", "solve_hot.py")
test("B probe", B_DIR, 4, "probe", "solve_hot.py")

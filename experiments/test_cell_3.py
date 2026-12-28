import glob
MODELS, CHECK = [], ["A2", "A2 probe"]
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
s = open("solve.py").read(); new = s.replace('"--temperature", type=float, default=0.6', '"--temperature", type=float, default=1.0'); assert new != s
open("solve_hot.py", "w").write(new)
V = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if os.path.isdir(p + "/base")]; assert len(V) == 1, V
test("A2", V[0], 4, "all", "solve_hot.py")
test("A2 probe", V[0], 4, "probe", "solve_hot.py")

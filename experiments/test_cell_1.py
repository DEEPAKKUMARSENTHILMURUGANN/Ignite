import glob
MODELS = [("V24", "submission_bigger", 8, "all"), ("untrained", "untrained", 4, "fresh")]
TIPS = ["Write down what is known after every step and never do two steps at once. Before the final line, check the answer against every condition of the puzzle."]
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
s = open("solve.py").read(); new = s.replace('"--temperature", type=float, default=0.6', '"--temperature", type=float, default=1.0'); assert new != s
open("solve_hot.py", "w").write(new); test("V24 hot", w, 4, "all", "solve_hot.py")

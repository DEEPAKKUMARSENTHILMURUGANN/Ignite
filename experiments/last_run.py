"""The last training: the recipe of version 23 (0.592) on every type except the 8 in ext/fresh.jsonl (kept as the test on new types), with the team members' solved parts and the ready-made maths solutions. Nothing is solved again.

Inputs: the puzzle-model dataset, whose teacher/ folder holds partC..partJ files and ready_teacher.jsonl, and the output of version 23 or 24 (its teacher/ folder).
Cell: import glob; exec(open(glob.glob("/kaggle/input/**/experiments/last_run.py", recursive=True)[0]).read())"""
import glob
FINAL, SOLVE, GSM_CAP, HARDEST = True, False, 3000, 1000
exec(open(glob.glob("/kaggle/input/**/experiments/last_run.py", recursive=True)[0].replace("last_run", "bigger_run")).read())

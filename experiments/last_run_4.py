"""Training 4 (called C), draft: for a third account, settled after the final test of trainings 2 and 3.
New: STEPS adds ext/steps.jsonl (5,510 puzzles, 19 kinds, every small step written out, no teacher run needed), and the hard pool uses new puzzles (POOL_SEED).
The earlier model of the hard pool is the last submission_bigger/weights among the inputs, so attach only the better of trainings 2 and 3, plus the solutions of all parts.
Cell: import glob; exec(open(glob.glob("/kaggle/input/**/experiments/last_run_4.py", recursive=True)[0]).read())"""
import glob
FINAL, SOLVE, GSM_CAP, HARDEST, WEAK_KIT, DRY_RUN, CLEARER, HARD_POOL, POOL_SEED, STEPS, SEED = True, False, 1000, 1000, 3000, False, True, True, 12, True, 2
exec(open(glob.glob("/kaggle/input/**/experiments/last_run_4.py", recursive=True)[0].replace("last_run_4", "bigger_run")).read())

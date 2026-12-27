"""Training 3, for a second account: the same puzzles as training 2 with a mix aimed at new types, and another random seed.
Fewer kit puzzles (2,000 easy to medium ones per type, no extra ones for the weak types, no hard pool) and less school maths, so the varied types weigh more.
Why: in version 23, fewer kit puzzles gave a slightly better score on unseen types (0.451 against 0.433). The best of trainings 2 and 3, or their average (average.py), is the entry.
LOST: it first solves the puzzles of part K that were lost (Qwen3-4B, about 2 hours).
Same inputs as last_run_2.py. Cell: import glob; exec(open(glob.glob("/kaggle/input/**/experiments/last_run_3.py", recursive=True)[0]).read())"""
import glob
FINAL, SOLVE, GSM_CAP, HARDEST, DRY_RUN, CLEARER, SEED, LOST = True, False, 1000, 1000, False, True, 1, True
exec(open(glob.glob("/kaggle/input/**/experiments/last_run_3.py", recursive=True)[0].replace("last_run_3", "bigger_run")).read())

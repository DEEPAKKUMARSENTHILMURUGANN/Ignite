"""Training 4 (called C): the better of trainings 2 and 3 is trained further on what it still gets wrong. For a third account, settled after the final test.
- CONTINUE: it starts from that model's weights, not from Qwen, so all GPU hours go into new things. To repeat it, run the earlier training first, then this one.
- HARD_POOL: that model first answers about 23,000 fresh kit-type puzzles (POOL_SEED: others than before) twice; the missed ones join with their correct solution.
- CHECK: the same answers, half right and half wrong, teach it to say whether a solution is right (check.py), for the vote (solve.py --check 1).
- All organisers' puzzles of the weak types that it hasn't seen, ext/steps.jsonl (written-out steps), solutions that are new since then, and a part of the old rows.
Inputs: puzzle-model (version 10 or later), the outputs of the earlier runs with all solutions, and the better model. Set BEST in the cell to a part of its path:
import glob; BEST = "..."; exec(open(glob.glob("/kaggle/input/**/experiments/last_run_4.py", recursive=True)[0]).read())"""
import glob
FINAL, SOLVE, GSM_CAP, HARDEST, KIT_PER, WEAK_KIT, DRY_RUN, CLEARER, HARD_POOL, POOL_SEED, POOL_MORE, POOL_MINUTES, STEPS, SEED, CHECK, CONTINUE, LR = True, False, 1000, 1000, 4000, 6000, False, True, True, 13, 1200, 130, True, 2, 5000, True, 7e-5
STOP_MINUTES = 600          # Kaggle ends a run after 12 hours
exec(open(glob.glob("/kaggle/input/**/experiments/last_run_4.py", recursive=True)[0].replace("last_run_4", "bigger_run")).read())

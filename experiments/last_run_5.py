"""Training 5 (called A2): training 4's recipe in at most 5 hours, for the owner's account, from version 24's model. It replaces training 2, which froze at 40%.
Fewer hard-pool puzzles (12,000) and old rows (500 per type); training ends by itself 285 minutes after the start, so the model is always saved.
Cell: import glob; exec(open(glob.glob("/kaggle/input/**/experiments/last_run_5.py", recursive=True)[0]).read())

Training 4 (called C): the better of trainings 2 and 3 is trained further on what it still gets wrong. For a third account, settled after the final test.
- CONTINUE: it starts from that model's weights, not from Qwen, so all GPU hours go into new things. To repeat it, run the earlier training first, then this one.
- HARD_POOL: that model first answers about 23,000 fresh kit-type puzzles (POOL_SEED: others than before) twice; the missed ones join with their correct solution.
- CHECK: the same answers, half right and half wrong, teach it to say whether a solution is right (check.py), for the vote (solve.py --check 1).
- All organisers' puzzles of the weak types that it hasn't seen, ext/steps.jsonl (written-out steps), solutions that are new since then, and a part of the old rows.
Inputs: puzzle-model (version 10 or later), the outputs of the earlier runs with all solutions, and the better model. Set BEST in the cell to a part of its path:
import glob; BEST = "..."; exec(open(glob.glob("/kaggle/input/**/experiments/last_run_4.py", recursive=True)[0]).read())"""
import glob
FINAL, SOLVE, GSM_CAP, HARDEST, KIT_PER, WEAK_KIT, DRY_RUN, CLEARER, HARD_POOL, POOL_SEED, POOL_MORE, POOL_MINUTES, STEPS, SEED, CHECK, CONTINUE, LR = True, False, 1000, 1000, 4000, 6000, False, True, True, 12, 1200, 130, True, 2, 5000, True, 7e-5
POOL_MOST, POOL_MINUTES, OLD_PER, STOP_MINUTES = 12000, 75, 500, 285
exec(open(glob.glob("/kaggle/input/**/experiments/last_run_5.py", recursive=True)[0].replace("last_run_5", "bigger_run")).read())

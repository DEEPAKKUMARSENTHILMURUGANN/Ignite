"""Training 2: last_run.py plus parts J and K, and 5,000 instead of 2,000 kit puzzles for each of the five weak types (blood, calendar, coding, scheduling, seating).
Why: with a third of the kit puzzles the harder split fell from 0.752 to 0.566 (version 23), so more of them should help most where the model is weak.
The kit's calendar, seating and scheduling solutions are rewritten with every small step (clearer.py), because version 23's mistakes were mostly slips in steps done in one jump.
HARD_POOL: first, version 24's model answers about 15,000 fresh puzzles twice; those it misses at least once join the training data with their correct solution.
Same inputs as last_run.py (version 24's weights are in the comparison run). Cell: import glob; exec(open(glob.glob("/kaggle/input/**/experiments/last_run_2.py", recursive=True)[0]).read())"""
import glob
FINAL, SOLVE, GSM_CAP, HARDEST, WEAK_KIT, DRY_RUN, CLEARER, HARD_POOL = True, False, 2000, 1000, 5000, False, True, True
exec(open(glob.glob("/kaggle/input/**/experiments/last_run_2.py", recursive=True)[0].replace("last_run_2", "bigger_run")).read())

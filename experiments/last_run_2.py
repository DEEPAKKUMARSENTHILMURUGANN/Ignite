"""Training 2: last_run.py plus parts J and K, and 5,000 instead of 2,000 kit puzzles for each of the five weak types (blood, calendar, coding, scheduling, seating).
Why: with a third of the kit puzzles the harder split fell from 0.752 to 0.566 (version 23), so more of them should help most where the model is weak.
The kit's calendar, seating and scheduling solutions are rewritten with every small step (clearer.py), because version 23's mistakes were mostly slips in steps done in one jump.
Same inputs as last_run.py. Cell: import glob; exec(open(glob.glob("/kaggle/input/**/experiments/last_run_2.py", recursive=True)[0]).read())"""
import glob
FINAL, SOLVE, GSM_CAP, HARDEST, WEAK_KIT, DRY_RUN, CLEARER = True, False, 2000, 1000, 5000, False, True
exec(open(glob.glob("/kaggle/input/**/experiments/last_run_2.py", recursive=True)[0].replace("last_run_2", "bigger_run")).read())

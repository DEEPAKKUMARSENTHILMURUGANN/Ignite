# Voting test and error analysis (Kaggle version 8, 24 Dec 2026)
Judged model: Qwen3-1.7B, gold+self+more, trained without blood relations, coding and four Reasoning Gym types. 1,186 local puzzles.
The run was stopped on purpose after the trained model's part, to save GPU time; the untrained 16-vote part was not measured.

| votes | objective | seen | harder | unseen |
|---|---|---|---|---|
| 1 | 0.4249 | 0.5528 | 0.5007 | 0.3083 |
| 4 | 0.4629 | 0.5972 | 0.5263 | 0.3472 |
| 7 | 0.4688 | 0.5944 | 0.5402 | 0.3528 |
| 10 | 0.4788 | 0.5917 | 0.5586 | 0.3639 |
| 13 | 0.4686 | 0.5778 | 0.5408 | 0.3597 |
| 16 | 0.4748 | 0.5972 | 0.5464 | 0.3597 |

Most of the gain comes from the first 4 votes; 7 to 16 votes differ by about 0.01, which is within noise.

Greedy answer wrong / puzzles (no ANSWER line; at least one of 16 answers right):
arith 22/113 (0; 8), blood* 94/120 (1; 42), calendar 69/119 (0; 44), coding* 98/120 (17; 24), direction 19/120 (0; 12),
cube* 47/60 (2; 30), legs* 44/60 (0; 9), syllogism* 22/60 (10; 11), zebra* 40/60 (16; 37), scheduling 80/120 (12; 66),
seating 92/120 (8; 80), series 53/114 (3; 39). (* = type not trained on)

What goes wrong in the printed examples:
- arith: one small addition or subtraction slip, or reading the wrong person off correct balances.
- calendar: long month sums go wrong, or whole months are skipped (July to the next September counted as 89 days).
- direction: one turn applied to the wrong side; the method is right.
- scheduling, seating: a wrong deduction early on, then two people in one seat or a contradiction that is not noticed. The right answer is often among the 16.
- series: the rule is found but the last step uses a wrong square or a wrong sum.
- blood: answers without working through the links. coding: starts guessing rules at random. cube: tracks only the top face.
- legs: missing facts (legs of a lobster or starfish), so voting cannot help. zebra: copies the scheduling style and gets stuck in loops.

# Newer base model, untrained (Kaggle version 9, 24 Dec 2026)
Qwen/Qwen3.5-2B, text part only (`Qwen3_5ForCausalLM`), Apache-2.0, 1,881,825,088 parameters. Same 1,186 puzzles, thinking off.

| votes | objective | seen | harder | unseen | tokens per puzzle |
|---|---|---|---|---|---|
| 1 | 0.2216 | 0.3417 | 0.1969 | 0.1750 | 693 |
| 4 | 0.3008 | 0.4583 | 0.2748 | 0.2347 | 2,864 |

Worse than untrained Qwen3-1.7B (0.333 and 0.397). Long answers that seem to run into the 1,024-token limit are the likely cause
(syllogisms, a yes/no type: 0 of 60 right with one answer); this was not confirmed from the saved answers. With 4 votes it was ahead on coding (0.375).
Version 10 trains it on the gold+self+more judge data to see whether shorter answers fix this.

# Newer base model, trained (Kaggle version 12, 24 Dec 2026)
Qwen3.5-2B text part, gold+self+more judge data, LoRA r16, merged at 1.0; 6,869 s of training on T4 x2. Same 1,186 puzzles, none of the six unseen types trained on.

| votes | objective | seen | harder | unseen | tokens per puzzle |
|---|---|---|---|---|---|
| 1 | 0.4379 | 0.6361 | 0.6226 | 0.2542 | 267 |
| 4 | 0.4841 | 0.6639 | 0.6143 | 0.3194 | 1,083 |

Best 4-vote result so far (Qwen3-1.7B: 0.463 to 0.468). The lead is small and may partly be luck. It is ahead on seen and harder types
and behind on unseen types (0.319 against 0.347 to 0.354). Weak spot: syllogisms (0.067 with one answer, 0.283 with 4 votes).

# Final runs
- Version 7: Qwen3-1.7B, gold+self+more on all types, 16 votes on 1,000 puzzles in 34.7 minutes, 3,147 tokens per puzzle, all answered, VALID. Backup entry.
- Version 13: Qwen3.5-2B, gold+self+more on all types. Started 24 Dec 23:24 IST; finished in 10,182 s. 1,881,825,088 parameters, SHA-256 18c897507bd9e23f447ad9474a5743377a974532565ab5d7d29805d892c53d37. 1,000 puzzles, 16 votes, 32 minutes, 3,329 tokens per puzzle, output valid. This was the planned entry on 25 Dec; the final entry is model E.
- Version 14: exam test (`experiments/exam_test_cell.py`), 480 RiddleBench puzzles, 4 models. Done, 6,742 s of tests.

# Exam test (Kaggle version 14, 25 Dec 2026)
480 RiddleBench puzzles, 120 per type, never trained on. Right answers with 16 votes:

| model | total | blood | coding | seating | series | no answer | tokens per puzzle |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B, our entry | 136 (0.283) | 32 | 31 | 17 | 56 | 33 | 3,746 |
| Qwen3-1.7B untrained | 109 (0.227) | 18 | 31 | 14 | 46 | 36 | 4,035 |
| Qwen3.5-2B untrained | 90 (0.188) | 15 | 13 | 0 | 62 | 323 | 6,689 |

One answer: 0.213, 0.167, 0.098. Blood and coding are multiple choice, so guessing alone would give roughly a quarter there. Our entry loses to
its own untrained base on number series (56 against 62). The backup model was not tested: Kaggle does not attach a second dataset version in a run.

- Version 15: solutions for the extra puzzles by untrained Qwen3-1.7B. Stopped on purpose after 39 minutes (too slow, nothing kept).
- Version 16: teacher Qwen/Qwen3-8B-AWQ crashed on the T4 (illegal memory access in vLLM 0.32); nothing kept.
- Version 17: teacher runs, 6,326 s. Qwen/Qwen3-8B split over both GPUs failed while starting; Qwen/Qwen3-4B (Apache-2.0) worked. Kept only solutions
  that reach the known answer: 982 of 1,190 aptitude questions (929 with the same answer at least twice and most often), 239 of 511 made-up
  operators, 231 of 400 mixed test puzzles. Web of lies ran out of time (only about 1 in 10 right). Cell: `experiments/teacher_cell.py`.
- Next: `teacher_rest_cell.py` (6,800 Reasoning Gym puzzles; 8 types left out where the 4B model is nearly always wrong), then
  `bigger_run.py` against 0.484.
- Version 18: short teacher run (Qwen/Qwen3-4B, 2 tries each) with the last GPU minutes, 1,346 s. Solved 888 of 1,200 Reasoning Gym puzzles
  (1,455 correct solutions). 5,600 puzzles left for `teacher_rest_cell.py`.
- Version 19: cancelled in the queue, used no GPU time; its work moved into version 20.
- Version 20: cancelled in the queue, used no GPU time. It would have trained on BIG-Bench Hard; its files say that the data should never be used for
  training, so BIG-bench and BIG-Bench Hard were dropped.
- Version 21: cancelled in the queue, used no GPU time; replaced by version 22 with more puzzle types.
- Version 22: cancelled in the queue, used no GPU time; version 23 is the same run plus two extra tests in the leftover hours (`experiments/extra_tests.py`):
  merging at 0.7 strength, and a second training with a third of the kit puzzles, so that varied puzzles weigh more. Aim: better unseen types.
- Version 23: one run for everything (`experiments/bigger_run.py`, FINAL = False): Qwen3-4B solves the 7,086 puzzles of `ext/varied.jsonl` (3 tries each)
  and the remaining Reasoning Gym puzzles (2 tries each), then Qwen3.5-2B trains on the kit data plus all correct solutions, then the usual 1,186
  puzzles are scored. A solution is used only if it reaches the known answer; for the 7,086 the same answer must also come up at least twice and most
  often. The logic grids are solved but held out here, because grids are one of the unseen test types. Number to beat: 0.484. Result to be added.
- Compute rule: asked on Discord on 26 Dec 2026 whether registered members may each use their own Kaggle account to prepare training data for the
  one shared model; h4rsh answered at 22:46 IST: "Yeah, that's allowed. We assumed people will use 2-3 accounts." Parts A and B were queued that
  evening by two team members in their own accounts; their GPU hours must be added to the report.
- Version 24: the final training on all types (`experiments/bigger_run.py`, FINAL = True), queued 26 Dec 23:24 IST next to version 23 because Kaggle's
  GPU queue is many hours long (kaggle.com/discussions/product-feedback/766456). It solves the varied puzzles itself. It is used only if version 23
  beats 0.484. The team members' parts are not in it.
- Part C was queued by a team member at about 23:42 IST on 26 Dec. Part D (`make_part_d.py`, 4,400 puzzles, 11 further Reasoning Gym types) was prepared the same night for another
  team member's account. Our answer had to fit the library's answer: 4 button puzzles didn't and were left out.
- Part E (`make_part_e.py`, 3,192 puzzles, 11 further types from SynLogic and Reasoning Gym) prepared on 27 Dec. 6 campsite puzzles whose answer didn't fit ours were left out. With parts C to E the training data could cover up to 100 types.
- Part F (`make_part_f.py`, 4,550 puzzles, 13 types from Udgam Logic Puzzles, CC-BY-4.0) prepared on 27 Dec; all answers that we could work out again were the same as the published ones. Looked at and not used:
  Enigmata-Data (non-commercial licence, and it contains a folder of BIG-bench tasks), K-and-K knights-and-knaves (non-commercial licence), InternBootcamp (licence not confirmed).
- Part G (`make_part_g.py`, 4,599 puzzles, 20 logic types from Procedural Pile, CC-BY-4.0) prepared on 27 Dec. 1,840 answers (8 types) worked out again with no difference; the other 12 types rely on the authors' solver and on the teacher reaching the same answer twice.
- `ext/ready_teacher.jsonl` prepared on 27 Dec: 7,137 GSM8K train problems with worked solutions from Udgam Verified Math Solutions. Needs no teacher run and covers the GSM8K problems of parts A and B. Also found, not used: Beam Verified Reasoning v7 (Apache-2.0, 58 task families, mostly office and IT tasks).
- Kaggle lets each account have two GPU runs at a time. Version 23 needed about 43 minutes for its first 1,600 puzzles (3 tries each), so a part takes about 1.6 seconds per puzzle: A and B 4 hours each, C and D 2, H 3.5, I 2.7.
  First 1,600 puzzles in version 23: 1,088 solved, 951 with the same right answer at least twice. Parts H and I (`make_part_hi.py`) are F+E and G+Beam, to use the two places per account better.
- 27 Dec, about 01:00 IST: parts A and B were cancelled in the queue (no GPU used). Queued instead by the team members in their own accounts: C and H (first member), D and I (second member).
- Part J (`make_part_j.py`, 4,480 puzzles, 56 more types, 80 each) prepared on 27 Dec at the owner's request; up to 199 types in all. 367 answers worked out again; 11 set puzzles whose answer text differed from ours were left out. The other answers rely on the authors' programs.
- Part J made stronger on 27 Dec: 57 more logic and aptitude types in front (`make_part_j_more.py`), 11,320 puzzles and 113 types in all, about 5 GPU hours for the teacher. Left out: Test of Time (its authors forbid training on it), StepGame (known template mistakes), a set of synthetic Indian reasoning puzzles (rounding mistakes), LogicBench dilemma and whom-to-believe questions (wrong answers found while reading samples), NLGraph Hamilton paths (every answer is Yes).

# Version 23, the comparison run with more puzzle types (finished 27 Dec 2026)
32,733 s in all. Teacher: 4,864 of 7,086 varied puzzles solved (4,221 agreed), 3,187 of 4,500 Reasoning Gym puzzles; the last batch was skipped for time. Training: 17,994 kit-type
rows and 12,254 teacher solutions, 8,842 s. Same 1,186 test puzzles as before, the held-out types not trained on. 1,881,825,088 parameters, SHA-256 of the judged model 68388720b03d410fdf00da62ce59f13845717ff39adcf82d28563c425a34f07e.

| model | votes | objective | seen | harder | unseen | tokens per puzzle |
|---|---|---|---|---|---|---|
| version 12 (before) | 4 | 0.4841 | 0.6639 | 0.6143 | 0.3194 | 1,083 |
| **version 23, more types** | 1 | 0.5346 | 0.6806 | 0.7389 | 0.3500 | 261 |
| **version 23, more types** | 4 | **0.5919** | 0.7056 | 0.7524 | 0.4333 | 1,015 |
| same, merged at 0.7 | 4 | 0.5548 | 0.6806 | 0.5787 | 0.4611 | |
| a third of the kit puzzles | 4 | 0.5424 | 0.6639 | 0.5661 | 0.4514 | |

Unseen types, 4 votes: syllogism .867, zebra .633, cube rotation .350, leg counting .350, blood .242, coding .158 (the last two are trained on in the final model).
Weak trained types: seating .533 (harder .650), scheduling .550 (.650), calendar .583 (.661). The plain recipe wins, so version 24 (same recipe, all types) is worth finishing.
- Next: `experiments/last_run.py`, the version 23 recipe on every type plus the team members' solved parts (C, D, H, I, J), at most 3,000 of the ready maths solutions, and 1,000 difficulty-5
  puzzles each of blood relations, directions, scheduling and seating. Nothing is solved again. About 5 hours if all parts come (0.29 s per training row in version 23).
- Parts D and I came back on 27 Dec: D 1,752 usable of 4,400 (futoshiki 0 of 400), I 1,516 usable of 6,032 tried, no wrong rows. Two of I's five batches are missing: the kit's normalize_answer stops on numbers of more than 28 digits, and such a model answer very likely ended those batches (self_data.py now skips it). J is split: its first 7,000 puzzles stay part J, the rest and the lost batches become part K (`make_part_k.py`).
- 27 Dec: 8 whole types of parts C, D, H and I are kept out of the last training (`make_fresh.py`, `ext/fresh.jsonl`, 40 puzzles each), so the last model also has a score on types it never saw. Versions 13, 23 and 24 and the untrained model never trained on them either, so all can be compared. The four RiddleBench kinds (blood, coding, seating, series) are all in the training types, so that test measures new questions, not new types. Cost: 500 of the 4,200 usable solutions of C, D and I, plus balance scales from H.
- 27 Dec: `experiments/last_test.py` written: every model answers the same 1,986 puzzles (1,186 test, 320 of the 8 new types, the same 480 exam puzzles as in version 14) with up to 24 votes; this is also the time check, and it can try short general tips in the prompt that are the same for every puzzle. Not run yet. `solve.py` now ignores answers with 25 or more digits in a row when voting, because the kit's scorer stops with an error on them.
- Parts C and H came back on 27 Dec: C 932 usable of 4,121, H 3,968 usable of 7,742, no wrong rows and no missing batches. C, D, H and I together: 8,168 usable solutions.
- GPU hours shown by Kaggle on 27 Dec about 09:30 IST: owner 16:22 (version 24 still running), first member 10:05 (parts C and H), second member 8:58 (parts D and I); J and K still to run.
- Dates read on Unstop on 27 Dec 09:40 IST (page last updated 24 Dec): dry run 28 Dec 11:00 PM IST, deadline 29 Dec 11:59 PM IST. Unstop and the problem statement differ on the video (3-5 min / at most 3), the repository (public / private until the deadline) and the finale (8-10 Jan / 9-11 Jan); the owner is asking the organisers.

# Version 24, the version 23 recipe on all 67 types (finished 27 Dec 2026)
28,407 s in all. 23,994 kit-type rows and 13,427 teacher solutions, training 11,040 s, loss 0.107. 1,881,825,088 parameters, SHA-256
33d9004ea6ce8b1efd9966670daf76c02f52c8c3155073121a9638850e9778b6. 1,000 practice puzzles, 16 votes, 31 minutes on 2 T4, 2,945 tokens per puzzle, all answered, VALID.
Not scored yet: `experiments/last_test.py`. One T4 would need about twice as long, so solve.py's 95-minute limit may stop at about 12 votes for 2,000 puzzles there.
- Next: `last_run.py` with parts C, D, H and I (27,994 kit-type rows, 10,506 new solutions without version 24's), then once more with J and K if they are ready in time.
- Version 25: last_run.py with parts C, D, H and I on top of version 24's solutions, queued 27 Dec 12:25 IST.
- Training 2 planned (`experiments/last_run_2.py`): parts J and K, and 5,000 instead of 2,000 kit puzzles for blood, calendar, coding, scheduling and seating (43,000 kit-type rows in all, none of them a test puzzle), school maths capped at 2,000, no dry run inside the run. Reason: in version 23 a third of the kit puzzles cut the harder split from 0.752 to 0.566. About 6.5 GPU hours.

## V23 errors, clearer solutions, sure-weighted votes (27 Dec)
- V23, 4 votes: 0.5919 (seen .706, harder .752, unseen .433). If every puzzle with at least one right try were won: 0.728.
- Reading the wrong answers: arithmetic and look-ahead steps skipped in one jump, as in the kit solutions. `clearer.py` writes these steps out (training data only): 13,854 of 43,000 kit rows, 0 answers changed, longest kept below ~850 estimated tokens.
- Vote rules tried on V23's 4 answers: plain .5919, greedy x1.5 .5919, greedy x2.1 .5836, shortest +0.3 .5968, longest +0.3 .5899, cut-off answers x0.3 .5919. All within noise, so none is adopted.
- `solve.py` now logs each answer's mean token log-probability; `last_test.py` compares plain and sure-weighted votes on it. solve.py itself still counts plain votes.
- Version 25 (Training 1) was cancelled in the queue, 0 GPU hours; Training 2 replaces it.
- Part J came back on 27 Dec, 13:02 IST: 7,000 tried, 4,557 solved, 3,815 usable (same right answer at least twice), 0 wrong rows. C, D, H, I and J together: 11,983 usable.
- `plain_ending` in clearer.py: every teacher solution now ends in the plain line "ANSWER: <known answer>" (half of them had bold or heading marks). 22,113 of 22,121 rows; no answer changed.
- `clearer.py` now also covers letter codes: letter positions next to every moved letter, shifts and letter sums written out (3,337 of 6,000 coding rows; every number checked by a second script, 0 wrong; longest about 460 estimated tokens).
- `hard_pool.py` (at the owner's request, "train the low votes"): inside Training 2, version 24's model first answers 14,406 fresh kit-type puzzles twice; those missed at least once join the training data with their correct solution. None is a test puzzle. If this step fails, training goes on without it. Expected extra: about 1 hour of solving and half an hour of training, so about 8.2 hours for the whole run.
- Training 3 (`experiments/last_run_3.py`) prepared for a team member's account: same data, a mix aimed at new types, seed 1; `average.py` averages two trained models (same parameter count) and `last_test.py` can test the average. Waiting for the organisers' answer on submitting a model trained in a team member's account.
- Part K came back on 27 Dec, 14:21 IST: two of its four batches gave nothing (each ran for an hour and then stopped without a file; the same 3,000 puzzles were lost in part I. The long-number error was fixed in this version, so the cause is something else and not known). 3,000 tried with results, 1,919 solved, 1,594 usable, 0 wrong rows. Not repeated: the team members' hours go to training 3 and the final test. C, D, H, I, J and K together: 13,577 usable.
- Data step of training 2 tried out without a GPU on the final files: 42,994 kit-type rows (17,191 rewritten), 14,915 solutions from parts C to K and the ready maths set, version 24's 13,427 come on top; 0 rows of the 8 fresh types, 0 test puzzles.
- Cause of the lost batches found in the log of part K (27 Dec, 14:30 IST): the kit's extract_answer stops with an IndexError when an answer line is empty ("ANSWER: " and nothing after it). Lost: 4,320 of part K's 7,320 puzzles (batches 0, 1500 and 6000), not 3,000. **solve.py had the same bug: one such answer would have stopped the final run without predictions.** Fixed in solve.py and self_data.py; on 200,000 random texts the fixed version never stops and gives the kit's result wherever the kit gives one. self_data.py now also keeps the raw answers until the checking is done.
- Versions 25 and 26 were cancelled in the queue (0 GPU hours); version 26 because of this bug. The lost puzzles (`ext/lost.jsonl`, 4,026 without the fresh types) are solved again inside training 3.
- Version 27: Training 2 (called Training A with the owner; Training 3 is Training B) with puzzle-model version 9 (fixed code), queued 27 Dec 14:36 IST. The new steps were run once without a GPU before the start, with a stand-in for the model that also gives empty and very long answers. Expected 8.2 to 8.6 hours; 16:59 of the 30 weekly hours were used before.

## Training B queued (27 Dec, 14:50 IST)

Runs on Pravinthaa's Kaggle account (own notebook, Version 1, GPU T4 x2) with `experiments/last_run_3.py`. Inputs: puzzle-model v9 and puzzle-model-comparison-run v7, shared view-only. Its GPU hours count in the report. Its model may be submitted only if the organisers say yes.

## Organisers' answer, 27 December 2026, 16:26 IST (h4rsh, Discord)

"Submission should be on unstop. Also, the dry run is dropped. And keep the GitHub repo private until the deadline. Past the deadline, make it public so that we can access it." Not answered yet: submitting a model trained on a team member's account, deadline, video length.

Training A at 18:35 IST: 7,847 s in, loss about 0.11, 14% of the epoch, no errors; expected total about 8.8 h.

Training A, hard-pool step: version 24's model missed 6,354 of 14,406 fresh kit-type puzzles at least once in two tries (60 minutes); most were coding, scheduling, seating and calendar. Training data: 76,651 rows, 31.7 million tokens, 113 rows left out as too long.

## New set with written-out steps, 27 December (for Training C)

`ext/steps.jsonl`, 5,510 puzzles of 19 kinds, already solved step by step, so it costs no GPU hours for solving. 4,810 from SLM-Synthetic-Reasoning (CC0-1.0), 700 house puzzles from the logic grid pool (CC-BY-4.0). `make_part_l.py` worked out every answer again from the question alone; no real difference found (questions that it can't read are left out). House puzzles whose solution guesses ("ruled out") are left out. Looked at and not used: sudoku/sokoban traces (too long or no single short answer), a second Reasoning Gym pool (same types), an Indian finance question set (answers written by a model, no short key).

### Check of all data for Training C, 27 December (no GPU used)

Put together as in the real run (with a stand-in for the hard-pool answers): 52,698 kit-type rows and about 19,000 solutions of 190 types (V24's own solutions come on top).
- Every final answer equals the known answer; one solution was unreadable and is left out. No question has two different answers. No test puzzle in the training data, also not with other spacing or capitals.
- `sums.py` reads every plain calculation in the solutions: 0 wrong ones in 52,698 kit-type rows, about 20 in the teacher solutions (right answer, wrong sum on the way); those are now left out.
- `check_data.py` on 9,741 newly generated hard puzzles: 0 wrong. The organisers' own puzzles use some wordings that this check can't read; their published answers are kept.
- 26 of the types had fewer than 20 solutions.
- `ext/probe.jsonl` (20 puzzles of each of the 19 new kinds) stays out of training; `last_test.py` scores models A and B on it before Training C.

## Where version 23 loses points, and what Training C does about it (27 December)

| Finding in the logs | Change |
|---|---|
| Starter-kit types ("seen", 4 tries): a right answer is among the tries for 86%, the vote wins 71%. Harder split 83% and 75%, unseen 58% and 43% | Self-check (`check.py`, `solve.py --check 1`): the same model learns to say if a solution is right; its yes counts in the vote |
| Seating .53, scheduling .55, calendar .58 on the organisers' puzzles, worse than on our own harder ones (.65) | All organisers' puzzles of the weak types, not 5,000 of 6,250 |
| Wrong step inside a list ("seats 2 and 4 would break clue 1"), one wrong sum, one day too many | `clearer.py` (in Trainings A and B already), `ext/steps.jsonl` |
| More kit puzzles raise seen and harder, fewer raise unseen (version 23 against its one-third variant: .752/.433 and .566/.451) | C trains the better of A and B further instead of starting from Qwen, with old rows mixed in, so old and new both stay |
| 7 to 16 votes differ by about .01 | No more hours for extra votes; the vote's weights instead |

Continued training, simulated without a GPU: about 22,400 kit-type rows (up to 7,800 missed ones, 8,100 unseen, 6,400 old), 13,400 solutions, 5,000 checks. Expected about 5.5 hours instead of 9 to 10.
The self-check is used in the entry only if the final test shows a gain. Checks are logged in generations.jsonl as generations of one token. No label was wrong among the 5,000 practice checks built from stand-in answers.

### Hard pool of Training C made bigger, first test on a third account (27 December, evening)
- The hard pool only had fresh puzzles of difficulty 4 and 5, while the errors of version 23 are at difficulty 2 and 3 too (calendar, seating, scheduling). `hard_pool.py --more 1200` adds 8,904 of them for the weak types: 23,536 instead of about 14,600. `check_data.py` worked all 8,904 out again: 0 wrong, 0 duplicates.
- Version 23, unseen: blood relations (.24) and coding (.16) were kept out on purpose and are trained on since version 24; the four other types reach .55.
- Marks such as "White**" (353 of 4,744 answers) cost nothing: the vote and the scorer both ignore them.
- `experiments/test_cell_1.py`: version 24 with 8 votes, the untrained model on the 8 new types, one general tip in the prompt, and temperature 1.0 instead of 0.6. About 1.7 GPU hours. What wins is used for all later models.

## Training A froze, 27 December
- Version 27 (Training A) froze at step 2,570 of 6,382: from 14,540 s on, single steps took 14, 42, 91, 180 s, and after 15,533 s none ended (GPU 1's all-reduce timed out after 30 minutes, then the watchdog hung as well). Noticed at 23:28 IST and stopped after 7.1 hours; about 3 hours of these were lost to the freeze, and nothing could be saved. The cause is not known: no error came before it, and version 24 ran 3,000 steps with the same code. Owner's hours: 24:05 of 30 used.
- `experiments/bigger_run.py` now watches the training: every step leaves a sign of life; after 4 minutes without one, everything is killed and training goes on from the last checkpoint (every 200 steps). Free memory is printed every 200 steps, the token lists take much less memory, and training can end by itself at a set time (`STOP_MINUTES`). Tried on a tiny model on two processes: stopped by force at step 7, restarted from checkpoint 6, finished; the time limit ended both processes at step 20.
- Training B (first member's account) finished after 20,055 s.
- `experiments/last_run_5.py` (called A2) replaces Training A: Training C's recipe from version 24's model, at most 285 minutes.

## Why Trainings A and B broke, 28 December
- Training B: the log ends with exit code -9 (killed by the system) at step 2,239 of 4,698, after steps had become slower (4 to 26 s): the computer's memory was full. "Successfully ran" on Kaggle only means that the notebook ended. Training A shows the same slowdown before it froze at step 2,570, so the same cause is very likely; not proven. What fills the memory is not known yet; free memory is now printed every 200 steps.
- `train_sft.py --min-free 4`: with less than 4 GB left, all processes save a checkpoint at the same step and stop, and `guarded` in bigger_run.py starts them again with empty memory.
- `experiments/resume_run.py`: goes on with a broken run from its last checkpoint. Tried on a tiny model: broken at step 12 of 20 and resumed, the result was identical to a run without a break (largest difference 0.0). Used for Training B from step 2,200.

## Test 1 of version 24 (28 Dec, 1,986 puzzles, 2 x T4)
| model | votes | temperature | our objective | seen | harder | other types (V24 trained on them) | 8 new types | RiddleBench |
|---|---|---|---|---|---|---|---|---|
| V24 | 1 | 0.6 | .700 | .725 | .774 | .632 | .284 | .188 |
| V24 | 4 | 0.6 | .729 | .742 | .782 | .683 | .369 | .246 |
| V24 | 8 | 0.6 | .744 | .761 | .779 | .707 | .397 | .306 |
| V24 | 4 | 1.0 | .742 | .769 | .770 | .701 | .388 | .271 |
| V24 + tip in the prompt | 4 | 0.6 | .628 | .661 | .579 | .643 | .391 | .292 |
| untrained | 4 | 0.6 | - | - | - | - | .400 | - |

- .744 is not a score on new types. With the 8 new types as the unseen part, 8 votes give .761^.3 x .779^.3 x .397^.4 = .591.
- Training did not raise the 8 new types: .397 with 8 votes (.369 with 4) against .400 untrained with 4.
- A tip in the prompt hurts. Weighting sure answers does not help. Temperature 1.0 is level with or better than 0.6 at 4 votes (small difference).
- 8 votes took 56 minutes on two T4s for 1,986 puzzles.
- Next: test_cell_2.py mixes V24 with the untrained weights (6/7 and 3/4 of V24), 4 votes at temperature 1.0, compared with the .742 / .388 row.

## Version 29 (A2), trained on from version 24 (28 Dec)
`last_run_5.py`, 17,178 s in all. Hard pool: V24 missed 5,499 of 12,000 fresh kit-type puzzles. 48,156 rows (21.3 million tokens), 5,000 of them yes/no checks. Stopped by its own time limit at step 2,470 of 4,199 (59%), mean loss 0.104; the memory restart worked. 1,881,825,088 parameters, SHA-256 ea447d4077e117556d3c008ae66d88836e2692c1bb20780b39aba3c8695907c1. Test: `experiments/test_cell_3.py`.

## Test 2: version 24 mixed with the untrained weights (4 votes, temperature 1.0)
| share of V24 | our objective | seen | harder | 8 new types | contest formula with the new types as unseen |
|---|---|---|---|---|---|
| 100% (test 1) | .742 | .769 | .770 | .388 | .585 |
| 86% | .718 | .747 | .722 | .431 | .594 |
| 75% | .683 | .692 | .687 | .431 | .571 |

New types rise a little (320 puzzles, so about .03 either way is chance), seen and harder types fall. No clear gain.

## Training B, second half (28 Dec)
Continued at step 2,200 of 4,698 and finished, 11,017 s. Saved and restarted by itself once when memory ran low. 27,994 kit rows, 28,696 solutions, 1,881,825,088 parameters, SHA-256 01be045fe8480471e6c71aa1e87a4098c7c131e3e84fbee4460c2063cf231f37. Test: `experiments/test_cell_4.py` (alone, and averaged with version 29).

### Test of version 29 (A2), 28 Dec, 4 votes, temperature 1.0
| model | our objective | seen | harder | types V24 trained on | 8 new types | RiddleBench | contest formula with the new types as unseen |
|---|---|---|---|---|---|---|---|
| V24 | .742 | .769 | .770 | .701 | .388 | .271 | .585 |
| A2 | .718 | .756 | .721 | .689 | .416 | .296 | .587 |
| A2 + self-check | .724 | .758 | .732 | .693 | .397 | .306 | .579 |

No gain over V24: the differences are within chance, only harder types look a little worse. The 19 kinds with written-out steps (380 unseen puzzles) reach .858, .895 with self-check, so those kinds are learned; that does not carry over to other new types. Self-check took 285 s for 1,986 puzzles.

Organisers, 28 December 2026, 14:25 IST (h4rsh, Discord): "The dry run has been dropped." (second confirmation; Unstop still lists it for 28 December 11 PM IST).

## Test of training B, 28 Dec (4 votes, temperature 1.0)
| model | our objective | seen | harder | 8 new types | RiddleBench | contest formula with the new types as unseen |
|---|---|---|---|---|---|---|
| B | .728 | .739 | .768 | .469 | .279 | .623 |
| A2 and B averaged | .737 | .778 | .740 | .441 | .296 | .610 |

B (190 types, fewer kit puzzles, no school-maths surplus) is the first model above the untrained one (.400) on new types. The 19 kinds with written-out steps, which B never saw: .766. So more types do help new types; more puzzles of known types (A2) don't.
Plan for the night: `experiments/wide_run.py` (training D: B's data, another seed, plus the 19 kinds) to average with B; `experiments/night_test_b.py` (practice run on one GPU and 16 votes for B).

## 29 December, morning
- Training D finished (20,583 s, one automatic restart at step 1,820, loss 0.109, 1,881,825,088 parameters, SHA-256 1080fef4...): 27,994 kit rows and 33,826 solutions, 260 type names.
- B with 4 / 8 / 16 votes at temperature 1.0 (new run): seen .744/.767/.756, harder .771/.786/.785, new types .481/.500/.506, RiddleBench .275/.308/.327, estimate .632/.651/.651.
- Practice run of B on one GPU: valid files, 45.2 minutes, but 1 answer per puzzle only. Cause: solve.py ignored the choice of GPU made outside, so it shared one GPU with the test beside it; vLLM found too little memory ("max_num_seqs (256) exceeds available Mamba cache blocks (213)") and one of the two runs stopped or fell back to the slow engine. The temperature 0.6 test failed for the same reason.
- solve.py now keeps the outside choice of GPU, retries vLLM with 128 and 64 puzzles at once, uses a smaller last round when a full one does not fit, and samples at temperature 1.0 by default.
- Small training E prepared at the owner's request (`experiments/small_run.py`): from B and D averaged, 3,000 new kit-type puzzles (375 per type, difficulty 1 to 5, all checked again) plus 3,000 old solutions of the other types, learning rate 5e-5, then the usual test. It replaces nothing unless it scores better than its starting point.
- The 6,000 candidates for training E were solved again before use, all from the question text: `check_data.py` (blood, direction, scheduling, seating) and the new `experiments/resolve_kit.py` (arithmetic, calendar, coding, series). No wrong answer. 12 (4 coding, 8 series) are left out because a second simple rule fits as well. The run stops if the puzzles are not exactly the checked ones.
- Organisers, 29 December 2026, 10:22 IST (h4rsh, Discord), on our questions: a model trained on a teammate's account, or an average of two such models, "is completely fine as long as you provide (for averaging) both runs' logs and the averaging script/code". The video "should be under 3 minutes". The submission guidelines on Unstop will be clarified after the coordinator confirms them. Logs of B and D are in `logs/`, the averaging script is `average.py`.
- 10:00 IST: the first start of the final comparison stopped after 18 s: copying the cell from the file page had removed the indentation. The cells are now packed (`experiments/pack_cell.py`) and check themselves.
- Practice run of B and D averaged with the corrected solve.py on ONE T4: 1,000 practice puzzles, 16 votes, 57.3 minutes, both files valid. SHA-256 of the averaged weights d38eb93a8e954dc78beade236bcefc6ad3eea1ebda1c64eeee2e961b208cc7b1.
- B and D averaged on our test (temperature 1.0): 4 / 8 / 16 votes: seen .767/.778/.792, harder .786/.821/.812, new types .438/.475/.509, RiddleBench .292/.317/.356.
- Training E (small_run.py, from B and D averaged; 3,000 new checked kit-type puzzles and 3,000 old solutions, 5,981 rows after the length limit, 534 steps, 38 minutes, SHA-256 of the merged weights 2397b591e413e3fe859a4fd3be261a85b09200f607040f14f5c6f72740aeb2c7). Our test, 4 votes: seen .778, harder .806, new types .472, RiddleBench .298, estimate .644 (B and D averaged with 4 votes: .617).
- Comparison on Pravinthaa's account (4 votes): D .756/.795/.419, estimate 0.606; B and D averaged .767/.791/.441, estimate 0.62. Reading and averaging the two weight files took 2 h 55 min there (20 min on the other account), so the run took over 4 hours.
- Model E, second test with 12 votes (the first 4 are the same answers as in its first test): 8 votes: seen .783, harder .821, new types .503, RiddleBench .335, estimate .665 (B and D averaged: .649). E is the entry.
- Model E with 12 votes (scored by `experiments/final_package.py` from the saved answers): seen .789, harder .832, new types .519, RiddleBench .340, estimate .678. New types: balance scale .975, logic questions .875, goods exchange .80, coreference .60, quantum lock .325, elevator .225, rectangles .175, Bayesian .175.

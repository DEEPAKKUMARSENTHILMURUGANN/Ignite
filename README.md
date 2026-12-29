# Small Brain, Big Reasoning: our entry

A 1.88-billion-parameter model that solves logic and aptitude puzzles offline: the text part of Qwen3.5-2B, fine-tuned on checked solutions of about 190 puzzle types.

## Key results
- **0.678** on our estimate of the contest score, with 12 votes. This is our own test of 1,986 puzzles, not the organisers' test.
- **New puzzle types: 0.519**, against 0.400 for the untrained model (4 votes). No model of ours was trained on these 8 types.
- **RiddleBench exam questions: 0.340**, against 0.188 for the untrained model, which even had 16 votes. Never used for training.
- **Time: 57 minutes** for 1,000 puzzles with 16 votes on one Tesla T4, measured with the average of B and D, which has the same size. The limit is 120 minutes.

**Main finding: variety beats volume.** More puzzles of known types did not help on new types; many different types did.

**Wrong answers in public data.** We checked answers with our own code. Of 564 made-up operator puzzles from SynLogic that we could read, 43 did not match our exact calculation. We also found wrong labels in AQuA-RAT and Reasoning Gym, and left these puzzles out or corrected them (see "Data problems found").

## Final model
We submit **model E**: the average of our two best trainings (B and D), trained 38 minutes more on 3,000 new checked puzzles and 3,000 old solutions. With the same number of votes it was level with or ahead of that average on seen, harder and new types (0.644 against 0.617 with 4 votes, 0.665 against 0.649 with 8). With 12 votes it reached 0.678. The lead is small and could partly be chance.

- Parameters: 1,881,825,088 (limit 2.0 billion)
- SHA-256 of `weights/base/model.safetensors`: `2397b591e413e3fe859a4fd3be261a85b09200f607040f14f5c6f72740aeb2c7`
- Weights and training data: [https://www.kaggle.com/datasets/ahamedshalmanh/small-brain-big-reasoning-final](https://www.kaggle.com/datasets/ahamedshalmanh/small-brain-big-reasoning-final) (version 1)

## Set up and answer puzzles
Needs Python 3.14 and one NVIDIA GPU. After setup it runs offline and uses no API keys or environment variables.
1. `pip install -r requirements.txt`
2. Download the weights from the link above and put the folder `weights` next to `solve.py`, so that `weights/base/model.safetensors` exists.
3. `python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/`

It writes `predictions.csv`, `generations.jsonl` and `run_info.json`. It starts no new voting round that would end after 95 minutes.

## Approach
1. **Puzzles of the organisers' types**: kit puzzles and harder ones from `puzzlegen/`. `clearer.py` spells out skipped steps in the solutions and recomputes each step it adds.
2. **Puzzles of other types** from public collections (table below). Qwen3-4B writes solutions; only those that reach the known answer are kept.
3. **Checks**: answers are worked out again with separate code wherever a program can read the question (`check_data.py`, `check_rg.py`, `ext_checks.py`).
4. **LoRA fine-tuning** (`train_sft.py`), merged at full strength (`merge.py`). Two models, B and D, are trained with different seeds and **averaged** (`average.py`).
5. **Voting** (`solve.py`): one greedy answer and sampled ones at temperature 1.0, then a plain majority. The puzzle text only goes to the model: no solver, code execution, search or lookup.

## Reproduce the weights
All training ran on free Kaggle GPUs (T4 x2). Make a private Kaggle dataset from this repository, with the starter kit in the folder `kit/`. Each step is one notebook cell:

| Step | Cell | Inputs | GPU time |
|---|---|---|---|
| 1. Solutions for the public puzzles | `experiments/solve_part.py`, `experiments/bigger_run.py` | this dataset | see `NOTES_votes.md` |
| 2. Model B | `experiments/last_run_3.py`; if it stops, `experiments/resume_run.py` continues | this dataset, output of step 1 | 8.6 h |
| 3. Model D | `experiments/wide_run.py` | this dataset, output of step 2 | 5.7 h |
| 4. Average of B and D | made by step 5 with `average.py` | outputs of steps 2 and 3 | none |
| 5. Model E | `experiments/small_run.py` | this dataset, outputs of steps 2 and 3 | 1.7 h with setup and test |
| 6. Final package | `experiments/final_package.py` | this dataset, outputs of steps 2, 3 and 5 | none |

The exact puzzles and solutions each model was trained on are in `training_data/` next to the weights, so step 1 can be skipped. Settings, seeds, loss logs, run times and hashes: `logs/README.md`. Training on GPUs is not exact to the last bit, so a repeated run gives nearly the same weights, not the same hash. Averaging gives the same hash each time.

## Files from the organisers
`evaluate.py` and `validate.py` are unchanged. `solve.py` and `train_sft.py` are extended from the starter kit versions.

## Datasets, models and licences
Which data each model used:
- **Version 24** (own account): kit and harder puzzles of all types, plus correct solutions for the 67 types of `rg/`, `ext/varied.jsonl`, `ext/aptitude.jsonl`, `ext/synlogic.jsonl` and parts A and B, written by Qwen3-4B or the untrained base model.
- **Training B** (Pravinthaa's account): the same, plus the usable solutions of parts C, D, H, I, J and K and `ext/ready_teacher.jsonl`. About 190 types.
- **Training D** (Ahamed's account): the data of training B plus `ext/steps.jsonl`, with another random seed. `experiments/wide_run.py`.
- **Training E** (Ahamed's account, `experiments/small_run.py`): continued from the average of B and D (`average.py`) with 3,000 new checked puzzles of the eight kit types and 3,000 old solutions of the other types, learning rate 5e-5, 534 steps, 38 minutes.
- **Version 29** (own account, continued from version 24): also a hard pool of kit types, `ext/steps.jsonl` and the self-check examples.

| Item | Source | Licence |
|---|---|---|
| Qwen3.5-2B, text part | Qwen, Hugging Face | Apache-2.0 |
| Qwen3-1.7B | Qwen, Hugging Face | Apache-2.0 |
| train / dev / dev_unlabeled | organisers' starter kit | not stated in the kit; do not redistribute |
| Harder puzzles, difficulty 4-5 | `puzzlegen/`, our own generator | ours |
| Extra puzzle types, `rg/` | Reasoning Gym 0.1.25, github.com/open-thought/reasoning-gym; made by `make_rg.py` | Apache-2.0 |
| `ext/synlogic.jsonl` (1,319 puzzles, 3 types) | SynLogic, huggingface.co/datasets/MiniMaxAI/SynLogic; picked by `make_ext.py` | MIT |
| `ext/aptitude.jsonl` (1,200 real aptitude questions) | AQuA-RAT, huggingface.co/datasets/deepmind/aqua_rat; picked and checked by `make_aqua.py` | Apache-2.0 |
| `ext/varied.jsonl`: 16 more puzzle types (2,560 puzzles) | Reasoning Gym 0.1.25; made by `make_more.py` | Apache-2.0 |
| `ext/varied.jsonl`: 526 logic grids, 400 bracket errors (each bracket answer checked again) | SynLogic, huggingface.co/datasets/MiniMaxAI/SynLogic | MIT |
| `ext/varied.jsonl`: 2,600 more aptitude questions, checked like the first 1,200 | AQuA-RAT, huggingface.co/datasets/deepmind/aqua_rat | Apache-2.0 |
| `ext/varied.jsonl`: 1,000 word problems | GSM8K train, github.com/openai/grade-school-math (fixed commit) | MIT |
| `ext/part_A.jsonl`, `ext/part_B.jsonl`: 18,058 more puzzles of the same kinds (28 + 16 Reasoning Gym types, GSM8K train, brackets), to be solved by team members with `experiments/solve_part.py` | Reasoning Gym 0.1.25, GSM8K, SynLogic; made by `make_parts.py` | Apache-2.0, MIT, MIT |
| `ext/part_C.jsonl`: 4,121 puzzles of 11 further types | Reasoning Gym 0.1.25 (6 types), SynLogic (5 types); made by `make_part_c.py` | Apache-2.0, MIT |
| `ext/part_D.jsonl`: 4,400 puzzles of 11 further types (4x4 grids, matrices, paths, anagram groups, button presses) | Reasoning Gym 0.1.25; each question asks for one part of the answer, worked out again by `make_part_d.py`; only puzzles with a single solution | Apache-2.0 |
| `ext/part_E.jsonl`: 3,192 puzzles of 11 further types | SynLogic (7 types), Reasoning Gym 0.1.25 (4 types); each answer worked out again by `make_part_e.py`; only puzzles whose asked part is certain | MIT, Apache-2.0 |
| `ext/part_F.jsonl`: 4,550 puzzles of 13 further types (ages, overlapping groups, clock angles, schedules, routes and more) | Udgam Logic Puzzles by Udgam Labs, huggingface.co/datasets/udgamlabs/logic-puzzles; every answer worked out again by `make_part_f.py` | CC-BY-4.0 |
| `ext/part_G.jsonl`: 4,599 puzzles of 20 further logic types | Procedural Pile, huggingface.co/datasets/reasoning-core/procedural-pile (arXiv 2608.05148); `make_part_g.py` worked out the answers of 8 types again, the other 12 keep the published answer | CC-BY-4.0 |
| `ext/part_H.jsonl` (parts F and E together) and `ext/part_I.jsonl` (part G plus 1,433 puzzles of 10 further types) | The 10 types: Beam Verified Reasoning v7 by Marshoot Lab, huggingface.co/datasets/MarshootLab/beam-verified-reasoning-traces; made by `make_part_hi.py` | Apache-2.0 |
| `ext/part_J.jsonl`: 11,320 puzzles, 113 further types; first part: 6,840 puzzles of 57 types, 120 each | Mathematics Dataset (DeepMind; copy at midwestern-simulation/that-one-google-math-dataset), bAbI tasks (Meta; copy at RawthiL/babi_tasks), bAbI-steps (PNYX/babisteps), NLGraph (SadatHossain01/NLGraph-Deluxe), RuleTaker (tasksource/ruletaker), LogicBench (cogint/LogicBench-v1.0); made by `make_part_j_more.py`; 5,391 answers worked out again, puzzles that differ left out | Apache-2.0, CC-BY-3.0, MIT, Apache-2.0, Apache-2.0, MIT |
| second part of `ext/part_J.jsonl`: 4,480 puzzles of 56 types, 80 each | 26 types from Procedural Pile, 30 from Beam Verified Reasoning v7; made by `make_part_j.py`; 367 answers worked out again, the rest keep the published answer | CC-BY-4.0, Apache-2.0 |
| `ext/part_K.jsonl` (7,320 puzzles) and `ext/lost.jsonl` (4,320 of them): no new puzzles, only those of parts I and J that a stopped run had left unsolved; made by `make_part_k.py` | same sources as parts I and J | same licences as parts I and J |
| `ext/steps.jsonl`: 5,130 puzzles of 19 kinds, and `ext/probe.jsonl`: 380 more of the same kinds, only for testing with every step written out (percentages, ages, work rate, trains, house grids and more); every answer worked out again by `make_part_l.py` | SLM-Synthetic-Reasoning, huggingface.co/datasets/wren6991/SLM-Synthetic-Reasoning (4,810 puzzles); logic grid pool, huggingface.co/datasets/Emulated-Inc/logic-grid-puzzles-training-pool (700 puzzles, its rule-generated part) | CC0-1.0, CC-BY-4.0 |
| `ext/ready_teacher.jsonl`: 7,137 maths word problems with a solution written by gpt-oss-120b, the last answer and plain sums checked again by `make_ready.py` | Udgam Verified Math Solutions, huggingface.co/datasets/udgamlabs/verified-math-solutions; problems from GSM8K train | Apache-2.0, MIT |
| Writes solutions for the extra puzzles, never used to answer the test | Qwen/Qwen3-4B | Apache-2.0 |
| Extra test only: `ext/exam.jsonl` (1,599 exam puzzles) | RiddleBench, huggingface.co/datasets/ai4bharat/RiddleBench | "cc" on the dataset page, CC0 in the paper; never trained on |
| Self-generated solutions | sampled from Qwen3-1.7B | from an Apache-2.0 model |

## Data problems found
- AQuA-RAT marks wrong options on some questions. `make_aqua.py` keeps a question only if the sums in its explanation are right and lead to the marked number. A few wrong ones still pass (3 of 25 looked at by hand), so only questions where the untrained model reaches the same number at least twice in 8 tries, and more often than any other number, will be trained on.
- Reasoning Gym 0.1.25 marks some invalid syllogisms as valid. `make_rg.py` works those answers out again by checking all small cases.
- True/False Reasoning Gym sets are left out: a lucky guess would pass the correctness filter with wrong reasoning.
- SynLogic has wrong answers: of its made-up operator puzzles that we could read, about 1 in 13 (43 of 564) didn't match our own exact calculation. `make_ext.py` keeps only puzzles whose answer `ext_checks.py` or a full search confirms: 521 operator, 356 cipher and 442 truth-teller puzzles. Another 727 ciphers had rules our checks don't cover, or answers that didn't match, and were left out.
- RiddleBench is used for testing only. We recomputed 182 of its number series with simple rules, and all the answers were right; its other answers are taken as given.
- `check_rg.py` recomputes 9 of the 20 types where parsing is easy. The zebra puzzles and the other types rely on the library's answers.
- For the second batch (`rg/more.jsonl`, 4,045 puzzles, 16 types), 14 types were recomputed independently with no mismatch (knights and knaves: the 182 of 260 that could be parsed; time intervals: 108 of 260). The machine-parts puzzles were simulated separately, 216 of 216 correct. Family relationships rely on the library.

## Experiment log
| Date | Run | Objective | Seen | Harder | Unseen | Notes |
|---|---|---|---|---|---|---|
| organisers | Qwen3-1.7B untrained | 0.245 | | | | on their hidden-style set, not comparable with our local one |
| organisers | their LoRA fine-tune | 0.213 | | | | same |

Our local benchmark, 1,186 puzzles, 24 December 2026 (Kaggle notebook version 4, 2x T4, 6.6 hours):

| Model | Objective | Seen | Harder | Unseen | Tokens per puzzle |
|---|---|---|---|---|---|
| untrained | 0.333 | 0.444 | 0.273 | 0.312 | 397 |
| gold, strength 1.0 | 0.407 | 0.556 | 0.571 | 0.250 | 204 |
| gold, strength 0.6 | 0.358 | 0.442 | 0.366 | 0.300 | 199 |
| self, strength 1.0 | 0.343 | 0.472 | 0.285 | 0.310 | 392 |
| self, strength 0.6 | 0.338 | 0.464 | 0.279 | 0.307 | 390 |
| gold+self, strength 1.0 | 0.427 | 0.597 | 0.497 | 0.296 | 217 |
| gold+self, strength 0.6 | 0.344 | 0.433 | 0.315 | 0.308 | 387 |
| gold+self, strength 1.0, 4 votes | 0.447 | 0.575 | 0.524 | 0.328 | 905 |
| gold+self+more, strength 1.0 | 0.426 | 0.550 | 0.501 | 0.311 | 221 |
| gold+self+more, strength 1.0, 4 votes | 0.468 | 0.592 | 0.535 | 0.354 | 903 |
| untrained, 4 votes | 0.397 | 0.494 | 0.358 | 0.364 | 1,555 |
| Qwen3.5-2B untrained | 0.222 | 0.342 | 0.197 | 0.175 | 693 |
| Qwen3.5-2B untrained, 4 votes | 0.301 | 0.458 | 0.275 | 0.235 | 2,864 |
| Qwen3.5-2B gold+self+more, strength 1.0 | 0.438 | 0.636 | 0.623 | 0.254 | 267 |
| **Qwen3.5-2B gold+self+more, strength 1.0, 4 votes** | **0.484** | 0.664 | 0.614 | 0.319 | 1,083 |
| **Qwen3.5-2B gold + teacher solutions for more types (version 23), 4 votes** | **0.592** | 0.706 | 0.752 | 0.433 | 1,015 |

Rows without a model name are Qwen3-1.7B. A second run of its gold+self+more model scored 0.463 with 4 votes, so differences of about 0.01 are noise.


The last three Qwen3-1.7B rows are from notebook version 6 (2.8 hours); the Qwen3.5-2B rows are from versions 9 and 12. With the same four votes, training raises Qwen3-1.7B from 0.397 to 0.468; the gain is on trained types, and unseen types stay about level (0.354 against 0.364). The recipe was picked on this same benchmark, so its score is slightly optimistic.

Final comparison, 28 December 2026: the same 1,986 puzzles for every model (`experiments/last_test.py`), 4 votes unless stated. "New types" are 8 types (320 puzzles) that no model was trained on. "Estimate" is the contest formula with those 8 types as the unseen part.

| Model | Temperature | Seen | Harder | New types | Estimate | RiddleBench |
|---|---|---|---|---|---|---|
| Qwen3.5-2B untrained | 0.6 | | | 0.400 | | |
| Version 24, 1 answer | 0.6 | 0.725 | 0.774 | 0.284 | 0.508 | 0.188 |
| Version 24 | 0.6 | 0.742 | 0.782 | 0.369 | 0.570 | 0.246 |
| Version 24, 8 votes | 0.6 | 0.761 | 0.779 | 0.397 | 0.591 | 0.306 |
| Version 24 | 1.0 | 0.769 | 0.770 | 0.388 | 0.585 | 0.271 |
| Version 24 with a general tip in the prompt | 0.6 | 0.661 | 0.579 | 0.391 | 0.515 | 0.292 |
| Version 24 mixed with the untrained weights, 6:1 | 1.0 | 0.747 | 0.722 | 0.431 | 0.594 | 0.269 |
| Version 24 mixed with the untrained weights, 3:1 | 1.0 | 0.692 | 0.687 | 0.431 | 0.571 | 0.260 |
| Version 29 | 1.0 | 0.756 | 0.721 | 0.416 | 0.587 | 0.296 |
| Training B (190 types) | 1.0 | 0.739 | 0.768 | **0.469** | **0.623** | 0.279 |
| Version 29 and B averaged | 1.0 | 0.778 | 0.740 | 0.441 | 0.610 | 0.296 |
| Version 29 with self-check | 1.0 | 0.758 | 0.732 | 0.397 | 0.579 | 0.306 |
| Training B, second test | 1.0 | 0.744 | 0.771 | 0.481 | 0.632 | 0.275 |
| Training B, 8 votes | 1.0 | 0.767 | 0.786 | 0.500 | **0.651** | 0.308 |
| Training B, 16 votes | 1.0 | 0.756 | 0.785 | 0.506 | **0.651** | 0.327 |
| Training D | 1.0 | 0.756 | 0.795 | 0.419 | 0.606 | 0.298 |
| B and D averaged | 1.0 | 0.767 | 0.786 | 0.438 | 0.617 | 0.292 |
| B and D averaged, second test | 1.0 | 0.767 | 0.791 | 0.441 | 0.62 | 0.292 |
| B and D averaged, 8 votes | 1.0 | 0.778 | 0.821 | 0.475 | 0.649 | 0.317 |
| **B and D averaged, 16 votes** | 1.0 | 0.792 | 0.812 | 0.509 | **0.669** | 0.356 |
| **Training E** (short extra training from B and D averaged) | 1.0 | 0.778 | 0.806 | 0.472 | **0.644** | 0.298 |
| Training E, 8 votes | 1.0 | 0.783 | 0.821 | 0.503 | 0.665 | 0.335 |
| **Training E, 12 votes (our entry)** | 1.0 | 0.789 | 0.832 | 0.519 | **0.678** | 0.340 |

What we learned: training raises the types it has seen and their harder versions a lot, and more votes help everywhere. Truly new types stayed at the level of the untrained model (0.40) with 67 types in the training data, and rose to 0.47 with about 190 types (training B), while more puzzles of known types (version 29) did not help them. Variety matters more than volume. Differences below about 0.03 on the new types are chance.

Exam test, 480 RiddleBench questions never trained on, 16 votes: untrained Qwen3.5-2B 90 right (19%), untrained Qwen3-1.7B 109 (23%), version 13 136 (28%), B 157 (33%), B and D averaged 171 (36%); model E with 12 votes 163 (34%). Details in `NOTES_votes.md`.

Earlier models, not submitted: version 5 trained gold+self on every type with Qwen3-1.7B (5.0 hours); version 7 gold+self+more (3.5 hours) and stays as a backup; version 13 trained Qwen3.5-2B on the same data (2 h 50 min). Details on voting and mistakes: `NOTES_votes.md`.

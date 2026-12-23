# Small Brain, Big Reasoning: our entry

Base model: Qwen3-1.7B (1.72B parameters, Apache-2.0). Keep this repository, the data and the weights private until the deadline.

## Approach
1. **Gold data**: 1,000 kit puzzles per type plus 600 harder ones (difficulty 4) per type from `puzzlegen/`, with step-by-step solutions.
2. **Self-generated data** (`self_data.py`): the untrained model attempts training puzzles and 20 more types from Reasoning Gym (`rg/`); its own correct, short solutions are kept.
3. **LoRA fine-tuning** (`train_sft.py`), then **merging at full or 0.6 strength** (`merge.py`) to keep more of the base model's general skill.
4. **Voting** (`solve.py`): one greedy answer plus sampled ones, as many as the time limit allows. The puzzle text only goes to the model.

`pipeline.py judge` trains gold / self / gold+self with **blood relations, coding and four Reasoning Gym types (syllogisms, zebra puzzles, cube rotation, leg counting) held out**, and picks the best by the official metric.
`pipeline.py final` retrains that recipe on every type. The held-out score applies to the judged model, not directly to the final one.

## Reproduce
Open `run_on_kaggle.ipynb` on Kaggle (GPU T4 x2) and run MODE = quick, judge, final. Seeds are fixed (0); training logs go to `logs/`.
Data only: `python build_data.py --kit kit --out data`, then `python check_data.py data/train.jsonl`.

## Files from the organisers
`evaluate.py` and `validate.py` are unchanged. `solve.py` and `train_sft.py` are extended from the starter kit versions.

## Datasets, models and licences
| Item | Source | Licence |
|---|---|---|
| Qwen3-1.7B | Qwen, Hugging Face | Apache-2.0 |
| train / dev / dev_unlabeled | organisers' starter kit | not stated in the kit; do not redistribute |
| Harder puzzles, difficulty 4-5 | `puzzlegen/`, our own generator | ours |
| Extra puzzle types, `rg/` | Reasoning Gym 0.1.25, github.com/open-thought/reasoning-gym; made by `make_rg.py` | Apache-2.0 |
| Self-generated solutions | sampled from Qwen3-1.7B | from an Apache-2.0 model |

## Data problems found
- Reasoning Gym 0.1.25 marks some invalid syllogisms as valid. `make_rg.py` works those answers out again by checking all small cases.
- True/False Reasoning Gym sets are left out: a lucky guess would pass the correctness filter with wrong reasoning.
- `check_rg.py` recomputes 9 of the 20 types where parsing is easy. The zebra puzzles and the other types rely on the library's answers.

## Experiment log
| Date | Run | Objective | Seen | Harder | Unseen | Notes |
|---|---|---|---|---|---|---|
| organisers | Qwen3-1.7B untrained | 0.245 | | | | on their hidden-style set, not comparable with our local one |
| organisers | their LoRA fine-tune | 0.213 | | | | same |

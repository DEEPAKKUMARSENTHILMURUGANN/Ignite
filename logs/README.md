# Training logs

All models are the text part of Qwen3.5-2B (1,881,825,088 parameters), trained for one epoch with LoRA (rank 16, scale 32), a cosine schedule and full merging. Learning rate 1e-4 for B and D, 5e-5 for E. Hardware: Kaggle, 2 x Tesla T4.

Other settings, the same for all (`train_sft.py`): batches of at most 8 rows and 3,072 tokens per GPU, warm-up over the first 1/30 of the steps, fp16, solutions of at most 1,000 tokens, puzzle and solution together at most 2,048 tokens.

| Model | Script | Run time | Final weights, SHA-256 |
|---|---|---|---|
| B | `experiments/last_run_3.py`, continued by `experiments/resume_run.py` | 20,055 s + 11,017 s | `01be045fe8480471e6c71aa1e87a4098c7c131e3e84fbee4460c2063cf231f37` |
| D | `experiments/wide_run.py` | 20,583 s | `1080fef43a9273fe2c3ea79e8cda8d19faea8fec54237f91f5ed66bd915649b7` |
| E | `experiments/small_run.py`, continues from the average of B and D; 5,981 rows (3,000 new checked puzzles, 3,000 old solutions, 19 too long), seed 7, 534 steps | 2,295 s of training, 6,037 s with setup and test | `2397b591e413e3fe859a4fd3be261a85b09200f607040f14f5c6f72740aeb2c7` |

- `loss_log.csv`: loss and learning rate every 10 steps.
- `kaggle_log*.txt.gz`: the complete output of the Kaggle runs.
- B stopped at step 2,239 of 4,698 when the computer's memory was full. The second run went on from the checkpoint at step 2,200, so epoch 0.470 to 0.475 appears twice. Both B's second run and D saved and restarted themselves once for the same reason.
- `average.py` averages the weights of trained models: `python average.py --models B/weights D/weights --out weights`.
- `final/practice_and_16_votes.txt.gz`: practice run of the averaged B and D on one GPU (valid, 57 minutes) and its test with 16 votes.
- `E/kaggle_log.txt.gz`: training E and its test with 4 votes.
- `final/comparison_4_votes.txt.gz`: B and D averaged, and D alone, 4 votes each, on Pravinthaa's account (copied from the page while the run was going; its third test, with A2, was not used).
- `E/test_12_votes.txt.gz`: test of E with up to 12 votes (results for 1, 4 and 8 votes).
- `final/final_package.txt.gz`: making the final package: hashes of all files, number of parameters, and the test of E with 4, 8 and 12 votes per puzzle type.

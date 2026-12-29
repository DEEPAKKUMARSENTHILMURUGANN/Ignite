# Training logs

Both models train the text part of Qwen3.5-2B (1,881,825,088 parameters) for one epoch: LoRA rank 16, scale 32, learning rate 1e-4 with a cosine schedule, merged at full strength. Hardware: Kaggle, 2 x Tesla T4.

| Model | Script | Run time | Final weights, SHA-256 |
|---|---|---|---|
| B | `experiments/last_run_3.py`, continued by `experiments/resume_run.py` | 20,055 s + 11,017 s | `01be045fe8480471e6c71aa1e87a4098c7c131e3e84fbee4460c2063cf231f37` |
| D | `experiments/wide_run.py` | 20,583 s | `1080fef43a9273fe2c3ea79e8cda8d19faea8fec54237f91f5ed66bd915649b7` |

- `loss_log.csv`: loss and learning rate every 10 steps.
- `kaggle_log*.txt.gz`: the complete output of the Kaggle runs.
- B stopped at step 2,239 of 4,698 when the computer's memory was full. The second run went on from the checkpoint at step 2,200, so epoch 0.470 to 0.475 appears twice. Both B's second run and D saved and restarted themselves once for the same reason.
- `average.py` averages the weights of trained models: `python average.py --models B/weights D/weights --out weights`.
- `final/practice_and_16_votes.txt.gz`: practice run of the averaged B and D on one GPU (valid, 57 minutes) and its test with 16 votes.
- `final/training_E_and_4_votes.txt.gz`: training E and its test with 4 votes.
- `final/comparison_4_votes.txt.gz`: B and D averaged, and D alone, 4 votes each, on Pravinthaa's account (copied from the page while the run was going; its third test, with A2, was not used).

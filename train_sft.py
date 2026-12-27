"""LoRA fine-tuning on one or more solution files; extends the organisers' train_sft.py (two GPUs, resume, length buckets).

torchrun --nproc_per_node 2 train_sft.py --model <base> --train data/train.jsonl data/self.jsonl --out runs/a
Writes <out>/adapter and the <out>/logs folder required for submission."""
import argparse, glob, hashlib, json, os, platform, random, sys, time
from array import array
import torch, transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from solve import prompt


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def write_logs(a, trainer, t0, stats):
    d = f"{a.out}/logs"; os.makedirs(d, exist_ok=True)
    ver = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    for m in ("peft", "accelerate", "vllm"):
        try: ver[m] = __import__(m).__version__
        except Exception: pass
    json.dump({"command": " ".join(sys.argv), "args": vars(a), "versions": ver, "data_sha256": {p: sha256(p) for p in a.train},
               "trainer_args": {k: v if isinstance(v, (int, float, str, bool, type(None))) else str(v) for k, v in trainer.args.to_dict().items()}},
              open(f"{d}/train_config.json", "w"), indent=1, default=str)
    with open(f"{d}/log_history.jsonl", "w") as f:
        for r in trainer.state.log_history: f.write(json.dumps(r, default=str) + "\n")
    wall, g = time.time() - t0, torch.cuda.device_count()
    json.dump({"gpus": [torch.cuda.get_device_name(i) for i in range(g)], "wall_seconds": round(wall), "gpu_hours": round(wall / 3600 * max(1, g), 3),
               "global_steps": trainer.state.global_step, "seed": a.seed, "data": stats,
               "weight_sha256": {os.path.relpath(p, a.out): sha256(p) for p in glob.glob(f"{a.out}/adapter/*.safetensors")}},
              open(f"{d}/run_summary.json", "w"), indent=1)


class Beat(TrainerCallback):
    """After every step the first GPU writes a sign of life, which experiments/bigger_run.py watches. Training ends early, on all GPUs at the same step, at `stop_at` (clock time).
    When less than `min_free` GB of memory is left, it saves a checkpoint and stops, so that a fresh start can go on from there (two runs broke because the memory filled up slowly)."""
    def __init__(self, path, stop_at, min_free): self.path, self.stop_at, self.min_free, self.low = path, stop_at, min_free, False

    def on_step_end(self, args, state, control, **k):
        if state.is_world_process_zero:
            with open(self.path, "w") as f: f.write(str(state.global_step))
            if state.global_step % 200 == 0: print("STEP", state.global_step, "free memory", {l.split(":")[0]: round(int(l.split()[1]) / 1e6, 1) for l in open("/proc/meminfo") if l.startswith(("MemAvailable", "Shmem:"))}, "GB", flush=True)
        if state.global_step % 10 == 0 and state.global_step < state.max_steps:
            free = next((int(l.split()[1]) / 1e6 for l in open("/proc/meminfo") if l.startswith("MemAvailable")), 1e9)
            late = torch.tensor([float(self.stop_at > 0 and time.time() > self.stop_at), float(free < self.min_free)], device="cuda" if torch.cuda.is_available() else "cpu")
            if torch.distributed.is_initialized(): torch.distributed.all_reduce(late)
            if late[1].item() > 0 and not late[0].item(): self.low = control.should_save = control.should_training_stop = True; print("memory is nearly full, saving and starting again, step", state.global_step, flush=True)
            if late[0].item() > 0: control.should_training_stop = True; print("training stops at the time limit, step", state.global_step, flush=True)
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="use only this many rows (0 = all)")
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048); ap.add_argument("--micro-bs", type=int, default=8); ap.add_argument("--max-tokens", type=int, default=3072); ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--save-steps", type=int, default=200); ap.add_argument("--stop-at", type=float, default=0, help="clock time (seconds) at which training ends early"); ap.add_argument("--min-free", type=float, default=4, help="GB of free memory below which training saves and exits with code 75"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0, rank0, cuda = time.time(), int(os.environ.get("RANK", 0)) == 0, torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    rows = [json.loads(l) for p in a.train for l in open(p)]
    rng = random.Random(a.seed); rng.shuffle(rows)
    rows = rows[:a.n] if a.n else rows
    os.makedirs(a.out, exist_ok=True)
    enc, long_ = [], 0
    for r in rows:
        p = tok(prompt(tok, r["question"]), add_special_tokens=False)["input_ids"]
        s = tok(r["solution"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(s) > 1000 or len(p) + len(s) > a.max_len: long_ += 1; continue      # must fit the 1,024-token answer limit
        enc.append((array("i", p + s), array("i", [-100] * len(p) + s), r.get("family") == "check"))          # arrays: a tenth of the memory of lists
    # batches of similar length, in random order: less padding, so more puzzles per hour
    enc.sort(key=lambda e: (e[2], len(e[0])))              # yes/no checks get their own batches: next to long solutions one word would hardly count
    bat = []
    for e in enc:                                          # at most micro_bs rows and max_tokens tokens, so long batches fit in 16 GB
        if bat and bat[-1][0][2] == e[2] and len(bat[-1]) < a.micro_bs and (len(bat[-1]) + 1) * len(e[0]) <= a.max_tokens: bat[-1].append(e)
        else: bat.append([e])
    rng.shuffle(bat); del rows
    stats = {"rows": len(enc), "dropped_too_long": long_, "tokens": sum(len(e[0]) for e in enc)}
    if rank0: print(stats, flush=True)

    def collate(x):
        b = x[0]; m = max(len(e[0]) for e in b); pad = lambda v, f: torch.tensor([list(e) + [f] * (m - len(e)) for e in v])
        return {"input_ids": pad([e[0] for e in b], tok.pad_token_id), "labels": pad([e[1] for e in b], -100),
                "attention_mask": pad([[1] * len(e[0]) for e in b], 0)}
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32,
                                                 device_map={"": int(os.environ.get("LOCAL_RANK", 0))} if cuda else None)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                                           "in_proj_qkv", "in_proj_z", "out_proj"]))  # the last three only exist in Qwen3.5
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    steps = max(1, int(len(bat) * a.epochs / a.grad_accum / int(os.environ.get("WORLD_SIZE", 1))))
    args = TrainingArguments(output_dir=f"{a.out}/ckpt", per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
                             num_train_epochs=a.epochs, lr_scheduler_type="cosine", warmup_steps=max(1, steps // 30), logging_steps=10,
                             save_steps=a.save_steps, save_total_limit=1, fp16=cuda, use_cpu=not cuda, report_to=[], remove_unused_columns=False,
                             ddp_find_unused_parameters=False, seed=a.seed, dataloader_num_workers=0, dataloader_pin_memory=False)
    beat = Beat(f"{a.out}/beat", a.stop_at, a.min_free)
    tr = Trainer(model=model, args=args, train_dataset=bat, data_collator=collate, callbacks=[beat])
    tr.train(resume_from_checkpoint=bool(glob.glob(f"{a.out}/ckpt/checkpoint-*")))
    if beat.low: sys.exit(75)
    if rank0:
        tr.model.save_pretrained(f"{a.out}/adapter")
        write_logs(a, tr, t0, stats)
        print("saved", a.out, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

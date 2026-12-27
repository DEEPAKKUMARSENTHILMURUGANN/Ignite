"""Set aside 8 whole puzzle types from the team members' parts as a last test: no model of ours, the last one included, trains on them.
python make_fresh.py -> ext/fresh.jsonl (40 puzzles per type). experiments/bigger_run.py leaves every type in this file out of training."""
import json, random
FRESH = {"rv_goods_exchange": "C", "rv_rectangle_count": "C", "rv_quantum_lock": "D", "rv_elevator_simulation": "I", "rv_bayesian_inference": "I",
         "rv_logic_qa": "I", "rv_coreference": "I", "rv_balance_scale": "H"}
out = []
for f, part in FRESH.items():
    rows = [r for r in map(json.loads, open(f"ext/part_{part}.jsonl")) if r["family"] == f]
    out += [{**{k: r[k] for k in ("id", "family", "answer_type", "question", "answer")}, "split": "fresh"} for r in random.Random(0).sample(rows, 40)]
open("ext/fresh.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
print(len(out), "puzzles,", len(FRESH), "types")

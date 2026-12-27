"""Self-generated solutions: the model answers training puzzles several times and we keep its own correct solutions.

python self_data.py --model <dir> --data data/train.jsonl --out data/self.jsonl --n 5000 --k 4

Training on the model's own correct reasoning is meant to teach the new skill while changing its general behaviour as little as
possible (the kit's baseline loses accuracy on unseen types). Labels are used here, for TRAINING puzzles only."""
import argparse, json, os, random, subprocess, sys
from collections import Counter
from evaluate import extract_answer as extract, normalize_answer as normalize
import solve


def extract_answer(text):
    """The kit's function stops with an error on an "ANSWER: " line with nothing after it."""
    try: return extract(text)
    except IndexError: return ""


def normalize_answer(ans, kind):
    """The kit's function stops with an error on numbers of more than 28 digits; one such model answer must not lose a whole batch."""
    try: return normalize(ans, kind)
    except (ArithmeticError, ValueError): return ""


def keep(r, outs, per):
    """Correct, finished, not rambling; the shortest distinct ones first."""
    good = {t.strip(): n for t, n, *_ in outs if n < solve.MAX_NEW_TOKENS and len(solve.ANSWER_RE.findall(t)) == 1
            and normalize_answer(extract_answer(t), r["answer_type"]) == normalize_answer(r["answer"], r["answer_type"])}
    return sorted(good, key=good.get)[:per], len(good)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="", help="more puzzles, all of them used (answers only is fine)")
    ap.add_argument("--n", type=int, default=5000); ap.add_argument("--k", type=int, default=4); ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.8); ap.add_argument("--engine", default="auto")
    ap.add_argument("--shard", type=int, default=-1); ap.add_argument("--shards", type=int, default=0)
    a = ap.parse_args()
    import torch
    S = a.shards or max(1, torch.cuda.device_count())
    if a.shard < 0:
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--shard", str(i), "--shards", str(S)],
                               env={**os.environ, **({"CUDA_VISIBLE_DEVICES": str(i)} if torch.cuda.is_available() else {})}) for i in range(S)]
        if any(p.wait() for p in ps):
            sys.exit("a sampling worker failed")
        rows = [l for i in range(S) for l in open(f"{a.out}.{i}")]
        open(a.out, "w").writelines(rows)
        for i in range(S): os.remove(f"{a.out}.{i}")
        print("self-generated rows:", len(rows), dict(Counter(json.loads(l)["family"] for l in rows)))
        sys.exit()
    rows = [json.loads(l) for l in open(a.data)]
    random.Random(1).shuffle(rows)
    rows = rows[:a.n] + ([json.loads(l) for l in open(a.extra)] if a.extra else [])
    random.Random(2).shuffle(rows)
    rows = rows[a.shard::S]
    eng = solve.engine(a.model, a.shard, a.engine)
    tok = eng.tok if isinstance(eng, solve.HF) else eng.llm.get_tokenizer()
    outs = eng([solve.prompt(tok, r["question"]) for r in rows], a.k, a.temperature, 0.95, 77 + a.shard)
    with open(f"{a.out}.raw{a.shard}", "w") as f:            # kept until the checking below is done, so that an error there loses nothing
        for r, o in zip(rows, outs): f.write(json.dumps({"id": r["id"], "outs": [list(x) for x in o]}) + "\n")
    tot, hit = Counter(), Counter()
    with open(f"{a.out}.{a.shard}", "w") as f:
        for r, o in zip(rows, outs):
            ts, g = keep(r, o, a.per)
            tot[r["family"]] += len(o); hit[r["family"]] += g
            said = Counter(normalize_answer(extract_answer(t), r["answer_type"]) for t, *_ in o if solve.ANSWER_RE.search(t))
            right = normalize_answer(r["answer"], r["answer_type"])       # how often the model reached this answer, to judge the answer key itself
            agree = {"agree": said[right], "asked": len(o), "top": bool(said) and said[right] == max(said.values())}
            for j, t in enumerate(ts):
                f.write(json.dumps({**r, **agree, "id": f"{r['id']}-self{j}", "solution": t}, ensure_ascii=False) + "\n")
    os.remove(f"{a.out}.raw{a.shard}")
    print("share of samples correct:", {f: round(hit[f] / tot[f], 3) for f in sorted(tot)})

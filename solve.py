"""Inference in the required submission format, extended from the organisers' template with majority voting.

python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base holds one merged model (<= 2.0B parameters). Uses vLLM when it is installed, otherwise transformers.
The puzzle text goes to the model and nowhere else. Each puzzle gets one greedy answer, then sampled answers in rounds while
time allows; the most common ANSWER: line wins and the greedy answer breaks ties. Files are rewritten after every round, so a
run that is cut short still leaves valid output."""
import argparse, csv, glob, hashlib, json, os, platform, re, subprocess, sys, time
from collections import Counter

MAX_NEW_TOKENS = 1024
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    """Same rule as the official scorer: the text after the last ANSWER:."""
    m = ANSWER_RE.findall(text or "")
    ans = (m[-1].strip().splitlines() or [""])[0].strip() if m else ""      # an empty "ANSWER: " line must not stop the run (the kit's version does)
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]


def vote_key(a):
    return re.sub(r"[\s*`\"'.,;:!]+$", "", re.sub(r"^[\s*`\"']+", "", a)).lower()


def vote(answers, weights=None):
    """answers: raw answers, greedy first. Returns the most common one; ties go to the earliest.
    weights: optional, how sure the model was of each answer (its own token probabilities)."""
    keys = ["" if re.search(r"\d{25}", a) else vote_key(a) for a in answers]     # the scorer stops on such long numbers
    n = Counter()
    for k, w in zip(keys, weights or [1] * len(keys)):
        if k: n[k] += w
    if not n:
        return ""
    best = max(n, key=lambda k: (n[k], -keys.index(k)))
    return answers[keys.index(best)]


def prompt(tok, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


class VLLM:
    def __init__(self, path, seed):
        from vllm import LLM
        for i, seqs in enumerate((256, 128, 64)):          # fewer puzzles at once if the GPU has less free memory than expected
            try: self.llm = LLM(model=path, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.88, max_num_seqs=seqs, seed=seed); return
            except Exception as e:
                if i == 2: raise
                print("vLLM did not start with", seqs, "puzzles at once:", repr(e)[:200], flush=True); time.sleep(10)

    def __call__(self, prompts, n, temperature, top_p, seed):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p if temperature else 1.0, max_tokens=MAX_NEW_TOKENS, seed=seed, logprobs=0)
        return [[(o.text, len(o.token_ids), (o.cumulative_logprob or 0.0) / max(1, len(o.token_ids))) for o in r.outputs] for r in self.llm.generate(prompts, sp)]


    def check(self, texts):
        """How likely the model's next word is yes rather than no (one new token each)."""
        import math
        from vllm import SamplingParams
        tok = self.llm.get_tokenizer(); yes, no = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ("yes", "no")]; out = []
        for r in self.llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)):
            d = r.outputs[0].logprobs[0]; y, n = [math.exp(d[t].logprob) if t in d else 0.0 for t in (yes, no)]
            out.append((r.outputs[0].text, (y + 1e-6) / (y + n + 2e-6)))
        return out


class HF:
    def __init__(self, path, seed):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(path, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available()
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval()
        self.bs = 48

    def __call__(self, prompts, n, temperature, top_p, seed):
        torch, out = self.torch, [None] * len(prompts)
        torch.manual_seed(seed)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        kw = dict(do_sample=True, temperature=temperature, top_p=top_p, num_return_sequences=n) if temperature else dict(do_sample=False)
        b = 0
        while b < len(order):
            idx = order[b:b + max(1, self.bs // n)]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            try:
                with torch.no_grad():
                    g = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=self.tok.pad_token_id, **kw)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.bs <= n:
                    raise
                self.bs //= 2
                continue
            g = g[:, enc["input_ids"].shape[1]:]
            res = [(self.tok.decode(x, skip_special_tokens=True), int((x != self.tok.pad_token_id).sum()), 0.0) for x in g]
            k = len(res) // len(idx)
            for j, i in enumerate(idx):
                out[i] = res[j * k:(j + 1) * k]
            b += len(idx)
        return out


def engine(path, seed=0, kind="auto"):
    if kind in ("auto", "vllm"):
        try:
            import vllm  # noqa: F401
            return VLLM(path, seed)
        except Exception as e:  # not installed, or not usable with this GPU / driver
            if kind == "vllm":
                raise
            print("vLLM not used:", repr(e)[:300], flush=True)
    return HF(path, seed)


def param_count(path):
    """Unique parameters from the weight file headers (tied embeddings are stored once)."""
    from safetensors import safe_open
    n, tied = 0, json.load(open(f"{path}/config.json")).get("tie_word_embeddings", False)
    for p in glob.glob(f"{path}/*.safetensors"):
        with safe_open(p, "np") as f:
            for k in f.keys():
                if not (tied and k == "lm_head.weight"):
                    c = 1
                    for d in f.get_slice(k).get_shape():
                        c *= d
                    n += c
    return n


def weight_hashes(path):
    out = {}
    for p in sorted(glob.glob(f"{path}/**/*", recursive=True)):
        if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for c in iter(lambda: f.read(1 << 24), b""):
                    h.update(c)
            out[os.path.relpath(p, path)] = h.hexdigest()
    return out


def write_atomic(path, fn):
    with open(path + ".tmp", "w", newline="") as f:
        fn(f)
    os.replace(path + ".tmp", path)


def worker(a, rows, k, t_start):
    rows = rows[k::a.workers]
    eng = engine(a.model, seed=k, kind=a.engine)
    ps = [prompt(eng.tok if isinstance(eng, HF) else eng.llm.get_tokenizer(), r["question"]) for r in rows]
    gens, done, rnd, last = {r["id"]: [] for r in rows}, 0, 0, 0.0
    limit = a.time_limit - (a.check_minutes if a.check else 0)
    while done < a.samples:
        n = 1 if done == 0 else min(a.per_round, a.samples - done)
        left = limit * 60 - (time.time() - t_start)
        if done: n = max(1, min(n, int(left / (last * 1.15 + 1e-9))))          # a smaller last round if a full one does not fit
        if done and last * n * 1.15 > left:         # 'last' = seconds per sample in the slowest round so far
            print(f"[{k}] stopping after {done} samples, {left / 60:.0f} min left", flush=True)
            break
        t = time.time()
        for r, outs in zip(rows, eng(ps, n, 0.0 if done == 0 else a.temperature, a.top_p, seed=1000 * rnd + k)):
            gens[r["id"]] += [{"id": r["id"], "sample": done + j, "n_tokens": min(c, MAX_NEW_TOKENS), "text": x, "logprob": round(p, 4)} for j, (x, c, p) in enumerate(outs)]
        done, rnd, last = done + n, rnd + 1, max(last, (time.time() - t) / n)
        write_atomic(f"{a.output_dir}/part{k}.jsonl", lambda f: f.writelines(json.dumps(g, ensure_ascii=False) + "\n" for r in rows for g in gens[r["id"]]))
        print(f"[{k}] {done} sample(s) per puzzle, {time.time() - t_start:.0f}s since start", flush=True)
    if a.check and isinstance(eng, VLLM):
        try: self_check(a, eng, rows, gens, t_start)
        except Exception as e: print(f"[{k}] self-check stopped, plain votes are used:", repr(e)[:300], flush=True)
        write_atomic(f"{a.output_dir}/part{k}.jsonl", lambda f: f.writelines(json.dumps(g, ensure_ascii=False) + "\n" for r in rows for g in gens[r["id"]]))


def self_check(a, eng, rows, gens, t_start):
    """The model says yes or no to its own solutions of the puzzles where its answers differ, closest votes first; each check is logged as a generation of one token."""
    from check import question
    tok, todo = eng.llm.get_tokenizer(), []
    for r in rows:
        G = [g for g in gens[r["id"]] if extract_answer(g["text"]) and g["n_tokens"] < MAX_NEW_TOKENS]; n = Counter(vote_key(extract_answer(g["text"])) for g in G)
        if len(n) < 2: continue
        seen, top = Counter(), max(n.values()) / len(G)
        for g in G:
            key = vote_key(extract_answer(g["text"]))
            if seen[key] < 3: seen[key] += 1; todo.append((top, r, g))          # at most 3 solutions of each answer
    todo.sort(key=lambda x: x[0]); t0, size = time.time(), 1000
    for i in range(0, len(todo), size):
        spent = time.time() - t0
        if i and time.time() - t_start + spent / i * size * 1.15 > a.time_limit * 60: print("self-check out of time after", i, "of", len(todo), flush=True); break
        part = todo[i:i + size]
        for (_, r, g), (text, p) in zip(part, eng.check([prompt(tok, question(r["question"], g["text"])) for _, r, g in part])):
            g["yes"] = round(p, 4); gens[r["id"]].append({"id": r["id"], "sample": 1000 + g["sample"], "n_tokens": 1, "text": text, "checks": g["sample"]})
    print("self-check", len(todo), "solutions,", round(time.time() - t0), "s", flush=True)


def check_votes(gs, power=1.0):
    """Weights of the answers: (chance of yes) ** power; an answer's unchecked solutions get the mean of its checked ones. All 1 without checks."""
    keys = [vote_key(extract_answer(g["text"])) for g in gs]; y = {}
    for k, g in zip(keys, gs):
        if "yes" in g: y.setdefault(k, []).append(g["yes"])
    return [max(1e-6, g.get("yes", sum(y[k]) / len(y[k]) if k in y else 1.0 if not y else 0.5)) ** power for k, g in zip(keys, gs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output-dir", required=True); ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--samples", type=int, default=16, help="most answers per puzzle, greedy one included")
    ap.add_argument("--per-round", type=int, default=3); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--time-limit", type=float, default=95, help="minutes; no new round starts if it would pass this (rule: 120)")
    ap.add_argument("--engine", default="auto", choices=["auto", "vllm", "hf"]); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--check", type=int, default=0, help="1: the model also checks its own solutions where its answers differ"); ap.add_argument("--check-minutes", type=float, default=20)
    ap.add_argument("--worker", type=int, default=-1); ap.add_argument("--t0", type=float, default=0)
    a = ap.parse_args()
    t0 = a.t0 or time.time()
    a.model = os.path.join(a.weights_dir, "base")
    if not os.path.isdir(a.model):
        a.model = a.weights_dir
    os.makedirs(a.output_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]
    if a.worker >= 0:
        return worker(a, rows, a.worker, t0)
    import torch
    n_gpu = torch.cuda.device_count()
    W = a.workers or max(1, n_gpu)
    for p in glob.glob(f"{a.output_dir}/part*.jsonl"):
        os.remove(p)
    procs = []
    for k in range(W):
        env = {**os.environ, "TOKENIZERS_PARALLELISM": "false"}
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = [x.strip() for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",")][k % n_gpu] if os.environ.get("CUDA_VISIBLE_DEVICES") else str(k % n_gpu)          # keeps a choice of GPU made outside
        cmd = [sys.executable, os.path.abspath(__file__)] + [x for f in ("input", "output_dir", "weights_dir", "samples", "per_round", "temperature", "top_p",
               "time_limit", "engine", "check", "check_minutes") for x in ("--" + f.replace("_", "-"), str(getattr(a, f)))] + ["--workers", str(W), "--worker", str(k), "--t0", str(t0)]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    gens = {r["id"]: [] for r in rows}
    for k in range(W):
        if os.path.exists(f"{a.output_dir}/part{k}.jsonl"):
            for l in open(f"{a.output_dir}/part{k}.jsonl", encoding="utf-8"):
                g = json.loads(l); gens[g["id"]].append(g)
    tries = {i: [g for g in gs if "checks" not in g] for i, gs in gens.items()}
    ans = {i: vote([extract_answer(g["text"]) for g in gs], check_votes(gs) if a.check else None) for i, gs in tries.items()}

    def preds(f):
        w = csv.writer(f); w.writerow(["id", "answer"]); w.writerows([r["id"], ans[r["id"]]] for r in rows)
    write_atomic(f"{a.output_dir}/predictions.csv", preds)
    write_atomic(f"{a.output_dir}/generations.jsonl", lambda f: f.writelines(json.dumps(g, ensure_ascii=False) + "\n" for r in rows for g in gens[r["id"]]))
    for k in range(W):
        if os.path.exists(f"{a.output_dir}/part{k}.jsonl"):
            os.remove(f"{a.output_dir}/part{k}.jsonl")
    import transformers
    tot = sum(g["n_tokens"] for gs in gens.values() for g in gs)
    info = {"n_params": param_count(a.model), "base_model": a.model, "adapter": None, "weight_sha256": weight_hashes(a.model), "n_puzzles": len(rows),
            "n_answered": sum(bool(x) for x in ans.values()), "samples_per_puzzle": sum(map(len, tries.values())) / max(1, len(rows)),
            "mean_generated_tokens": tot / max(1, len(rows)), "replicas": W, "gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(), "wall_seconds": round(time.time() - t0, 1)}
    json.dump(info, open(f"{a.output_dir}/run_info.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "weight_sha256"}, indent=1))
    if any(codes):
        sys.exit(f"worker exit codes {codes}: see the log above")


if __name__ == "__main__":
    main()

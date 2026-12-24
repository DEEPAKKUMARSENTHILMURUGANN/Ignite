"""Runs the whole project on Kaggle. Finished steps are skipped when it is started again in the same session.

python pipeline.py quick  --kit K --work W    about half an hour: checks that every step runs (scores mean nothing)
python pipeline.py judge  --kit K --work W    trains with two puzzle types held out, compares the variants, picks a recipe
python pipeline.py final  --kit K --work W    trains the chosen recipe on all 8 types and makes the submission files"""
import argparse, csv, glob, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RELATED = {"blood": "family_relationships", "coding": "caesar_cipher"}       # held-out type: extra type that would give it away


def sh(*cmd, **kw):
    cmd = [str(c) for c in cmd]
    print("\n$", " ".join(cmd), flush=True)
    t = time.time(); subprocess.run(cmd, check=True, cwd=HERE, **kw)
    print(f"[{(time.time() - t) / 60:.1f} min]", flush=True)


class Run:
    def __init__(self, a):
        self.a, self.q, self.w = a, a.mode == "quick", os.path.abspath(a.work)
        os.makedirs(self.w, exist_ok=True)
        shutil.rmtree(f"{self.w}/tmp_model", ignore_errors=True)       # may be half written if an earlier run was stopped
        import torch
        self.gpus = torch.cuda.device_count()
        self.res_path = f"{self.w}/results_{a.mode}.json"
        self.res = json.load(open(self.res_path)) if os.path.exists(self.res_path) else {}
        self.gen_py = a.gen_python or sys.executable

    def data(self, name, holdout):
        d = f"{self.w}/{name}"
        if not os.path.exists(f"{d}/manifest.json"):
            if not holdout: rgh = ""
            else: rgh = "syllogism,zebra_puzzles,color_cube_rotation,leg_counting"
            size = ["--kit-per-family", 40, "--harder-per-family", 20, "--bench-per-family", 3] if self.q else []
            sh(sys.executable, "build_data.py", "--kit", self.a.kit, "--out", d, "--holdout", holdout, "--rg-holdout", rgh, *size)
        return d

    def train(self, name, files, lr=1e-4):
        out = f"{self.w}/runs/{name}"
        if not os.path.exists(f"{out}/logs/run_summary.json"):
            launch = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", self.gpus] if self.gpus > 1 else [sys.executable]
            sh(*launch, "train_sft.py", "--model", self.a.base, "--train", *files, "--out", out, "--lr", lr)
            shutil.rmtree(f"{out}/ckpt", ignore_errors=True)
        return f"{out}/adapter"

    def merge(self, adapter, alpha, out):
        if not os.path.exists(f"{out}/config.json"):
            sh(sys.executable, "merge.py", "--model", self.a.base, "--adapter", adapter, "--alpha", alpha, "--out", out)
        return out

    def extra(self, d):
        if not self.q: return f"{d}/pool_rg.jsonl"
        with open(f"{d}/pool_rg.jsonl") as f, open(f"{d}/pool_quick.jsonl", "w") as g: g.writelines(f.readlines()[::100])
        return f"{d}/pool_quick.jsonl"

    def self_data(self, d):
        out = f"{d}/self.jsonl"
        if not os.path.exists(out):
            sh(self.gen_py, "self_data.py", "--model", self.a.base, "--data", f"{d}/train.jsonl", "--out", out,
               "--extra", self.extra(d), "--n", 60 if self.q else 5000, "--k", 2 if self.q else 4)
            n = sum(1 for _ in open(out))
            if n < (1 if self.q else 1000):
                os.rename(out, out + ".too_small")
                sys.exit(f"Only {n} self-generated solutions were correct; something is wrong with sampling. See the lines above.")
        return out

    def more_data(self, d, holdout):
        """Self-generated solutions for the second batch of puzzle types (rg/more.jsonl). Types close to a held-out one are left out."""
        out = f"{d}/self_more.jsonl"
        if not os.path.exists(out):
            near = {"rg_" + RELATED[f] for f in holdout.split(",") if f in RELATED}
            rows = [l for l in open(f"{HERE}/rg/more.jsonl") if json.loads(l)["family"] not in near]
            open(f"{d}/pool_more.jsonl", "w").writelines(rows[::100] if self.q else rows)
            sh(self.gen_py, "self_data.py", "--model", self.a.base, "--data", f"{d}/train.jsonl", "--n", 0, "--out", out,
               "--extra", f"{d}/pool_more.jsonl", "--k", 2 if self.q else 4)
            n = sum(1 for _ in open(out))
            if n < (1 if self.q else 500):
                os.rename(out, out + ".too_small"); sys.exit(f"Only {n} self-generated solutions were correct; see the lines above.")
        return out

    def score(self, name, model, d, samples=1):
        """Official metric on the local benchmark."""
        if name in self.res:
            return
        from evaluate import load_predictions, score
        o = f"{self.w}/out/{name}"
        sh(self.gen_py, "solve.py", "--input", f"{d}/bench_inputs.jsonl", "--output-dir", o, "--weights-dir", model, "--samples", samples)
        obj, split, per = score(load_predictions(f"{o}/predictions.csv"), [json.loads(l) for l in open(f"{d}/bench.jsonl")])
        info = json.load(open(f"{o}/run_info.json"))
        self.res[name] = {"objective": obj, **split, "tokens": info["mean_generated_tokens"], "seconds": info["wall_seconds"],
                          "families": {s: {f: c / t for f, (c, t) in fs.items()} for s, fs in per.items()}}
        json.dump(self.res, open(self.res_path, "w"), indent=1)
        self.table()

    def table(self):
        cols = ["objective", "seen", "harder", "unseen", "tokens"]
        with open(self.res_path.replace(".json", ".csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["model"] + cols)
            print(f"\n{'model':24s}" + "".join(f"{c:>11s}" for c in cols))
            for n, r in self.res.items():
                if n[0] != "_":
                    w.writerow([n] + [r.get(c, "") for c in cols])
                    print(f"{n:24s}" + "".join(f"{r.get(c, float('nan')):11.3f}" for c in cols), flush=True)

    def judge(self):
        d = self.data("data_judge", self.a.holdout)
        self.score("untrained", self.a.base, d)
        recipes = {"gold": lambda: [f"{d}/train.jsonl"], "self": lambda: [self.self_data(d)], "gold+self": lambda: [f"{d}/train.jsonl", self.self_data(d)],
                   "gold+self+more": lambda: [f"{d}/train.jsonl", self.self_data(d), self.more_data(d, self.a.holdout)]}
        for r, files in recipes.items():
            ad = self.train(r, files())
            for al in ([1.0] if self.q or r == "gold+self+more" else [1.0, 0.6]):
                n = f"{r}@{al}"
                if n not in self.res:
                    m = self.merge(ad, al, f"{self.w}/tmp_model")
                    self.score(n, m, d); shutil.rmtree(m)
        n = "gold+self+more@1.0"
        m = self.merge(f"{self.w}/runs/gold+self+more/adapter", 1.0, f"{self.w}/tmp_model")
        self.score(f"{n} voting", m, d, samples=4); shutil.rmtree(m, ignore_errors=True)
        self.score("untrained voting", self.a.base, d, samples=4)          # how much of the gain is voting alone
        best = max((n for n in self.res if "@" in n and "voting" not in n), key=lambda n: self.res[n]["objective"])
        beats = self.res[best]["objective"] > self.res["untrained"]["objective"]
        r, al = best.split("@")
        if f"{best} voting" not in self.res:
            m = self.merge(f"{self.w}/runs/{r}/adapter", float(al), f"{self.w}/tmp_model")
            self.score(f"{best} voting", m, d, samples=4); shutil.rmtree(m, ignore_errors=True)
        self.res["_recipe"] = {"data": r, "alpha": float(al), "beats_untrained": beats}
        json.dump(self.res, open(self.res_path, "w"), indent=1)
        self.table()
        print("\nBest:", best, "| beats the untrained model" if beats else "| DOES NOT beat the untrained model: do not run 'final' yet, send me this table")

    def final(self):
        hits = [p for p in [f"{self.w}/results_judge.json"] + sorted(glob.glob("/kaggle/input/**/results_judge.json", recursive=True)) if os.path.exists(p)]
        if not hits:
            sys.exit("No results_judge.json found. Run MODE = 'judge' first and attach its output.")
        rec = json.load(open(hits[0]))["_recipe"]
        print("recipe:", rec)
        if not rec["beats_untrained"]:
            sys.exit("The judged recipe did not beat the untrained model, so there is nothing worth submitting yet.")
        d = self.data("data_final", "")
        files = {"gold": lambda: [f"{d}/train.jsonl"], "self": lambda: [self.self_data(d)], "gold+self": lambda: [f"{d}/train.jsonl", self.self_data(d)],
                 "gold+self+more": lambda: [f"{d}/train.jsonl", self.self_data(d), self.more_data(d, "")]}[rec["data"]]()
        sub, run = f"{self.w}/submission_{rec['data']}", f"final_{rec['data']}"       # one per recipe, so a second recipe never mixes with the first
        m = self.merge(self.train(run, files), rec["alpha"], f"{sub}/weights/base")
        shutil.copytree(f"{self.w}/runs/{run}/logs", f"{sub}/logs", dirs_exist_ok=True)
        from solve import param_count, weight_hashes
        n = param_count(m)
        assert n <= 2_000_000_000, n
        s = json.load(open(f"{sub}/logs/run_summary.json")); s["merged_weight_sha256"], s["parameters"], s["recipe"] = weight_hashes(m), n, rec
        json.dump(s, open(f"{sub}/logs/run_summary.json", "w"), indent=1)
        inp = f"{self.a.kit}/data/dev_unlabeled.jsonl"       # 1,000 puzzles; the real test has about 2,000, so allow half the time
        sh(self.gen_py, "solve.py", "--input", inp, "--output-dir", f"{sub}/dry_run", "--weights-dir", f"{sub}/weights", "--time-limit", 47)
        sh(sys.executable, "validate.py", f"{sub}/dry_run/predictions.csv", inp, f"{sub}/dry_run/generations.jsonl")
        print("\nSubmission files are in", sub)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["quick", "judge", "final"]); ap.add_argument("--kit", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B"); ap.add_argument("--holdout", default="blood,coding"); ap.add_argument("--gen-python", default="")
    a = ap.parse_args()
    R = Run(a)
    R.final() if a.mode == "final" else R.judge()

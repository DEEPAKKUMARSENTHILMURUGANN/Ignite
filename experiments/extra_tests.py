# Runs right after bigger_run.py (FINAL = False) in the same Kaggle run, using the hours left over. Two questions about unseen types:
# 1. does merging at 0.7 strength keep more general skill? 2. does training on a third of the kit puzzles leave more room for the varied ones?
def bench(name, base, adapter, alpha):
    V = "/tmp/" + name
    subprocess.run([GEN, "merge.py", "--model", base, "--adapter", adapter, "--alpha", str(alpha), "--out", V + "/base"], check=True, timeout=1800)
    O = WORK + "/bench_" + name
    subprocess.run([GEN, "solve.py", "--input", B + "/bench_inputs.jsonl", "--output-dir", O, "--weights-dir", V, "--samples", "4", "--time-limit", "100", "--engine", "vllm"], check=True, timeout=3600)
    g, Q = {}, load(B + "/bench.jsonl")
    for r in load(O + "/generations.jsonl"): g.setdefault(r["id"], []).append(r)
    s, p, f = score({i: vote([extract_answer(x["text"]) for x in v[:4]]) for i, v in g.items()}, Q)
    print("VARIANT", name, round(s, 4), {a: round(b, 4) for a, b in p.items()}, {a: {c: round(d[0] / d[1], 3) for c, d in b.items()} for a, b in f.items()}, flush=True)
    shutil.rmtree(V, ignore_errors=True)
used = lambda: time.time() - T0
try:
    print("EXTRA TESTS start at", round(used()), flush=True)
    if used() < 9.8 * 3600: bench("merge07", M, R + "/adapter", 0.7)
    took = json.load(open(R + "/logs/run_summary.json")).get("wall_seconds", 0)
    left = 10.9 * 3600 - used() - 2400
    print("training took", took, "left for a second one", round(left), flush=True)
    if took and left > took * 0.9:
        fam = {}
        for r in G: fam.setdefault(r["family"], []).append(r)
        L = [r for x in fam.values() for r in random.Random(5).sample(x, len(x) // 3)]
        open(D + "/gold_third.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in L)
        R2 = WORK + "/runs/q35_less_kit"
        subprocess.run([GEN, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", "train_sft.py", "--model", M, "--train", D + "/gold_third.jsonl", D + "/teacher.jsonl", "--out", R2], check=True, timeout=left)
        shutil.rmtree(R2 + "/ckpt", ignore_errors=True)
        bench("less_kit", M, R2 + "/adapter", 1.0)
    else: print("SECOND TRAINING SKIPPED", flush=True)
except Exception: print("EXTRA TESTS FAILED", traceback.format_exc()[-1500:], flush=True); os.system("pkill -9 -f [t]rain_sft.py; pkill -9 -f VLL[M]")
shutil.rmtree(WORK + "/runs/q35_less_kit/ckpt", ignore_errors=True)
print("EXTRA TESTS FINISHED", round(used()))

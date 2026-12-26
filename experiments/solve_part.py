"""Run by another team member in their own Kaggle account: Qwen3-4B solves one part of the extra puzzles (ext/part_A.jsonl or ext/part_B.jsonl).
Cell: import glob; exec(open(glob.glob("/kaggle/input/**/solve_part.py", recursive=True)[0]).read())
Settings: GPU T4 x2, Internet on. The result is /kaggle/working/solved_part_<A or B>.zip; it keeps only solutions that reach the known answer."""
import glob, json, os, shutil, subprocess, sys, time, zipfile
import torch
T0 = time.time()
assert torch.cuda.device_count() > 0, "Turn on the GPU: Settings > Accelerator > GPU T4 x2"
CODE = "/tmp/part_code"; shutil.copytree(os.path.dirname(glob.glob("/kaggle/input/**/solve_part.py", recursive=True)[0]), CODE, dirs_exist_ok=True); os.chdir(CODE)
PART = glob.glob("part_*.jsonl")[0]; NAME = PART[5:-6]; OUT = "/kaggle/working/solved_part_" + NAME; os.makedirs(OUT, exist_ok=True)
R = [json.loads(l) for l in open(PART)]; print("part", NAME, "puzzles", len(R), "GPUs", torch.cuda.device_count(), flush=True)
os.environ["VLLM_LOGGING_LEVEL"], os.environ["PYTORCH_ALLOC_CONF"] = "ERROR", "expandable_segments:True"
GEN = "/tmp/vllm/bin/python"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(["uv", "venv", "-q", "--python", "3.12", "/tmp/vllm"], check=True)
subprocess.run(["uv", "pip", "install", "-q", "--python", GEN, "vllm==0.32.0"], check=True)
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-4B", local_dir="/tmp/t4", allow_patterns=["*.json", "*.safetensors", "*.txt"])
for i in range(0, len(R), 1500):
    left, x, I, X = 9 * 3600 - (time.time() - T0), R[i:i + 1500], f"{OUT}/part{NAME}{i}_in.jsonl", f"{OUT}/part{NAME}{i}.jsonl"
    if left < 900: print("STOPPED at the time limit", i, flush=True); break
    open(I, "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in x)
    try: subprocess.run([GEN, "self_data.py", "--model", "/tmp/t4", "--data", I, "--n", str(len(x)), "--k", "3", "--per", "1", "--out", X, "--engine", "vllm"], check=True, timeout=left)
    except Exception as e: print("FAILED", i, repr(e)[:300], flush=True); os.system("pkill -9 -f [s]elf_data.py; pkill -9 -f VLL[M]; sleep 8"); continue
    S = [json.loads(l) for l in open(X)]; print("SOLVED", i, len(S), "of", len(x), "agreed", sum(r["top"] and r["agree"] > 1 for r in S), "at", round(time.time() - T0), flush=True)
    with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(glob.glob(OUT + "/*.jsonl")): z.write(p, "teacher/" + os.path.basename(p))
print("RUN FINISHED" if os.path.exists(OUT + ".zip") else "NOTHING SOLVED")

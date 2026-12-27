"""Writes run_on_kaggle.ipynb."""
import json
C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: C.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# Puzzle model: train and test
**Settings (right-hand panel):** Accelerator **GPU T4 x2**, Internet **On**. Add Input: your private `puzzle-model` dataset.

1. `MODE = "quick"`: run all cells. Checks that everything works. The scores mean nothing.
2. `MODE = "judge"`: **Save Version > Save & Run All**. Trains with two puzzle types held back and compares the versions.
3. `MODE = "final"`: attach the judge run's output as an input, then **Save & Run All**. Makes the submission weights.

Keep this notebook and its dataset **private**.""")
code('MODE = "quick"      # "quick", then "judge", then "final"')
code('''import glob, importlib.metadata as md, os, shutil, subprocess, sys
import torch
assert torch.cuda.device_count() > 0, "Turn on the GPU: Settings > Accelerator > GPU T4 x2"
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

hits = [h for h in sorted(glob.glob("/kaggle/input/**/pipeline.py", recursive=True), key=lambda h: ("/code/" in h, h)) if os.path.exists(os.path.dirname(h) + "/rg/more.jsonl")]      # not the older code kept in an earlier output
assert hits, "Add your puzzle-model dataset with Add Input"
CODE, WORK = "/kaggle/working/code", f"/kaggle/working/{MODE}"
shutil.copytree(os.path.dirname(hits[0]), CODE, dirs_exist_ok=True)
KIT = f"{CODE}/kit"

def ver(p):
    try: return tuple(int(x) for x in md.version(p).split(".")[:2])
    except Exception: return (0, 0)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "torchao"])      # Kaggle's old torchao makes peft stop with an error
os.environ["VLLM_LOGGING_LEVEL"], os.environ["PYTORCH_ALLOC_CONF"] = "ERROR", "expandable_segments:True"
need = [p for p, v in (("transformers", (4, 56)), ("peft", (0, 17)), ("accelerate", (1, 0))) if ver(p) < v]
if need: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *need], check=True)

from huggingface_hub import snapshot_download
BASE = snapshot_download("Qwen/Qwen3-1.7B", local_dir="/tmp/qwen3-1.7b", allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("base model:", BASE)''')
md("Fast generation: vLLM goes into its own environment, in the organisers' version. If it does not work on this GPU, the slower built-in method is used.")
code('''GEN = ""
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run(["uv", "venv", "-q", "--python", "3.12", "/tmp/vllm"], check=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", "/tmp/vllm/bin/python", "vllm==0.32.0"], check=True)
    test = ("import sys; sys.path.insert(0, sys.argv[1]); import solve\\n"
            "if __name__ == '__main__':\\n"
            "    e = solve.engine(sys.argv[2], 0, 'vllm'); p = solve.prompt(e.llm.get_tokenizer(), 'What is 7 + 5? Answer with just the integer.')\\n"
            "    t = e([p], 1, 0.0, 1.0, 0)[0][0][0]; print(t); assert '12' in t")
    open("/tmp/vllm_test.py", "w").write(test)
    subprocess.run(["/tmp/vllm/bin/python", "/tmp/vllm_test.py", CODE, BASE], check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    GEN = "/tmp/vllm/bin/python"
    print("vLLM works")
except Exception as e:
    print("vLLM is not usable here, using the slower method:", e)''')
code('''# continue an earlier, unfinished run: add that notebook version's output as an input
old = [d for d in glob.glob(f"/kaggle/input/**/{os.path.basename(WORK)}", recursive=True) if os.path.isdir(f"{d}/data_{MODE}")]
if old and not os.path.exists(WORK): shutil.copytree(old[0], WORK); print("continuing from", old[0])
# stops after 11 hours, before Kaggle's 12-hour limit, so that the output is kept
cmd = ["timeout", "39600", sys.executable, "-u", f"{CODE}/pipeline.py", MODE, "--kit", KIT, "--work", WORK, "--base", BASE]
if GEN: cmd += ["--gen-python", GEN]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout: print(line, end="")
print("RUN FINISHED" if p.wait() == 0 else f"RUN STOPPED EARLY (exit {p.returncode}): the finished steps are saved in the output")''')
json.dump({"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 5}, open("run_on_kaggle.ipynb", "w"), indent=1)

"""Copies only the weights of model E out of the training run, checks them, and writes the model card. No GPU needed.
Input: the output of the notebook puzzle test 1 (training E). The output of this notebook becomes the private dataset with the final weights."""
import glob, hashlib, json, os, shutil
WANT = "2397b591e413e3fe859a4fd3be261a85b09200f607040f14f5c6f72740aeb2c7"
sha = lambda p: hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()
SRC = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/submission_bigger/weights/base/model.safetensors", recursive=True) if sha(p) == WANT]
assert SRC, "add the output of puzzle test 1 as input"
OUT = "/kaggle/working/weights"
shutil.copytree(SRC[0], OUT, ignore=shutil.ignore_patterns("*.log", "*.jsonl"))
assert sha(OUT + "/base/model.safetensors") == WANT, "the copy is damaged, run this again"
b = open(OUT + "/base/model.safetensors", "rb"); head = json.loads(b.read(int.from_bytes(b.read(8), "little")))
n = 0
for k, v in head.items():
    if k != "__metadata__":
        x = 1
        for d in v["shape"]: x *= d
        n += x
open("/kaggle/working/README.md", "w").write(f"""# Small Brain, Big Reasoning: final weights

The text part of Qwen/Qwen3.5-2B (Apache-2.0), fine-tuned on logic and aptitude puzzles and fully merged. Licence of these weights: Apache-2.0.
Changes to the original: vision part removed, weights fine-tuned with LoRA and merged.

- Parameters: {n:,}
- SHA-256 of weights/base/model.safetensors: `{WANT}`
- Use: `python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/`
""")
for r, _, f in os.walk("/kaggle/working"):
    for x in sorted(f):
        if "/." not in r and not x.startswith("."): print(sha(r + "/" + x), os.path.getsize(r + "/" + x), os.path.join(r, x))
print("PARAMETERS", n, "WEIGHTS SAVED", flush=True)

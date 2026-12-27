import glob
MODELS = []
exec(open([f for f in glob.glob("/kaggle/input/**/experiments/last_test.py", recursive=True) if "/code/" not in f][0]).read())
snapshot_download("Qwen/Qwen3.5-2B", local_dir="/tmp/q35", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
subprocess.run([GEN, "-c", "import torch\nfrom transformers import AutoModelForCausalLM as A, AutoTokenizer as T\nA.from_pretrained('/tmp/q35', dtype=torch.float16).save_pretrained('/tmp/un/base'); T.from_pretrained('/tmp/q35').save_pretrained('/tmp/un/base')"], check=True)
s = open("solve.py").read(); new = s.replace('"--temperature", type=float, default=0.6', '"--temperature", type=float, default=1.0'); assert new != s
open("solve_hot.py", "w").write(new)
V = [p for p in glob.glob("/kaggle/input/**/submission_bigger/weights", recursive=True) if os.path.isdir(p + "/base")][0]
for name, k in (("mix85", 6), ("mix75", 3)):
    subprocess.run([GEN, "average.py", "--models", *[V] * k, "/tmp/un", "--out", "/tmp/" + name], check=True)
    test(name, "/tmp/" + name, 4, "all", "solve_hot.py")

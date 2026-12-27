"""Average the weights of trained models with the same shape: python average.py --models <weights a> <weights b> --out <folder>
The result has the same number of parameters as one of them. Each input is a folder with base/ inside; so is the output."""
import argparse, glob, os, shutil, torch
from safetensors import safe_open
from safetensors.torch import save_file

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out + "/base", exist_ok=True)
    for p in glob.glob(a.models[0] + "/base/*"):
        if "safetensors" not in p: shutil.copy(p, a.out + "/base")
    F = [{k: p for p in sorted(glob.glob(m + "/base/*.safetensors")) for k in safe_open(p, "pt").keys()} for m in a.models]
    assert all(f.keys() == F[0].keys() for f in F), "different tensors"
    out = {}
    for k in F[0]:
        x = [safe_open(f[k], "pt").get_tensor(k) for f in F]
        assert len({t.shape for t in x}) == 1, k
        out[k] = (sum(t.to(torch.float32) for t in x) / len(x)).to(x[0].dtype).contiguous()
    save_file(out, a.out + "/base/model.safetensors", metadata={"format": "pt"})
    print("averaged", len(a.models), "models,", len(out), "tensors ->", a.out)

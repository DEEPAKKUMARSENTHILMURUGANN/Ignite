"""Merge an adapter into the base model, optionally at reduced strength.

python merge.py --model <base> --adapter runs/a/adapter --out merged/a --alpha 0.7
alpha 1 = the fine-tuned model, 0 = the untouched base model. Values in between keep more of the base model's general skill."""
import argparse, os, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    a = ap.parse_args()
    m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32), a.adapter)
    for mod in m.modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
            for k in mod.scaling: mod.scaling[k] *= a.alpha
    m = m.merge_and_unload().to(torch.float16)
    os.makedirs(a.out, exist_ok=True)
    m.save_pretrained(a.out); AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
    print("merged ->", a.out, "alpha", a.alpha, "parameters", sum(p.numel() for p in m.parameters()))

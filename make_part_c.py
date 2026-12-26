"""Eleven more puzzle types for the teacher to solve: ext/part_C.jsonl, solved by experiments/solve_part.py like parts A and B.

<python with reasoning-gym==0.1.25, pandas> make_part_c.py --synlogic <folder with easy.parquet and hard.parquet>
Six types from Reasoning Gym (Apache-2.0) and five from SynLogic (MIT), chosen because each question has one short answer. Left out: types with
several right answers, whole grids as answers, or questions too long for the 2,048-token training limit. Text that asks for \\boxed{} or a code
block is replaced by the kit's way of asking. The answers of four types are worked out again here from the question text."""
import argparse, ast, json, math, random, re
from collections import Counter
import make_more

RG = {"circuit_logic": ("integer", {}), "number_format": ("sequence", {"max_n": 100000}), "rectangle_count": ("integer", {"width": 24, "height": 12, "max_rectangles": 4}),
      "polynomial_equations": ("sequence", {"max_degree": 2, "max_value": 30, "max_terms": 3}), "advanced_geometry": ("sequence", {}), "bitwise_arithmetic": ("word", {"difficulty": 1})}


def check(f, q, a):
    """True / False if the answer could be worked out again, None if not."""
    if f == "polynomial_equations":
        m = re.search(r"(?:equation|for real \w+|of \w+ in the equation)[^:]*:\s*(.+?)=\s*0", q)
        if not m: return None
        v = re.findall(r"[a-z]", m[1])
        c = [0.0] * 3
        for s, k, x, p in re.findall(r"([+-]?)\s*(\d+)(?:\*([a-z])(?:\*\*(\d))?)?", m[1]): c[int(p or 1) if x else 0] += float(s + k)
        d = c[1] ** 2 - 4 * c[2] * c[0]
        r = [] if c[2] and d < 0 else [(-c[1] + s * math.sqrt(d)) / 2 / c[2] for s in (1, -1)] if c[2] else [-c[0] / c[1]] if c[1] else []
        got = [float(x) for x in a.split(",")] if a else []
        return bool(v) and all(any(abs(x - y) < 1e-3 for y in got) for x in r) and all(any(abs(x - y) < 1e-3 for y in r) for x in got)
    if f == "number_format":
        t = re.search(r"pick the (largest|smallest) number of the following candidates: (.*)", q)
        return abs({"largest": max, "smallest": min}[t[1]](float(x.replace(",", "")) for x in t[2].split()) - float(a)) < 1e-3
    if f == "bitwise_arithmetic":
        e = q.strip().split("\n")[-1]
        return hex(eval(e, {"__builtins__": {}})) == a if re.fullmatch(r"[0-9a-fx()+\-*<>& ^|]+", e) else None
    if f == "advanced_geometry":
        P = [tuple(map(int, p)) for p in re.findall(r"[ABC]\s*=\s*\((-?\d+), (-?\d+)\)", q)]
        if len(P) != 3: return None
        A, B, C = P; x = [float(v) for v in re.findall(r"-?\d+\.\d+", a)]
        if "incircle" in q:
            s = [math.dist(B, C), math.dist(A, C), math.dist(A, B)]; area = abs((B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])) / 2
            return abs(2 * area / sum(s) - x[0]) < 2e-3
        if "orthocenter" in q: return all(abs((x[0] - p[0]) * (u[0] - w[0]) + (x[1] - p[1]) * (u[1] - w[1])) < .05 for p, u, w in ((A, B, C), (B, A, C)))
        m = re.search(r"angle at ([ABC])|∠([ABC])([ABC])[ABC]", q)
        if not m: return None
        v = "ABC".index(m[1] or m[3]); o = [p for i, p in enumerate(P) if i != v]
        u, w = [(p[0] - P[v][0], p[1] - P[v][1]) for p in o]
        return abs(math.degrees(math.acos((u[0] * w[0] + u[1] * w[1]) / math.hypot(*u) / math.hypot(*w))) - x[0]) < .02


def rgym(name, n):
    import reasoning_gym
    kind, opt = RG[name]; out = {}
    for e in reasoning_gym.create_dataset(name, size=4 * n, seed=500023, **opt):
        q, a = e["question"].strip(), str(e["answer"]).strip()
        if name == "number_format":
            if not re.fullmatch(r"\d+(\.\d{1,3})?", a): continue
            kind = "decimal" if a.count(".") and len(a.split(".")[1]) < 3 else "sequence"
        if len(out) == n or q in out or not a or "\n" in a or len(a) > 60 or len(q) > 2600: continue
        ok = check(name, q, a); STATS[name, ok] += 1
        if ok is not False: out[q] = (a, kind)
    return [(name, q, a, k) for q, (a, k) in out.items()]


CUT = re.compile(r"[^.\n?:]*(\\boxed|python markdown|```).*", re.S)


def synlogic(folder, n):
    import pandas as pd
    D = pd.concat([pd.read_parquet(f"{folder}/{f}.parquet") for f in ("easy", "hard")]); rng = random.Random(6); out, left = [], Counter()
    rows = list(D.itertuples()); rng.shuffle(rows)
    for r in rows:
        s, q = r.data_source, r.prompt[-1]["content"].split("<answer> answer here</answer>.")[-1].strip()
        if s not in ("object_counting", "goods_exchange", "time_sequence", "space_reasoning_tree", "word_sorting_mistake") or left[s] == n or re.search("[\u3000-\u9fff]", q) or len(q) > 4200: continue
        g = json.loads(r.extra_info["game_data_str"]); a, kind = g["answer"], "integer"
        if s == "object_counting": q, a = CUT.sub("", q).strip() + "\nAnswer with just the integer.", str(a)
        elif s == "goods_exchange":
            T, before = dict(ast.literal_eval(a)), g["metadata"]["owns_before"]; moved = [p for p in T if T[p] != before[p]]
            if "let's find out" not in q and "Please provide your answer" not in q or not moved: continue
            p = rng.choice(moved); q = re.split(r"[^.\n]*(?:let's find out|[Pp]lease provide your answer|provide your answer)", q)[0].strip() + f"\n\nWhich item does {p} have at the end? Answer with just the item."
            a, kind = T[p], "name"
        elif s == "time_sequence":
            q = q[:q.index("Please put the maximum")].strip() if "Please put the maximum" in q else ""
            if not q: continue
            q, a, kind = q + "\nGive the maximum duration in minutes and the number of options, like this: [45, 3]", str(a), "sequence"
        elif s == "space_reasoning_tree":
            q = re.split(r"\s*(?:Your final answer|Your answer should|Place your answer|Please put)", q)[0].strip()
            if a == "unknown" or len(a) > 60 or not q.endswith("?"): continue
            q, kind = q + "\nAnswer with just the object name. If there are several, list them in alphabetical order, separated by commas.", "name"
        else:
            q = re.split(r"[^.\n]*\\boxed", q)[0].strip(); a, kind = "No" if a in (None, "", "No") else str(a), "word"
            q += "\nIf every step is right, answer No. Otherwise answer with just the number of the first wrong thought."
        if "\\boxed" in q or "```" in q or not a or len(a) > 60: continue
        left[s] += 1; out.append((s, q, a, kind))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--synlogic", required=True); ap.add_argument("--n", type=int, default=450); a = ap.parse_args()
    STATS = Counter()
    R = [x for t in RG for x in rgym(t, a.n)] + synlogic(a.synlogic, a.n)
    rows = [{"id": f"p-rv_{f}-{i:05d}", "family": "rv_" + f, "difficulty": 0, "answer_type": k, "question": q, "answer": t, "solution": ""} for i, (f, q, t, k) in enumerate(R)]
    assert len({r["question"] for r in rows}) == len(rows)
    random.Random(8).shuffle(rows); make_more.save("ext/part_C.jsonl", rows)
    print("part C", len(rows), dict(Counter(r["family"] for r in rows))); print("worked out again:", dict(STATS))

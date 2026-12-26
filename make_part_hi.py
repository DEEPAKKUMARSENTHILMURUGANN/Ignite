"""Two bigger parts, so that each teammate needs only one more run; solved by experiments/solve_part.py from top to bottom, most useful puzzles first.

<python with pandas> make_part_hi.py --beam <folder with beam_<domain>.parquet, the train files of huggingface.co/datasets/MarshootLab/beam-verified-reasoning-traces>
ext/part_H.jsonl = part F, then part E. ext/part_I.jsonl = part G, then ten types from Beam Verified Reasoning v7 (Marshoot Lab, Apache-2.0).
The Beam answers were computed twice by its authors; circuits, arrangements, polygons and meeting rooms are worked out again here."""
import argparse, glob, json, random, re
from collections import Counter
from itertools import permutations, product
import make_more

FROM = {"classic_logic": ["boolean_circuits"], "classic_math": ["combinatorics", "geometry", "probability"], "scheduling": ["room_scheduling"], "state_simulation": ["elevator_simulation", "grid_simulation", "queue_simulation"],
        "statistics": ["bayesian_inference", "descriptive_stats"]}
KIND = {"int": "integer", "dec1": "decimal", "dec2": "decimal", "frac": "word", "str": "word"}
mins = lambda t: int(t[:2]) * 60 + int(t[3:])


def solve(f, q):
    """Our own answer as text, or None if this kind of question isn't read here."""
    if f == "boolean_circuits":
        m = re.search(r"For how many of the (\d+) input combinations is the output (\d)", q); G = re.findall(r"^(g\d+) = (\w+)\((\w+)(?:, (\w+))?\)", q, re.M)
        if not m: return None
        n = int(m[1]).bit_length() - 1; k = 0; op = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "XOR": lambda a, b: a ^ b}
        for b in product((0, 1), repeat=n):
            v = {f"x{i}": x for i, x in enumerate(b)}
            for g, o, a, c in G: v[g] = 1 - v[a] if o == "NOT" else op[o](v[a], v[c]) if o in op else 1 - op[{"NAND": "AND", "NOR": "OR", "XNOR": "XOR"}[o]](v[a], v[c])
            k += v[G[-1][0]] == int(m[2])
        return str(k)
    if f == "combinatorics":
        m = re.search(r"The letters ([A-Z, ]+) are arranged in a row \(each used once\)\. Conditions: (.+?)\.(?:\n|$)", q)
        if not m or "How many arrangements" not in q: return None
        P = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5, "last": -1}; T = []
        for c in m[2].split("; "):
            if x := re.fullmatch(r"(\w) comes somewhere before (\w)", c): T.append(lambda s, x=x: s.index(x[1]) < s.index(x[2]))
            elif x := re.fullmatch(r"(\w) is not in the (\w+) position", c): T.append(lambda s, x=x: s[P[x[2]]] != x[1])
            elif x := re.fullmatch(r"(\w) and (\w) are (not )?next to each other", c): T.append(lambda s, x=x: (abs(s.index(x[1]) - s.index(x[2])) == 1) != bool(x[3]))
            else: return None
        return str(sum(all(t(s) for t in T) for s in permutations(m[1].split(", "))))
    if f == "geometry":
        if "What is its area?" not in q: return None
        V = [tuple(map(int, p)) for p in re.findall(r"\((-?\d+), (-?\d+)\)", re.search(r"in order: (.+)", q)[1])]
        return f"{abs(sum(a * d - b * c for (a, b), (c, d) in zip(V, V[1:] + V[:1]))) / 2:.1f}"
    if f == "room_scheduling":
        M = [(mins(a), mins(b)) for a, b in re.findall(r"\| *(\d\d:\d\d) *\| *(\d\d:\d\d) *\|", q)]
        if "minimum number of rooms" in q: return str(max(sum(a <= t < b for a, b in M) for t, _ in M))
        if "maximum number of these meetings" in q:
            k, end = 0, -1
            for a, b in sorted(M, key=lambda x: x[1]):
                if a >= end: k, end = k + 1, b
            return str(k)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--beam", required=True); ap.add_argument("--n", type=int, default=150); a = ap.parse_args()
    import pandas as pd
    from evaluate import normalize_answer
    load = lambda p: [json.loads(l) for l in open(p)]; B = []
    for d, F in FROM.items():
        D = pd.read_parquet(f"{a.beam}/beam_{d}.parquet"); D = D[(D.prompt_style != "structured") & (D.prompt_style != "chained") & D.answer_type.isin(list(KIND)) & (D.prompt.str.len() < 1500)].sort_values(["difficulty", "id"])
        for f in F:
            c, k = Counter(), 0
            for q, t, y in D[D.family == f][["prompt", "answer", "answer_type"]].itertuples(index=False):
                if k == a.n: break
                m = re.search(r"\s*(?:Answer the task above using only the information given\. )?Put your final answer on the last line as `Final answer: <answer>`, where <answer> is (.+)$", q, re.S)
                if not m: c["no format line"] += 1; continue
                q = q[:m.start()].strip(); s = solve(f, q); c["not worked out again" if s is None else "same" if s == t else "different"] += 1
                if s not in (None, t): continue
                q += "\n\nThe answer is " + re.sub(r"\s*\(digits only[^)]*\)|\s*\(no currency[^)]*\)", "", m[1].strip()); kind = KIND[y]
                if not normalize_answer(t, kind): continue
                k += 1; B.append({"id": f"p-rv_{f}-{len(B):05d}", "family": "rv_" + f, "difficulty": 0, "answer_type": kind, "question": q, "answer": t, "solution": ""})
            print(f, k, dict(c), flush=True)
    random.Random(8).shuffle(B)
    for n, R in (("H", load("ext/part_F.jsonl") + load("ext/part_E.jsonl")), ("I", load("ext/part_G.jsonl") + B)):
        seen = set(); R = [r for r in R if not (r["question"] in seen or seen.add(r["question"]))]; assert len({r["id"] for r in R}) == len(R)
        make_more.save(f"ext/part_{n}.jsonl", R); print("part", n, len(R), "types", len({r["family"] for r in R}))

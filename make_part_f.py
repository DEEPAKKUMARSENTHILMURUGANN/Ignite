"""Thirteen aptitude-style types for the teacher to solve: ext/part_F.jsonl, solved by experiments/solve_part.py like parts A to E.

<python with pandas> make_part_f.py --parquet <data/train.parquet of huggingface.co/datasets/udgamlabs/logic-puzzles>
Udgam Logic Puzzles by Udgam Labs (CC-BY-4.0). Left out: knights and knaves, logic grids, water jugs and calendars, which we already have.
Every answer is worked out again here from the question text; a puzzle that we can't read, or whose answer differs, is not used."""
import argparse, glob, json, math, random, re
from collections import Counter, deque
from fractions import Fraction as Fr
from itertools import combinations, permutations
import make_more

ints = lambda s: [int(x) for x in re.findall(r"-?\d+", s)]


def solve(f, q):
    """Our own answer as text, or None if the question can't be read."""
    if f == "ages":
        a, b, s, t, p, k = re.search(r"^(\w+) and (\w+) have ages that add up to (\d+) years\. (.*?), \w+ (?:will be|was) (\d+) times as old", q).groups()[:5] + (re.search(r"times as old as (\w+)", q)[1],)
        d = ints(t)[0] * (1 if t.startswith("In ") else -1); old = re.search(r", (\w+) (?:will be|was) \d+ times", q)[1]; ask = re.search(r"How old is (\w+) now", q)[1]
        S = [(x, int(s) - x) for x in range(1, int(s)) if min(x, int(s) - x) + d >= 0 and x + d == int(p) * (int(s) - x + d)]
        return str(S[0][0 if ask == old else 1]) if len(S) == 1 and {old, k} == {a, b} else None
    if f == "balance_scale":
        n, u, m, v = re.search(r"(\d+) (\w+) weighs? the same as (\d+) (\w+), and", q).groups(); n2, u2, m2, v2 = re.search(r", and (\d+) (\w+) weighs? the same as (\d+) (\w+)\.", q).groups()
        w, k, x = re.search(r"How many (\w+) weigh the same as (\d+) (\w+)", q).groups(); one = lambda s: re.sub(r"(ies|es|s)$", lambda z: "y" if z[1] == "ies" else "", s).rstrip("e"); W = {one(u): Fr(1)}; E = [(int(n), one(u), int(m), one(v)), (int(n2), one(u2), int(m2), one(v2))]
        for _ in range(2):
            for a, y, b, z in E:
                if y in W: W[z] = W[y] * a / b
                elif z in W: W[y] = W[z] * b / a
        r = int(k) * W[one(x)] / W[one(w)]; return str(r.numerator) if r.denominator == 1 else None
    if f == "clock_angle":
        h, m = map(int, re.search(r"at (\d+):(\d+)", q).groups()); d = abs(Fr(60 * h + m, 2) - 6 * m) % 360; d = min(d, 360 - d); return str(d.numerator) if d.denominator == 1 else str(float(d))
    if f == "cryptarithm":
        a, b, c = re.search(r"addition ([A-Z]+) \+ ([A-Z]+) = ([A-Z]+)", q).groups(); L = sorted(set(a + b + c)); S = set()
        if len(L) > 6: return None
        co = [sum(10 ** i for w in (a, b) for i, x in enumerate(w[::-1]) if x == l) - sum(10 ** i for i, x in enumerate(c[::-1]) if x == l) for l in L]; lead = [L.index(w[0]) for w in (a, b, c)]
        for p in permutations(range(10), len(L)):
            if not sum(map(lambda x, y: x * y, co, p)) and all(p[i] for i in lead): S.add(p)
        return "".join(str(S.copy().pop()[L.index(x)]) for x in c) if len(S) == 1 else None
    if f == "digit_count":
        D = ints(re.search(r"digits ([\d, ]+) \(", q)[1]); n = int(re.search(r"how many (\d+)-digit", q)[1]); c = re.search(r"numbers can be made(?: that are)? ?(.*?)\?", q)[1]
        if "(each digit at most once)" not in q: return None
        t = ints(c); V = [int("".join(map(str, p))) for p in permutations(D, n) if p[0]]
        test = (lambda v: True) if not c else (lambda v: v % t[0] == 0) if c.startswith("divisible by") and len(t) == 1 else {"even": lambda v: v % 2 == 0, "odd": lambda v: v % 2 == 1}.get(c) or ((lambda v: v > t[0]) if re.fullmatch(r"(greater|larger|bigger) than \d+", c) else (lambda v: v < t[0]) if re.fullmatch(r"(less|smaller) than \d+", c) else None)
        return str(sum(map(test, V))) if test else None
    if f == "grid_paths":
        R, C = map(int, re.search(r"(\d+)-row by (\d+)-column", q).groups()); B = {tuple(map(int, x)) for x in re.findall(r"\(row (\d+), column (\d+)\)", q)}; W = {(1, 1): 1}
        for r in range(1, R + 1):
            for c in range(1, C + 1):
                if (r, c) != (1, 1): W[r, c] = 0 if (r, c) in B else W.get((r - 1, c), 0) + W.get((r, c - 1), 0)
        return str(W[R, C])
    if f == "height_order":
        P = re.findall(r"(\w+) is (taller|shorter) than (\w+)", q); N = sorted({x for a, _, b in P for x in (a, b)}); G = [(a, b) if w == "taller" else (b, a) for a, w, b in P]; S = [p for p in permutations(N) if all(p.index(a) < p.index(b) for a, b in G)]
        if len(S) != 1 or len(re.findall(r"\.", q.split("List everyone")[0])) != len(P): return None
        return ", ".join(S[0] if "from tallest to shortest" in q else S[0][::-1])
    if f == "knight_moves":
        n, m = map(int, re.search(r"(\d+)x(\d+) chessboard", q).groups()); at = lambda s: (ord(s[0]) - 97, int(s[1:]) - 1); s, t = at(re.search(r"stands on (\w\d)", q)[1]), at(re.search(r"to reach (\w\d)", q)[1])
        m1 = re.search(r"may not land on these squares: ([^.]*)\.", q); B = {at(x) for x in re.findall(r"[a-z]\d", m1[1])} if m1 else set(); D = {s: 0}; Q = deque([s])
        while Q:
            x, y = Q.popleft()
            for a, b in ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)):
                u = x + a, y + b
                if 0 <= u[0] < n and 0 <= u[1] < m and u not in B and u not in D: D[u] = D[x, y] + 1; Q.append(u)
        return str(D[t]) if t in D else None
    if f == "number_sequence":
        s = ints(q.split("sequence?")[1].split("...")[0]); d = [b - a for a, b in zip(s, s[1:])]; e = [b - a for a, b in zip(d, d[1:])]; A = set()
        if len(s) < 5: return None
        if len(set(d)) == 1: A.add(s[-1] + d[-1])
        if len(set(e)) == 1: A.add(s[-1] + d[-1] + e[-1])
        if all(x + y == z for x, y, z in zip(s, s[1:], s[2:])): A.add(s[-1] + s[-2])
        if d[0] and all(d[i + 1] * d[0] == d[1] * d[i] for i in range(len(d) - 1)): r = Fr(d[1], d[0]); A.add(s[-1] + d[-1] * r)
        if len(s) > 5 and all(len({b - a for a, b in zip(s[k::2], s[k + 2::2])}) == 1 for k in (0, 1)): A.add(2 * s[-2] - s[-4])
        return str(A.pop()) if len(A) == 1 else None
    if f == "shortest_route":
        E = re.findall(r"([A-Z]\w+)-([A-Z]\w+): (\d+) km", q); s, t = re.search(r"route from (\w+) to (\w+)", q).groups(); D = {s: 0}
        for _ in range(20):
            for a, b, w in E:
                for x, y in ((a, b), (b, a)):
                    if x in D: D[y] = min(D.get(y, 10 ** 9), D[x] + int(w))
        return str(D[t]) if t in D else None
    if f == "task_schedule":
        T = re.findall(r"task ([A-Z]) takes (\d+) \w+(?: and can start only after ([A-Z, and]+?) (?:is|are) finished)?[;.]", q); E = {}
        if len(T) != len(re.findall(r"task [A-Z] takes", q)): return None
        for n, d, a in T: E[n] = int(d) + max([E[x] for x in re.findall(r"[A-Z]", a)], default=0)
        return str(max(E.values()))
    if f == "variable_chain":
        X = dict(x.split("=") for x in re.search(r"variable\. (.*?)\. What", q)[1].split("; "))
        def v(t, n=0):
            if n > 50: raise RecursionError
            m = re.fullmatch(r"(\w+)([+\-*])(\w+)", t)
            if m: a, b = v(m[1], n + 1), v(m[3], n + 1); return a + b if m[2] == "+" else a - b if m[2] == "-" else a * b
            return int(t) if re.fullmatch(r"-?\d+", t) else v(X[t], n + 1)
        return str(v(re.search(r"value of (\w+)\?", q)[1]))
    if f == "venn":
        n = int(re.search(r"group of (\d+)", q)[1]); K = [(int(a), re.split(r" and ", b)) for a, b in re.findall(r"(\d+) like (?:both )?([a-z ]+?)(?:,|\.)", q.split("How many")[0]) if "all three" not in b]
        one = {b[0]: a for a, b in K if len(b) == 1}; two = {frozenset(b): a for a, b in K if len(b) == 2}; three = re.search(r"(\d+) like all three", q); z = int(three[1]) if three else 0
        if len(one) not in (2, 3) or len(two) != math.comb(len(one), 2) or (len(one) == 3) != bool(three): return None
        if "like none" in q or "like neither" in q: return str(n - sum(one.values()) + sum(two.values()) - z)
        if re.search(r"like exactly one", q): return str(sum(one.values()) - 2 * sum(two.values()) + 3 * z)
        m = re.search(r"How many students like only (.+?)(?: and|,|\?)", q) or re.search(r"How many students like ([a-z ]+?) but", q)
        return str(one[m[1]] - sum(a for b, a in two.items() if m[1] in b) + z) if m and m[1] in one else None


TYPES = "ages balance_scale clock_angle cryptarithm digit_count grid_paths height_order knight_moves number_sequence shortest_route task_schedule variable_chain venn".split()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet", required=True); ap.add_argument("--n", type=int, default=350); a = ap.parse_args()
    import pandas as pd
    from evaluate import normalize_answer
    norm = lambda q: " ".join(q.split()); old = {norm(json.loads(l)["question"]) for p in glob.glob("ext/*.jsonl") + glob.glob("rg/*.jsonl") if "part_F" not in p for l in open(p)}
    D = pd.read_parquet(a.parquet).sample(frac=1, random_state=4); rows = []
    for f in TYPES:
        c, k = Counter(), 0
        for q, t in D[D.family == f][["question", "answer"]].itertuples(index=False):
            if k == a.n or sum(c.values()) > 3 * a.n: break
            try: s = solve(f, q)
            except (TypeError, AttributeError, KeyError, IndexError, ValueError): s = None
            c["unread" if s is None else "same" if s == t else "different"] += 1
            if s is None or s != t or norm(q) in old: continue
            k += 1; kind = "sequence" if f == "height_order" else "decimal" if f == "clock_angle" else "integer"; assert normalize_answer(t, kind)
            rows.append({"id": f"p-rv_{f}-{len(rows):05d}", "family": "rv_" + f, "difficulty": 0, "answer_type": kind, "question": q, "answer": t, "solution": ""})
        print(f, k, dict(c), flush=True)
    random.Random(8).shuffle(rows); make_more.save("ext/part_F.jsonl", rows); print("part F", len(rows))

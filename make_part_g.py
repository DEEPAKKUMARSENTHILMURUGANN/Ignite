"""Twenty logic types for the teacher to solve: ext/part_G.jsonl, solved by experiments/solve_part.py like parts A to F.

<python with pandas> make_part_g.py --parquet <data/train-00000.parquet of huggingface.co/datasets/reasoning-core/procedural-pile>
Procedural Pile (CC-BY-4.0; Sileo, Lacombe, Kachler, arXiv 2608.05148), the two easiest levels. Left out: program code, formal proofs, grammars, and
types whose answers are long or have many right forms. For the types in CHECK, the answer is worked out again here from the question text, and a
puzzle that we can't read or that differs is not used. The other types keep the published answer, which its authors compute with a solver."""
import argparse, glob, json, random, re
from collections import Counter
from fractions import Fraction as Fr
from itertools import permutations, product
import make_more


def equation_system(q):
    ask = re.search(r"variable '(X\d+)'", q)[1]; V = sorted(set(re.findall(r"X\d+", q))); M = []
    for l in q.split("System:\n")[1].split("\n\n")[0].split("\n"):
        a, b = l.replace(" ", "").split("="); r = [Fr(0)] * (len(V) + 1)
        for side, s in ((a, 1), (b, -1)):
            for k, x in re.findall(r"([+-]?\d*)\*?(X\d+)?", side):
                if not k and not x: continue
                c = s * (int(k + "1") if k in ("", "+", "-") else int(k)); r[V.index(x) if x else -1] += c
        M.append(r)
    done = []
    for c in range(len(V)):
        p = next((r for r in M if r[c] and r not in done), None)
        if not p: continue
        p[:] = [x / p[c] for x in p]; done.append(p)
        for r in M:
            if r is not p and r[c]: k = r[c]; r[:] = [x - k * y for x, y in zip(r, p)]
    if any(not any(r[:-1]) and r[-1] for r in M): return "No solution"
    i = V.index(ask); r = next((r for r in done if r[i]), None)
    return str(-r[-1]) if r and sum(map(bool, r[:-1])) == 1 else "Multiple solutions"


def graph_successors(q):
    g, a = q.split("Graph:")[1].split("Queries:"); N = dict(re.findall(r"(\d+)\s*(?:->|points to)\s*(\d+)", g)); out = []
    for x, k in re.findall(r"\((\d+), (\d+)\)", a):
        for _ in range(int(k)): x = N[x]
        out.append(x)
    return " ".join(out)


def game_best_move(q):
    s = re.search(r"Start: (n\d+)", q)[1]; h = int(re.search(r"at most (\d+) moves", q)[1]); P = {a: int(b) for a, b in re.findall(r"(n\d+):(-?\d+)", q)}
    E = {a: b.split(",") for a, b in re.findall(r"(n\d+)->((?:n\d+,?)+)", q)}
    v = lambda x, k, me: P[x] if k == 0 or x not in E else (max if me else min)(v(y, k - 1, not me) for y in E[x])
    if "Turns alternate player, opponent" not in q or "minimizes" not in q: return None
    S = {y: v(y, h - 1, False) for y in E[s]}; B = [y for y in S if S[y] == max(S.values())]
    return B[0] if len(B) == 1 else None


def constraint_satisfaction(q):
    m = re.match(r"In this (\d)x\1 grid, each row and column", q)
    if not m: return None
    n = int(m[1]); C = [re.sub(r"^\d+\. ", "", l) for l in q.split("Constraints:\n")[1].split("\n\n")[0].split("\n")]; ask = re.search(r"What is (r\dc\d)\?", q)[1]; F = []
    for c in C:
        c = re.sub(r"(?<![<>!])=", "==", c); c = re.sub(r"^if (.+), then (.+)$", r"(not (\1)) or (\2)", c); c = re.sub(r"^\((.+)\) xor \((.+)\)$", r"(\1) != (\2)", c); c = re.sub(r"r(\d)c(\d)", lambda z: f"g[{int(z[1]) - 1}][{int(z[2]) - 1}]", c)
        if not re.fullmatch(r"(?:g\[\d\]\[\d\]|not|or|and|[\d+\-*<>=!() ])+", c): return None
        F.append(compile(c, "", "eval"))
    if n > 4: return None
    P = list(permutations(range(1, n + 1))); A = set()
    for g in product(P, repeat=n):
        if all(len({r[c] for r in g}) == n for c in range(n)) and all(eval(f, {"__builtins__": {}}, {"g": g}) for f in F): A.add(g[int(ask[1]) - 1][int(ask[3]) - 1])
    return str(A.pop()) if len(A) == 1 else None


def rule_switching(q):
    M = {m: dict(x.split("=") for x in r.split(", ")) for m, r in re.findall(r"^(M\d+): (.+)$", q, re.M)}; R = dict(re.findall(r"(r\d+)=(\w)", q)); mode = re.search(r"Start mode: (\w+)", q)[1]
    T = {"rotate-left": (1, 2, 0), "rotate-right": (2, 0, 1), "swap-first-two": (1, 0, 2), "swap-last-two": (0, 2, 1), "swap-outer": (2, 1, 0)}
    for l in q.split("Program:\n")[1].split("\nWhat")[0].split("\n"):
        w = l.split()
        if w[0] == "mode": mode = w[1]
        else: v = [R[x] for x in w[1:]]; R.update({x: v[i] for x, i in zip(w[1:], T[M[mode][w[0]]])})
    return R[re.search(r"in (r\d+) after", q)[1]]


def most_probable_evidence(q):
    P = {a: Fr(b) for a, b in re.findall(r"Factor (\w+) is independently true with probability (\d(?:\.\d+)?)", q)}; f = re.search(r"holds exactly when (.+)\.\n", q)[1]; H = re.findall(r"^\d+\. (.+)$", q, re.M)
    f = re.sub(r"factor (\w+) is false", r"(not v['\1'])", f); f = re.sub(r"factor (\w+) is true", r"v['\1']", f); f = re.sub(r"factor (\w+)", r"v['\1']", f)
    if not re.fullmatch(r"(?:v\['\w'\]|not|or|and|[() ])+", f): return None
    S = []
    for b in product((False, True), repeat=len(P)):
        v = dict(zip(P, b))
        if eval(f, {"__builtins__": {}}, {"v": v}):
            p = Fr(1)
            for k in P: p *= P[k] if v[k] else 1 - P[k]
            S.append((p, v))
    top = [v for p, v in S if p == max(x for x, _ in S)]
    return " ".join(str(i) for i, h in enumerate(H) if top[0][h.split()[-1]] != h.startswith("not ")) if len(top) == 1 else None


def process_inversion(q):
    if "jar B" in q: return None
    s = re.search(r"Jar A starts with (an unknown number|\d+)", q)[1]; end = int(re.search(r"jar A holds (\d+)", q)[1]); ask = int(re.search(r"right after step (\d+)", q)[1]); T = re.findall(r"^Step \d+: (.+)\.$", q, re.M); A = set()
    k = {"doubled": 2, "tripled": 3, "quadrupled": 4, "half": 2, "a third": 3, "a quarter": 4}
    for u in range(0, 400):
        x, log = Fr(u) if s[0] == "a" else Fr(int(s)), []
        for t in T:
            m = re.match(r"(some|\d+) \w+ (?:was|were) (added|removed)", t); w = re.search(r"was (?:cut to )?(doubled|tripled|quadrupled|half|a third|a quarter)$", t)
            if m: n = u if m[1] == "some" else int(m[1]); x += n if m[2] == "added" else -n
            elif w: x = x / k[w[1]] if "cut to" in t else x * k[w[1]]
            else: return None
            log.append(x)
        if x == end and all(y >= 0 and y.denominator == 1 for y in log): A.add(log[ask - 1])
    return str(A.pop()) if len(A) == 1 else None


def reference_tracking(q):
    m = re.search(r"Where is (b\d+) now\?", q)
    if not m: return None
    at = dict(re.findall(r"- (b\d+) is in (x\d+)", q)); last = None
    for l in re.findall(r"^- (.+)\.$", q.split("Moves:\n")[1], re.M):
        a = re.fullmatch(r"(?:Relocate|Transfer|Move) (b\d+|it) from (x\d+) (?:to|into) (x\d+)", l); b = re.fullmatch(r"(?:Relocate|Transfer|Move) all (?:balls from|contents of) (x\d+) (?:to|into) (x\d+)", l); c = re.fullmatch(r"Swap the balls in (x\d+) and (x\d+)", l)
        if a:
            last = last if a[1] == "it" else a[1]
            if at[last] != a[2]: return None
            at[last] = a[3]
        elif b: at = {k: b[2] if v == b[1] else v for k, v in at.items()}
        elif c: at = {k: c[2] if v == c[1] else c[1] if v == c[2] else v for k, v in at.items()}
        else: return None
    return at[m[1]]


CHECK = {f.__name__: f for f in (equation_system, graph_successors, game_best_move, constraint_satisfaction, rule_switching, most_probable_evidence, process_inversion, reference_tracking)}
OTHER = "logic_qa multistep_nli defeasible_nli multistep_abduction belief_tracking coreference grid_navigation qualitative_reasoning most_probable_outcome math_word_problem string_transduction systems_trace".split()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet", required=True); ap.add_argument("--n", type=int, default=230); a = ap.parse_args()
    import pandas as pd
    from evaluate import normalize_answer
    norm = lambda q: " ".join(q.split()); old = {norm(json.loads(l)["question"]) for p in glob.glob("ext/*.jsonl") + glob.glob("rg/*.jsonl") if "part_G" not in p for l in open(p)}
    D = pd.read_parquet(a.parquet); D = D[(D.level <= 1) & (D.prompt.str.len() < 1600) & (D.answer.str.len() < 60)].sample(frac=1, random_state=4); rows = []
    for f in [*CHECK, *OTHER]:
        c, k, per = Counter(), 0, Counter(); d = D[D.task == f]; few = d.answer.nunique() <= 5; most = a.n // max(1, d.answer.nunique()) + 1
        for q, t in d[["prompt", "answer"]].itertuples(index=False):
            if k == a.n: break
            q, t = q.strip(), t.strip()
            if "\n" in t or few and per[t] >= most or norm(q) in old: continue
            if f in CHECK:
                try: s = CHECK[f](q)
                except (TypeError, AttributeError, KeyError, IndexError, ValueError, SyntaxError, StopIteration): s = None
                c["unread" if s is None else "same" if s == t else "different"] += 1
                if s != t: continue
            kind = "integer" if re.fullmatch(r"-?\d+", t) and f not in ("multistep_abduction", "string_transduction") else "sequence" if t[0] in "([" or f == "logic_qa" else "word"
            if not normalize_answer(t, kind): continue
            k += 1; per[t] += 1; rows.append({"id": f"p-rv_{f}-{len(rows):05d}", "family": "rv_" + f, "difficulty": 0, "answer_type": kind, "question": q, "answer": t, "solution": ""})
        print(f, k, dict(c), flush=True)
    random.Random(8).shuffle(rows); make_more.save("ext/part_G.jsonl", rows); print("part G", len(rows))

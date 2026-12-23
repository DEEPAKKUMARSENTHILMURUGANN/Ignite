"""Independent checks of generated puzzles: re-solves them from the QUESTION TEXT, without using the generator's internals.

python check_data.py data/harder.jsonl
Seating and scheduling are re-parsed and brute-forced; directions re-walked; calendar dates re-computed; blood relations checked
for one consistent chain; every solution must end in the stored answer and pass the official answer normaliser."""
import datetime as dt, itertools, json, re, sys
from collections import Counter
from evaluate import extract_answer, normalize_answer

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
ORD = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
ORD["immediately"] = 1
NUM = {w: i + 1 for i, w in enumerate("one two three four five six seven eight nine ten".split())}
O = "(" + "|".join(ORD) + ")"
MON = "January February March April May June July August September October November December".split()


def perms(items, n, tests):
    """All assignments item->1..n (all different) passing tests: [(vars, fn)], by simple backtracking."""
    out, sol = [], {}
    def go(i):
        if i == len(items):
            out.append(dict(sol)); return
        for p in range(1, n + 1):
            if p in sol.values(): continue
            sol[items[i]] = p
            if all(f(sol) for vs, f in tests if items[i] in vs and all(v in sol for v in vs)): go(i + 1)
            del sol[items[i]]
    go(0)
    return out


def seating(r):
    q = r["question"]
    clues = re.findall(r"^\d+\. (.*)$", q, re.M)
    names = re.split(r", | and ", re.search(r"((?:[A-Z][a-z]+, )+[A-Z][a-z]+ and [A-Z][a-z]+)", q).group(1))
    n, ring = len(names), "table" in q
    left = 1 if ring else -1                     # seats run clockwise / left to right
    def dist(s, a, b): return (s[b] - s[a]) % n if ring else s[b] - s[a]
    def is_(s, a, b, k): return dist(s, a, b) == (k % n if ring else k)
    def nb(s, a, b): return is_(s, a, b, 1) or is_(s, a, b, -1)
    T = []
    for c in clues:
        c = c.rstrip(".")
        N = [x for x in re.findall(r"[A-Z][a-z]+", c) if x in names]
        a, b = N[0], N[-1]
        if m := re.fullmatch(rf"\w+ sits {O} from the (left|right) end", c):
            k = ORD[m[1]]; f = lambda s, a=a, p=k if m[2] == "left" else n + 1 - k: s[a] == p
        elif c.endswith("sits at one of the ends"): f = lambda s, a=a: s[a] in (1, n)
        elif c.endswith("does not sit at either end"): f = lambda s, a=a: s[a] not in (1, n)
        elif m := re.fullmatch(rf"\w+ sits {O} to the (left|right) of \w+", c):
            k = ORD[m[1]] * (left if m[2] == "left" else -left); f = lambda s, a=a, b=b, k=k: is_(s, b, a, k)
        elif "are not" in c: f = lambda s, a=a, b=b: not nb(s, a, b)
        elif "neighbours" in c: f = lambda s, a=a, b=b: nb(s, a, b)
        elif m := re.match(r"Exactly (\w+) (?:person|people)", c): f = lambda s, a=a, b=b, k=NUM[m[1]] + 1: abs(s[a] - s[b]) == k
        elif "somewhere to the left" in c: f = lambda s, a=a, b=b: s[a] < s[b]
        elif "directly opposite" in c: f = lambda s, a=a, b=b: dist(s, a, b) == n // 2
        elif "sits between" in c: f = lambda s, a=a, x=N[1], y=N[2]: nb(s, a, x) and nb(s, a, y)
        else: raise ValueError(c)
        T.append((N, f))
    if ring: T.append(([names[0]], lambda s: s[names[0]] == 1))
    S = perms(names, n, T)
    assert len(S) == 1, f"{len(S)} solutions"
    s = S[0]; at = {p: x for x, p in s.items()}
    ask = q.strip().split("\n\n")[-1]
    if m := re.match(rf"Who sits {O} from the (left|right) end", ask):
        return at[ORD[m[1]] if m[2] == "left" else n + 1 - ORD[m[1]]]
    if m := re.match(rf"Who sits {O} to the (left|right) of (\w+)", ask):
        p = s[m[3]] + ORD[m[1]] * (left if m[2] == "left" else -left)
        return at[(p - 1) % n + 1 if ring else p]
    if m := re.match(r"Counting from (\w+) towards \w+'s (left|right), how many people sit between \w+ and (\w+)", ask):
        return ((s[m[3]] - s[m[1]]) * (1 if m[2] == "left" else -1)) % n - 1
    m = re.match(r"How many people sit between (\w+) and (\w+)", ask)
    return abs(s[m[1]] - s[m[2]]) - 1


def scheduling(r):
    q = r["question"]
    head, body = q.split("Clues:\n")
    ppl = re.split(r", | and ", re.search(r"^\w+ \w+, (.*?), each have", head)[1])
    m = re.search(r"different \w+: (.*?)\.", head)
    vals = re.split(r", | and ", m[1]) if m else []
    n = len(ppl)
    items = ppl + vals
    def var(t):
        t = t.strip()
        m = re.fullmatch(r"[Tt]he (\w+) \w+", t)
        return m[1] if m else t.split("'")[0]
    T = []
    for c in re.findall(r"^\d+\. (.*)\.$", body, re.M):
        if m := re.fullmatch(r"(.*) is on Monday or Tuesday", c): vs, f = [var(m[1])], lambda a: a <= 2
        elif m := re.fullmatch(r"(.*) is (not )?on (\w+day)", c):
            vs, f = [var(m[1])], lambda a, d=DAYS.index(m[3]) + 1, neg=bool(m[2]): (a == d) != neg
        elif m := re.fullmatch(r"(.*) is on the day immediately (after|before) (.*)", c):
            vs, f = [var(m[1]), var(m[3])], lambda a, b, k=1 if m[2] == "after" else -1: a - b == k
        elif m := re.fullmatch(r"There (?:is|are) exactly (\w+) days? between (.*) and (.*)", c):
            vs, f = [var(m[2]), var(m[3])], lambda a, b, k=NUM[m[1]] + 1: abs(a - b) == k
        elif m := re.fullmatch(r"(.*) is on an earlier day than (.*)", c): vs, f = [var(m[1]), var(m[2])], lambda a, b: a < b
        elif m := re.fullmatch(r"(.*) and (.*) are on the same day", c): vs, f = [var(m[1]), var(m[2])], lambda a, b: a == b
        elif m := re.fullmatch(r"(\w+) (has|does not have) the (\w+) \w+", c):
            vs, f = [m[1], m[3]], lambda a, b, y=m[2] == "has": (a == b) == y
        else: raise ValueError(c)
        T.append((vs, f))
    sols = []
    own = lambda G: [t for t in T if all(v in G for v in t[0])]
    wrap = lambda ts: [(vs, (lambda s, vs=vs, f=f: f(*(s[v] for v in vs)))) for vs, f in ts]
    A, B = perms(ppl, n, wrap(own(ppl))), (perms(vals, n, wrap(own(vals))) if vals else [{}])
    cross = [t for t in T if t not in own(ppl) and t not in own(vals)]
    for a in A:
        for b in B:
            s = a | b
            if all(f(*(s[v] for v in vs)) for vs, f in cross): sols.append(s)
    ask = body.strip().split("\n")[-1]
    if m := re.match(r"On which day is (.*?)\?", ask): ans = {DAYS[s[var(m[1])] - 1] for s in sols}
    elif m := re.match(r"Who has the \w+ on (\w+)\?", ask): ans = {p for s in sols for p in ppl if DAYS[s[p] - 1] == m[1]}
    elif m := re.match(r"Who has the (\w+) \w+\?", ask): ans = {p for s in sols for p in ppl if s[p] == s[m[1]]}
    else:
        p = re.match(r"Which \w+ does (\w+) have", ask)[1]; ans = {v for s in sols for v in vals if s[p] == s[v]}
    assert len(sols) == 1 and len(ans) == 1, f"{len(sols)} solutions"
    return ans.pop()


def direction(r):
    q = r["question"]; pos, h = {}, {}
    C = {"North": 1j, "South": -1j, "East": 1, "West": -1}; TURN = {"left": 1j, "right": -1j, "around": -1}
    for w, L, d, w2, t, L2 in re.findall(r"(\w+) walks (\d+) km towards the (\w+)|Then (\w+) turns (\w+) and walks (\d+) km", q):
        if w: h[w] = C[d]; pos[w] = pos.get(w, 0) + int(L) * h[w]
        else: h[w2] *= TURN[t]; pos[w2] += int(L2) * h[w2]
    if m := re.search(r"direction is (\w+) from (\w+)\?", q): z = pos[m[1]] - pos[m[2]]
    elif m := re.search(r"between (\w+) and (\w+) at the end", q): z = pos[m[1]] - pos[m[2]]
    else: z = next(iter(pos.values()))
    if r["answer_type"] == "integer": return round(abs(z), 6).__int__() if abs(abs(z) - round(abs(z))) < 1e-9 else None
    ns = "North" if z.imag > 0 else "South" if z.imag < 0 else ""; ew = "East" if z.real > 0 else "West" if z.real < 0 else ""
    return ns + ("-" if ns and ew else "") + ew


def calendar(r):
    m = re.match(r"(\d+) (\w+) (\d+) was a (\w+)\. What day of the week is (\d+) (\w+) (\d+)", r["question"])
    if not m: return None
    a, b = dt.date(int(m[3]), MON.index(m[2]) + 1, int(m[1])), dt.date(int(m[7]), MON.index(m[6]) + 1, int(m[5]))
    assert DAYS[a.weekday()] == m[4]
    return DAYS[b.weekday()]


def blood(r):
    """Close the stated facts under the puzzle's assumptions and read the relation off the closed family."""
    q = r["question"].split("Assume every")[0]
    P, S, B, sex = set(), set(), set(), {}          # (parent, child), spouses, siblings
    G = {"father": 0, "mother": 1, "son": 0, "daughter": 1, "brother": 0, "sister": 1, "husband": 0, "wife": 1}
    K = "|".join(G)
    F = [(a, w, b) for a, b, w in re.findall(rf"(\w+) is (\w+)'s ({K})\.", q)] + re.findall(rf"(\w+) is the ({K}) of (\w+)\.", q)
    for a, w, b in F:
        sex[a] = G[w]
        if w in ("father", "mother"): P.add((a, b))
        elif w in ("son", "daughter"): P.add((b, a))
        elif w in ("brother", "sister"): B |= {(a, b), (b, a)}
        else: S |= {(a, b), (b, a)}; sex[b] = 1 - G[w]
    for a, w in re.findall(r"(\w+) is (female|male)\.", q): sex[a] = w == "female"
    while True:
        k = len(P) + len(S) + len(B)
        P |= {(s, c) for p, c in P for x, s in S if x == p} | {(p, d) for p, c in P for x, d in B if x == c}
        B |= {(c, d) for p, c in P for x, d in P if x == p and c != d} | {(a, c) for a, b in B for x, c in B if x == b and a != c}
        S |= {(p, x) for p, c in P for x, d in P if c == d and p != x}
        if k == len(P) + len(S) + len(B): break
    m = re.search(r'sentence "(\w+) is (\w+)\'s ____', r["question"])
    if not m or not F: return None
    a, b = m[1], m[2]
    comp = lambda X, Y: {(x, z) for x, y in X for u, z in Y if u == y}
    C = {(y, x) for x, y in P}
    R = [("father", "mother", P), ("son", "daughter", C), ("husband", "wife", S), ("brother", "sister", B), ("grandfather", "grandmother", comp(P, P)),
         ("grandson", "granddaughter", comp(C, C)), ("uncle", "aunt", comp(B, P) | comp(S, comp(B, P))), ("nephew", "niece", comp(C, B) | comp(comp(C, B), S)), ("cousin", "cousin", comp(comp(C, B), P)),
         ("father-in-law", "mother-in-law", comp(P, S)), ("son-in-law", "daughter-in-law", comp(S, C)),
         ("brother-in-law", "sister-in-law", comp(B, S) | comp(S, B))]
    if a not in sex and any((a, x) in S and x in sex for x in sex): sex[a] = next(1 - sex[x] for x in sex if (a, x) in S)
    for u, v, rel in R:
        if (a, b) in rel: return u if u == v else (u, v)[int(sex[a])]
    return "unresolved"


def arithmetic_lines(r):
    """Every plain 'a op b ... = c' chain written in a solution must be true (to rounding)."""
    bad = 0
    for line in r["solution"].splitlines():
        for m in re.finditer(r"(?<![\w.^/)(])(-?\d[\d.]*(?: [x+\-/] \d[\d.]*)+) = (-?\d[\d.]*\d|\d)(?![\d/^]|\.\d| [x+\-/])", line):
            if abs(eval(m[1].replace("x", "*")) - float(m[2].rstrip("."))) > 0.0051: bad += 1; print("ARITH", r["family"], m[0], "|", line)
    return bad


def main(path):
    rows = [json.loads(l) for l in open(path)]
    ok, bad = Counter(), Counter()
    for r in rows:
        f = r["family"]
        try:
            assert normalize_answer(extract_answer(r["solution"]), r["answer_type"]) == normalize_answer(r["answer"], r["answer_type"]) != "", "answer line"
            fn = globals().get(f) if f in ("seating", "scheduling", "direction", "calendar", "blood") else None
            x = fn(r) if fn else None
            if x is not None:
                assert str(x) == r["answer"], f"re-solved {x} but stored {r['answer']}"
                ok[f + " re-solved"] += 1
            assert not arithmetic_lines(r), "arithmetic"
            ok[f] += 1
        except Exception as e:
            bad[f] += 1
            if bad[f] <= 3: print("BAD", f, repr(e), r["question"][-300:])
    dup = len(rows) - len({r["question"] for r in rows})
    print("ok:", dict(ok), "\nbad:", dict(bad), "\nduplicate questions:", dup)
    return sum(bad.values())


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1])))

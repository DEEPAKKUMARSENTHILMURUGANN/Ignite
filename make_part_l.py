"""Puzzles that already come with step-by-step solutions, so no teacher run is needed: ext/steps.jsonl (for the last training).

<python with pandas> make_part_l.py --steps <train parquet of wren6991/SLM-Synthetic-Reasoning> --grid <jsonl pieces of sources/generated/puzzles.jsonl of Emulated-Inc/logic-grid-puzzles-training-pool>
SLM-Synthetic-Reasoning (CC0-1.0): short problems whose solutions write out every step, made by the authors' programs. Logic grid pool (CC-BY-4.0): "house" puzzles with
their deductions in order. Every answer is worked out again here from the question alone; a puzzle that we can't read or whose answer differs is left out."""
import argparse, json, random, re
from collections import Counter, deque
from fractions import Fraction as Fr
from itertools import permutations
from evaluate import extract_answer, normalize_answer
from make_ready import sums_ok
import make_more

INT, FRAC = "Answer with just the integer.", "Answer with just the fraction in lowest terms, written as a/b, or the whole number."
# subfamily: (type, how many, answer type, instruction)
KINDS = {**{k: ("percent", 60, "integer", INT) for k in ("decrease", "increase", "pct_of", "percent_change", "what_percent", "whole")}, "discount": ("discount", 250, "integer", INT),
         **{k: ("fractions", 60, "word", FRAC) for k in ("add_like", "add_unlike", "sub_unlike", "mul_frac", "simplify")}, "of_number": ("fractions", 60, "integer", INT),
         "age_ratio": ("ages", 350, "integer", INT), "backwards": ("money_backwards", 350, "integer", INT), "meeting_rate": ("meeting", 350, "integer", INT), "work_rate": ("work_rate", 350, "integer", INT),
         "acrostic": ("acrostic", 150, "word", "Answer with just the word."), "filter_clues": ("filter_clues", 300, "word", "Answer with just the word."), "word_ladder": ("word_ladder", 250, "integer", INT),
         "cup_swap": ("cup_swap", 200, "name", "Answer with just the name of the cup."), "box_coins": ("box_coins", 250, "integer", INT), "kv_store": ("key_store", 150, "integer", INT),
         "facing": ("walk", 100, "direction", "Answer with just the direction (e.g. North)."), "manhattan": ("walk", 200, "integer", INT), "chain_last": ("pointers", 60, "word", "Answer with just the name."),
         "chain_prev": ("pointers", 60, "word", "Answer with just the name."), "chain_count": ("pointers", 60, "integer", INT), "top": ("stack", 75, "integer", INT), "size": ("stack", 75, "integer", INT),
         **{f"{i}_ops": ("reverse_polish", 25, "integer", INT) for i in range(1, 7)}, **{k: ("long_sums", 45, "integer", INT) for k in ("add", "sub", "add3", "sub3", "add_sub3", "sub_add3", "mul1", "mul2")}}
FORMAT = re.compile(r"latex|\banswer\b|just give|only the|nothing else|extra text|format|output|respond|reply|finish with|end with|no explan", re.I)
DIRS = ["North", "East", "South", "West"]
I = lambda q: [int(x) for x in re.findall(r"-?\d+", q)]
show = lambda f: str(Fr(f))


def solve(k, q):
    """Our own answer as text, or None if the question can't be read."""
    n = I(q); low = q.lower()
    if k == "discount": return show(Fr(n[0] * (100 - n[1]), 100)) if len(n) == 2 and "%" in q and re.search(r"reduced|marked down|discount|off", low) else None
    if k in ("decrease", "increase"):
        if len(n) != 2: return None
        a, p = (n[0], n[1]) if re.search(r"\d+%\W*$", q) else (None, None)
        return None if a is None else show(Fr(a * (100 + (p if k == "increase" else -p)), 100))
    if k == "pct_of": m = re.search(r"(\d+)(?:%| per ?cent) of (\d+)", low); return m and show(Fr(int(m[1]) * int(m[2]), 100))
    if k == "percent_change":
        m = re.search(r"from (\d+) to (\d+)", low); return m and show(abs(Fr(100 * (int(m[2]) - int(m[1])), int(m[1]))))
    if k == "what_percent": m = re.search(r"(\d+) is what (?:%|per ?cent|percentage) of (\d+)", low); return m and show(Fr(100 * int(m[1]), int(m[2])))
    if k == "whole":
        m = re.search(r"(\d+)(?:%| per ?cent) of (?:what number|a number) is (\d+)", low); w = re.search(r"(\d+) is (\d+)(?:%| per ?cent) of what", low)
        return show(Fr(100 * int(m[2]), int(m[1]))) if m else show(Fr(100 * int(w[1]), int(w[2]))) if w else None
    if k in ("add_like", "add_unlike", "sub_unlike", "mul_frac"):
        m = re.search(r"(\d+)/(\d+)\)? ([+\-*×]) \(?(\d+)/(\d+)", q)
        if not m: return None
        a, b = Fr(int(m[1]), int(m[2])), Fr(int(m[4]), int(m[5])); return show(a + b if m[3] == "+" else a - b if m[3] == "-" else a * b)
    if k == "simplify": return show(Fr(n[0], n[1])) if len(n) == 2 else None
    if k == "of_number": m = re.search(r"(\d+)/(\d+) of (\d+)", q); return m and show(Fr(int(m[1]) * int(m[3]), int(m[2])))
    if k == "age_ratio":
        m = re.search(r"suppose (\w+) is \w+ (\d+) times (?:as old as|the age of|older than) (\w+)\. (?:in (\d+) years?, the sum (?:total )?of their ages will be|(\d+) years? ago, the sum (?:total )?of their ages was) (\d+)\. how old is (\w+) now", low)
        if not m or "older than" in low: return None
        y = Fr(int(m[6]) - 2 * (int(m[4]) if m[4] else -int(m[5])), int(m[2]) + 1); return show(y * int(m[2]) if m[7] == m[1] else y) if m[7] in (m[1], m[3]) else None
    if k == "backwards":
        s = re.findall(r"spent (?:(\d+)/(\d+) of (their money|what remained)|(\d+) dollars)", q); m = re.search(r"had (\d+) dollars? left", q)
        if not m or len(s) != q.count("spent"): return None
        x = Fr(int(m[1]))
        for a, b, _, c in reversed(s): x = x + int(c) if c else x / (1 - Fr(int(a), int(b)))
        return show(x)
    if k == "meeting_rate":
        v = [int(x) for x in re.findall(r"(\d+) km/h", q)]; d = [int(x) for x in re.findall(r"(\d+) km(?!/)", q)]
        if len(v) != 2 or len(d) != 1: return None
        if "behind" in low: return show(Fr(d[0], v[0] - v[1]))
        return show(Fr(d[0], sum(v))) if re.search(r"toward|opposite", low) else None
    if k == "work_rate":
        h = [int(x) for x in re.findall(r"in (\d+) h", q)]; e = len(re.findall(r"can empty|empties|drain", low)) > 0
        return show(1 / (Fr(1, h[0]) + (-1 if e else 1) * Fr(1, h[1]))) if len(h) == 2 and h[0] != (h[1] if e else 0) else None
    if k == "acrostic":
        m = re.search(r"order: ([\w, ]+)\.", q)
        if not m or ("first" in low) == ("last" in low or "final" in low): return None
        return "".join(w[0 if "first" in low else -1] for w in m[1].split(", "))
    if k == "word_ladder":
        m = re.search(r"\{([\w, ]+)\}", q); t = re.search(r"'(\w+)' into '(\w+)'", q)
        if not m or not t: return None
        W, D, Q = m[1].split(", "), {t[1]: 0}, deque([t[1]])
        while Q:
            w = Q.popleft()
            for x in W:
                if x not in D and len(x) == len(w) and sum(a != b for a, b in zip(x, w)) == 1: D[x] = D[w] + 1; Q.append(x)
        return str(D[t[2]]) if t[2] in D else None
    if k == "filter_clues":
        m = re.search(r"words ([\w, ]+), \w+(?: \w+)* the unique word matching all \w+: (.+?)[.?]?$", q)
        if not m: return None
        ok = m[1].split(", ")
        for c in m[2].split("; "):
            for r, f in ((r"it (does not contain|contains) the letter '(\w)'", lambda g: lambda w: (g[2] in w) == (g[1] == "contains")), (r"its (\d+)(?:st|nd|rd|th) letter is '(\w)'", lambda g: lambda w: w[int(g[1]) - 1:int(g[1])] == g[2]),
                         (r"all of its letters are distinct", lambda g: lambda w: len(set(w)) == len(w)), (r"it comes alphabetically (after|before) '(\w+)'", lambda g: lambda w: w > g[2] if g[1] == "after" else w < g[2]),
                         (r"it has (?:exactly )?(\d+) letters", lambda g: lambda w: len(w) == int(g[1])), (r"it (starts|begins|ends) with (?:the letter )?'(\w+)'", lambda g: lambda w: w.endswith(g[2]) if g[1] == "ends" else w.startswith(g[2])),
                         (r"it has (?:exactly )?(\d+) vowels?(?: \(a, e, i, o, u\))?", lambda g: lambda w: sum(x in "aeiou" for x in w) == int(g[1]))):
                g = re.fullmatch(r, c)
                if g: ok = [w for w in ok if f(g)(w)]; break
            else: return None
        return ok[0] if len(ok) == 1 else None
    if k == "cup_swap":
        a = re.search(r"under cup (\w+)", q); s = re.findall(r"swap the contents of (\w+) and (\w+)", q); at = a and a[1]
        for x, y in s: at = y if at == x else x if at == y else at
        return at if s and "under now" in q or "coin now" in q else None
    if k == "box_coins":
        B = {a: int(b) for a, b in re.findall(r"([ABC])=(\d+)", q)}; m = re.search(r"in order: (.+?)\. (?:How many|What number of) coins are in box ([ABC])", q)
        if not m or len(B) != 3: return None
        for s in m[1].split("; "):
            g = re.fullmatch(r"(?:(swap) the contents of (\w) and (\w)|(move) (\d+) coins? from (\w) to (\w)|(add) (\d+) coins? to (\w)|(double) the coins in (\w)|(remove) (\d+) coins? from (\w))", s)
            if not g: return None
            if g[1]: B[g[2]], B[g[3]] = B[g[3]], B[g[2]]
            elif g[4]: B[g[6]] -= int(g[5]); B[g[7]] += int(g[5])
            elif g[8]: B[g[10]] += int(g[9])
            elif g[11]: B[g[12]] *= 2
            else: B[g[15]] -= int(g[14])
            if min(B.values()) < 0: return None
        return str(B[m[2]])
    if k == "kv_store":
        S, w = {}, re.search(r"value of (\w+)\?", q)
        for l in q.split("\n")[1:]:
            t = l.split()
            if t[:1] == ["SET"] and t[2:3] == ["="]:
                v = 0
                for i, x in enumerate(t[3:]):
                    if i % 2 == 0:
                        if not re.fullmatch(r"-?\d+", x) and x not in S: return None
                        v += (-1 if i and t[2 + i] == "-" else 1) * (int(x) if re.fullmatch(r"-?\d+", x) else S[x])
                    elif x not in "+-": return None
                S[t[1]] = v
            elif t[:1] == ["DELETE"]: S.pop(t[1], None)
            elif t[:1] == ["COPY"] and t[1] in S: S[t[3]] = S[t[1]]
            elif t[:1] == ["SWAP"]:
                a, b = t[1].strip(","), t[2]
                if a not in S or b not in S: return None
                S[a], S[b] = S[b], S[a]
            elif t and t[0].isupper(): return None
        return str(S[w[1]]) if w and w[1] in S else None
    if k in ("facing", "manhattan"):
        m = re.search(r"facing (North|East|South|West)", q)
        if not m or "vector" in q: return None
        d, x, y = DIRS.index(m[1]), 0, 0
        for g in re.finditer(r"(forward|backward) (\d+)|turn (left|right|around)", low):
            if g[1]: s = int(g[2]) * (1 if g[1] == "forward" else -1); x += (0, 1, 0, -1)[d] * s; y += (1, 0, -1, 0)[d] * s
            else: d = (d + {"left": 3, "right": 1, "around": 2}[g[3]]) % 4
        return DIRS[d] if k == "facing" else str(abs(x) + abs(y))
    if k.startswith("chain"):
        E = {a: b for a, b in re.findall(r"^(\w+) ?(?:->|=>|:|points to|-->) ?(\w+)$", q, re.M)}; end = q.strip().split("\n")[-1]; w = [x for x in re.findall(r"\w+", end) if x in E or x in E.values()]
        if len(w) != 1 or not E: return None
        if k == "chain_prev": p = [a for a, b in E.items() if b == w[0]]; return p[0] if len(p) == 1 else None
        c, i = w[0], 0
        while c in E and i < 99: c, i = E[c], i + 1
        return c if k == "chain_last" else str(i)
    if k in ("top", "size"):
        S, names = [], {a: b for a, b in re.findall(r"(\w+) means (push|pop|peek)", q)}
        if not names or not re.search(r"^(?:\d+\. )?\w+ \d+$", q, re.M): return None
        for l in q.split("\n"):
            g = re.fullmatch(r"(?:\d+\. )?(\w+)(?: (\d+))?", l.strip())
            if g and names.get(g[1]) == "push" and g[2]: S.append(g[2])
            elif g and names.get(g[1]) == "pop" and S: S.pop()
            elif g and names.get(g[1]) != "peek": return None
        return (S[-1] if S else None) if k == "top" else str(len(S))
    if k.endswith("_ops"):
        m = re.search(r": ([-\d+* ]+)\.?$", q); S = []
        if not m: return None
        for t in m[1].split():
            if t in "+-*":
                if len(S) < 2: return None
                b, a = S.pop(), S.pop(); S.append(a + b if t == "+" else a - b if t == "-" else a * b)
            else: S.append(int(t))
        return str(S[0]) if len(S) == 1 else None
    m = re.search(r"((?:\d+ [-+*×] )+\d+)", q)          # long sums
    if not m: return None
    t = m[1].replace("×", "*").split(); v = int(t[0])
    for o, x in zip(t[1::2], t[2::2]): v = v + int(x) if o == "+" else v - int(x) if o == "-" else v * int(x)
    return str(v)


ORD = {w: i for i, w in enumerate("first second third fourth fifth sixth".split())}


def houses(r):
    """The only arrangement that fits all clues, worked out here, or None: one tuple of values (by house) per attribute."""
    head, clues = r["puzzle"].split("## Clues:"); L = [re.findall("`([^`]+)`", l) for l in re.findall(r"^ - .+?: (.+)$", head, re.M)]; n = len(L[0]); where = {v: i for i, l in enumerate(L) for v in l}
    C = []
    for c in re.findall(r"^\d+\. (.+)$", clues, re.M):
        v = [x for x in re.findall(r"\w+", c) if x in where]; g = re.search(r"in the (\w+) house", c)
        if g and len(v) == 1: C.append((v, (lambda t, no: lambda a: (a == t) != no)(ORD[g[1]], " not in " in c))); continue
        if len(v) != 2: return None
        f = (lambda a, b: a + 1 == b) if "directly left of" in c else (lambda a, b: a == b + 1) if "directly right of" in c else (lambda a, b: a < b) if "somewhere to the left of" in c else (lambda a, b: a > b) if "somewhere to the right of" in c else \
            (lambda a, b: abs(a - b) == 1) if "next to each other" in c else (lambda a, b: abs(a - b) == 2) if "There is one house between" in c else (lambda a, b: abs(a - b) == 3) if "There are two houses between" in c else \
            (lambda a, b: a == b) if re.search(r"(?:^| )is the (?:person|one) ", c) or c.startswith("The person") and " is " in c and not re.search("house|left|right|next|not", c) else None
        if not f: return None
        C.append((v, f))
    found = []

    def go(i, pos):
        if len(found) > 1: return
        if i == len(L): found.append(pos); return
        now = {v for l in L[:i + 1] for v in l}; use = [(v, f) for v, f in C if all(x in now for x in v) and any(where[x] == i for x in v)]
        for p in permutations(range(n)):
            q = {**pos, **dict(zip(L[i], p))}
            if all(f(*[q[x] for x in v]) for v, f in use): go(i + 1, q)
    go(0, {}); return found[0] if len(found) == 1 else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", required=True); ap.add_argument("--grid", nargs="+", required=True); ap.add_argument("--grids", type=int, default=700); a = ap.parse_args()
    import pandas as pd
    test = {" ".join(json.loads(l)["question"].split()) for p in ("rg/bench", "ext/exam", "ext/fresh") for l in open(p + ".jsonl")}; rows, seen, rng = [], set(), random.Random(12); S = Counter()
    D = pd.read_parquet(a.steps, columns=["subfamily", "question", "reasoning", "final_answer"]); D = D[~D.question.str.contains(FORMAT) & ~D.final_answer.str.contains("boxed")].sample(frac=1, random_state=12)

    def add(f, k, q, ans, sol, i):
        assert normalize_answer(extract_answer(sol), k) == normalize_answer(ans, k) != "", (q, ans, sol[-80:])
        rows.append({"id": f"sy_{f}-{i:05d}-self0", "family": "sy_" + f, "difficulty": 0, "answer_type": k, "question": q, "answer": ans, "solution": sol, "agree": 2, "asked": 2, "top": True})
    for k, (f, n, kind, ask) in KINDS.items():
        c = 0
        for r in D[D.subfamily == k].itertuples():
            q, sol, ans = r.question.strip(), r.reasoning.strip(), re.sub(r"^ANSWER:\s*|%$", "", r.final_answer.strip()); key = " ".join(q.lower().split())
            if key in seen or key in test or len(sol) > 1700 or "ANSWER" in sol or ans.startswith("("): continue
            mine = solve(k, q)
            if mine is None: S[k, "not read"] += 1; continue
            if mine.lower() != ans.lower(): S[k, "different"] += 1; S["example", k] = (q[:200], mine, ans); continue
            if kind == "integer" and not re.fullmatch(r"-?\d+", ans): continue
            if k not in ("mul1", "mul2") and not sums_ok(sol): S[k, "wrong sum"] += 1; continue
            q = q[0].upper() + q[1:]; seen.add(key); add(f, kind, q + ("\n" if "\n" in q else " ") + ask, ans, sol + f"\n\nANSWER: {ans}", len(rows)); c += 1; S[k, "ok"] += 1
            if c == n: break
    G = []
    for p in a.grid:
        for l in open(p, errors="replace"):
            try: G.append(json.loads(l))
            except ValueError: pass          # the first and last line of a piece are cut
    rng.shuffle(G); c = 0
    for r in G:
        if c == a.grids: break
        t = r["trace"] or []
        if not t or any("ruled out" in x or "ruling" in x for x in t) or r["n_houses"] < 3 or r["puzzle"] in seen: continue
        pos = houses(r); S["grid", "tried"] += 1
        if pos is None or any(pos[v] != i for i, w in enumerate(r["solution"]["rows"]) for v in w[1:]): S["grid", "left out"] += 1; continue
        H, R = r["solution"]["header"], r["solution"]["rows"]; j, i = rng.sample(range(1, len(H)), 2), rng.randrange(len(R)); x, y = R[i][j[0]], R[i][j[1]]; seen.add(r["puzzle"])
        if rng.random() < .4: q, ans, kind, end = f"In which house is the person with {H[j[0]].lower()} {x}? Answer with just the house number.", str(i + 1), "integer", f"{H[j[0]]} {x} is in house {i + 1}."
        else: q, ans, kind, end = f"What is the {H[j[1]].lower()} of the person with {H[j[0]].lower()} {x}? Answer with just that value, written as in the lists above.", y, "name", f"{H[j[0]]} {x} is in house {i + 1}, and so is {H[j[1]].lower()} {y}."
        s = "\n".join(x[0].upper() + x[1:] for x in t); add("house_grid", kind, r["puzzle"].strip() + "\n\n" + q, ans, f"I place one value at a time.\n{s}\nEvery house is full. {end}\n\nANSWER: {ans}", len(rows)); c += 1
    P, left = [], Counter()          # ext/probe.jsonl: 20 puzzles per kind that stay out of training, to see what a model can already do before and after
    rng.shuffle(rows); n = Counter(r["family"] for r in rows)
    for r in rows:
        if left[r["family"]] < 20: left[r["family"]] += 1; P.append(r)
    ids = {r["id"] for r in P}; rows = [r for r in rows if r["id"] not in ids]; make_more.save("ext/steps.jsonl", rows); make_more.save("ext/probe.jsonl", [{**{k: r[k] for k in ("family", "difficulty", "answer_type", "question", "answer")}, "id": "probe-" + r["id"][:-6], "solution": ""} for r in P])
    for k, v in S.items(): print(k, v)
    print(len(rows), dict(Counter(r["family"] for r in rows)), "longest solution", max(len(r["solution"]) for r in rows))

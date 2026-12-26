"""Fifty-seven more logic and aptitude types from the web, put in front of the 56 types that make_part_j.py wrote: ext/part_J.jsonl becomes 113 types.

<python with pandas, sympy> make_part_j_more.py --src <folder> [--n 120]     run make_part_j.py first
The folder holds: dm/ (Mathematics Dataset by DeepMind, Apache-2.0, files <split>_<module>.json), tasks/ (bAbI tasks, CC-BY-3.0), steps/ (bAbI-steps, MIT),
nl.parquet (NLGraph, Apache-2.0), rt.parquet (RuleTaker dev file, Apache-2.0), lb/ (LogicBench augmentation files, MIT; their dilemma and whom-to-believe questions are left out, because some of those answers are wrong).
All of these sources wrote their answers with programs or fixed logic rules. check() works an answer out again wherever it can read the question; a puzzle that differs is not used."""
import argparse, glob, itertools, json, math, random, re
from collections import Counter, defaultdict
from fractions import Fraction as Fr
import make_more
from make_part_j import PILE, BEAM

TF, YN = "The answer is True or False.", "The answer is yes or no."
AS = "The answer is the value or name exactly as it is written in the question, or the letter if there are lettered options."
MATHS = {"algebra__polynomial_roots": "The answer is every solution once, smallest first, separated by commas.", "algebra__linear_1d_composed": "", "algebra__linear_2d": "", "algebra__linear_2d_composed": "", "algebra__sequence_next_term": "", "arithmetic__nearest_integer_root": "",
         "arithmetic__add_or_sub_in_base": "The answer is a number written in the same base.", "arithmetic__mul_div_multiple": "The answer is an integer or a fraction in lowest terms.", "arithmetic__mixed": "The answer is an integer or a fraction in lowest terms.",
         "comparison__closest_composed": AS, "comparison__kth_biggest_composed": AS, "comparison__pair_composed": "The answer is True or False, or the letter or number asked for.",
         "comparison__sort_composed": "The answer is the comma-separated list, with letters kept as letters.", "measurement__conversion": "The answer is a plain number.",
         "measurement__time": "The answer is a number of minutes, or a time such as 4:24 PM.", "numbers__div_remainder_composed": "", "numbers__is_factor_composed": TF, "numbers__is_prime": TF, "numbers__gcd_composed": "",
         "numbers__lcm_composed": "", "numbers__list_prime_factors_composed": "The answer is the comma-separated list of different prime factors, smallest first.", "numbers__place_value_composed": "",
         "numbers__round_number_composed": "The answer is a plain number.", "polynomials__evaluate_composed": "", "polynomials__coefficient_named": "",
         "probability__swr_p_level_set": "The answer is a fraction in lowest terms.", "probability__swr_p_sequence": "The answer is a fraction in lowest terms."}
STORY = {2: "two_facts", 3: "three_facts", 4: "map_relations", 7: "carry_counting", 10: "either_or", 12: "pair_moves", 13: "pronoun_moves", 14: "time_of_day", 15: "simple_deduction", 16: "simple_induction",
         17: "shape_positions", 18: "size_order", 19: "give_directions"}
STEPS = "complextracking simpletracking listing pathfinding sizeorder spatialorder temporalorder temporaltracking".split()
GRAPH = "connectivity cycle flow matching".split()          # their Hamilton-path questions all have the answer Yes, so they teach nothing
RULES = {"if_then": ["modus_tollens"], "if_then_chain": ["hypothetical_syllogism"], "one_or_other": ["disjunctive_syllogism"]}
SAFE = re.compile(r"[0-9a-z +\-*/().]+"); NUM = "zero one two three four five six seven eight nine ten".split()
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7}


# ---------------------------------------------------------------- maths questions
def value(s, env):
    import sympy
    s = s.strip()
    if not SAFE.fullmatch(s) or re.search(r"[a-z]{2}|\d[a-z(]|\*\*\d{3}", s): raise ValueError(s)          # only plain sums with one-letter names are read
    return sympy.nsimplify(sympy.sympify(s, locals={**{c: sympy.Symbol(c) for c in "abcdefghijklmnopqrstuvwxyz"}, **env}), rational=True)


def given(text):
    """Values set by the sentences before the question, and the question itself."""
    import sympy
    env = {}; S = re.split(r"(?<=[^.])\. (?=[A-Z])", text.strip())
    for s in S[:-1]:
        m = re.fullmatch(r"Let (\w)\((\w)\) = (.+)", s)
        if m: env[m[1]] = sympy.Lambda(sympy.Symbol(m[2]), value(m[3], {k: v for k, v in env.items() if k != m[2]})); continue
        m = re.fullmatch(r"Let (\w) (?:=|be) (.+)", s)
        if m: env[m[1]] = value(m[2], env); continue
        m = re.fullmatch(r"Suppose (.+)", s)
        if not m: raise ValueError(s)
        E = [sympy.expand(value(a, env) - value(b, env)) for a, b in (e.split("=") for e in m[1].split(", "))]; R = sympy.solve(E, dict=True)
        if len(R) != 1: raise ValueError(s)
        env.update({str(k): v for k, v in R[0].items() if v.is_number})
    return env, S[-1]


def convert(q):
    """How many <unit> are there in <amount> <unit>, for plain amounts."""
    U = {"nanogram": ("g", -9), "microgram": ("g", -6), "milligram": ("g", -3), "gram": ("g", 0), "kilogram": ("g", 3), "tonne": ("g", 6), "nanometer": ("m", -9), "micrometer": ("m", -6), "millimeter": ("m", -3), "centimeter": ("m", -2), "meter": ("m", 0), "kilometer": ("m", 3),
         "millilitre": ("l", -3), "litre": ("l", 0), "nanolitre": ("l", -9), "microlitre": ("l", -6)}
    T = {"nanosecond": Fr(1, 10 ** 9), "microsecond": Fr(1, 10 ** 6), "millisecond": Fr(1, 1000), "second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}; Y = {"month": 1, "year": 12, "decade": 120, "century": 1200, "centurie": 1200, "millennium": 12000, "millennia": 12000}
    S = {"ng": "nanogram", "ug": "microgram", "mg": "milligram", "g": "gram", "kg": "kilogram", "t": "tonne", "nm": "nanometer", "um": "micrometer", "mm": "millimeter", "cm": "centimeter", "m": "meter", "km": "kilometer", "ml": "millilitre", "l": "litre", "ns": "nanosecond", "us": "microsecond", "ms": "millisecond", "s": "second"}
    def unit(w):
        w = S.get(w, w); w = w if w in Y else w.rstrip("s"); return ("time", Fr(T[w])) if w in T else ("year", Fr(Y[w])) if w in Y else (U[w][0], Fr(10) ** U[w][1])
    m = re.fullmatch(r"How many (\w+) are there in ([\d./]+) ?(?:of an? )?(\w+)\?", q); m = (m[2], m[3], m[1]) if m else re.fullmatch(r"(?:What is|Convert) ([\d./]+) ?(?:of an? )?(\w+) (?:in|to) (\w+)[.?]", q).groups()
    (a, x), (b, y) = unit(m[1]), unit(m[2]); v = Fr(m[0]) * x / y; i = 0
    if a != b: return None
    while v.denominator != 1 and i < 12: v *= 10; i += 1
    if v.denominator != 1: return None
    s = str(v.numerator).zfill(i + 1); return s if not i else s[:-i] + "." + s[-i:]


def options(q, env):
    m = re.findall(r"\((\w)\) (\S+)", q)
    if m: return [(k, value(v, env)) for k, v in m]
    return [(v, value(v, env)) for v in re.search(r"(?:in|Sort|Put) ((?:[^ ,]+, )+[^ ,]+?)(?:\?|\.$| in | from )", q)[1].split(", ")]


def maths(t, q):
    import sympy
    k = t.split("__")[1].replace("_composed", "")
    if k == "nearest_integer_root":
        m = re.fullmatch(r"What is (?:the (\w+) root of (\d+)|(\d+) to the power of 1/(\d+),) to the nearest integer\?", q)
        n, r = (int(m[2]), {"square": 2, "cube": 3, "third": 3, **{x + "th": i for i, x in enumerate(NUM)}, "fifth": 5, "eighth": 8, "ninth": 9}[m[1]]) if m[1] else (int(m[3]), int(m[4])); x = round(n ** (1 / r)); return str(min((x - 1, x, x + 1), key=lambda y: abs(sympy.Float(n, 40) ** sympy.Rational(1, r) - y)))
    if k == "is_prime": m = re.fullmatch(r"Is (\d+) (?:a )?(prime|composite)(?: number)?\?", q); return str(sympy.isprime(int(m[1])) == (m[2] == "prime"))
    if k == "sequence_next_term":
        s = [[int(x) for x in re.findall(r"-?\d+", q)]]
        while len(s[-1]) > 1 and any(s[-1]): s.append([b - a for a, b in zip(s[-1], s[-1][1:])])
        if any(s[-1]): return None
        return str(sum(x[-1] for x in s))
    if k == "add_or_sub_in_base":
        b, x, o, y = re.fullmatch(r"In base (\d+), what is (-?\w+) ([+-]) (-?\w+)\?", q).groups(); b = int(b); v = int(x, b) + int(y, b) * (1 if o == "+" else -1); d = ""; n = abs(v)
        while n: d = "0123456789abcdef"[n % b] + d; n //= b
        return ("-" if v < 0 else "") + (d or "0")
    if k == "time":
        c = lambda h, m, p: (int(h) % 12 + 12 * (p == "PM")) * 60 + int(m); m = re.fullmatch(r"How many minutes are there between (\d+):(\d+) (.M) and (\d+):(\d+) (.M)\?", q)
        if m: return str((c(*m.groups()[3:]) - c(*m.groups()[:3])) % 1440)
        m = re.fullmatch(r"What is (\d+) minutes (before|after) (\d+):(\d+) (.M)\?", q); v = (c(m[3], m[4], m[5]) + int(m[1]) * (1 if m[2] == "after" else -1)) % 1440; return f"{(v // 60 - 1) % 12 + 1}:{v % 60:02d} {'PM' if v >= 720 else 'AM'}"
    if k.startswith("swr"):
        w = re.search(r"\{(.+?)\}", q); B = Counter({a: int(b) for a, b in re.findall(r"(\w): (\d+)", w[1])}) if w else Counter(re.search(r"replacement from (\w+)", q)[1]); T = sum(B.values()); p = Fr(1)
        if k.endswith("sequence"):
            for i, c in enumerate(re.search(r"sequence (\w+)", q)[1]): p *= Fr(B[c], T - i); B[c] -= 1
            return str(p)
        need = re.findall(r"(\d+) ([a-z])\b", re.search(r"picking (.+?)(?: when|\.$|\?)", q)[1]); 
        for n, c in need: p *= math.comb(B[c], int(n))
        return str(p / math.comb(T, sum(int(n) for n, _ in need)))
    if k in ("mixed", "mul_div_multiple"): return str(value(re.sub(r"^(?:What is the value of|What is|Calculate|Evaluate) |[.?]$", "", q), {}))
    if k == "coefficient_named":
        m = re.fullmatch(r"(?:Express|Rearrange) (.+?) (?:in the form|to the form|as|to) (.+?) (?:and give|and) (\w)\.", q); x = [c for c in set(re.findall("[a-z]", m[1])) if c in m[2]]; x = sympy.Symbol(x[0]); w = value(m[2], {}).coeff(sympy.Symbol(m[3])); return str(sympy.Poly(value(m[1], {}), x).coeff_monomial(w))
    if k == "polynomial_roots":
        m = re.fullmatch(r"(?:Solve|Let|Suppose|Determine \w so that|What is \w in|Find \w such that) (.+?) = (.+?)(?: for (\w))?[.?](?: (?:What is|Calculate|Determine) \w[.?])?", q); e = value(m[1], {}) - value(m[2], {}); R = sympy.roots(e, list(e.free_symbols)[0]); R = [r for r in R if r.is_rational] if sum(R.values()) == sympy.degree(e) else []; return ", ".join(map(str, sorted(R)))
    if k == "conversion": return convert(q)
    env, q = given(q); m = re.fullmatch(r"Solve (.+) for (\w)\.", q)
    if m:
        E = [value(a, env) - value(b, env) for a, b in (e.split("=") for e in m[1].split(", "))]; R = sympy.solve(E, dict=True); return str(R[0][sympy.Symbol(m[2])]) if len(R) == 1 else None
    if k == "evaluate": m = re.fullmatch(r"(?:What is|Give|Calculate|Determine) (\w\(.+\))[.?]", q); return str(value(m[1], env))
    if k == "kth_biggest":
        m = re.search(r"(?:the (\w+) )?(biggest|smallest) value|(\w+) (biggest|smallest)", q); o = ORD.get(m[1] or "first", 0) if m[2] else 0; O = options(q, env); O.sort(key=lambda x: x[1], reverse="biggest" in q); return O[o - 1][0] if o and len({v for _, v in O}) == len(O) else None
    if k == "closest":
        c = re.search(r"(?:closest|nearest) to (\S+?)(?:\?| in|  )", q)[1]; O = sorted((abs(v - value(c, env)), n) for n, v in options(q.split(" to " + c, 1)[1], env)); return O[0][1] if O[0][0] != O[1][0] else None
    if k == "sort":
        if "(a)" in q or re.search("ascending|increasing", q) and re.search("descending|decreasing", q): return None
        O = options(q, env); O.sort(key=lambda x: x[1], reverse=bool(re.search("descending|decreasing", q))); return ", ".join(n for n, _ in O) if len({v for _, v in O}) == len(O) else None
    if k == "pair":
        m = re.fullmatch(r"Is (\S+) (less than or equal to|greater than or equal to|at least as big as|at most as big as|less than|greater than|smaller than|bigger than|equal to) (\S+)\?", q)
        if m: a, b = value(m[1], env), value(m[3], env); o = m[2]; return str(bool(a <= b if "less than or" in o or "most" in o else a >= b if "greater than or" in o or "least" in o else a < b if o.startswith(("less", "smaller")) else a > b if o.startswith(("greater", "bigger")) else a == b))
        m = re.fullmatch(r"Which is (smaller|bigger|greater): (\S+) or (\S+)\?", q); a, b = value(m[2], env), value(m[3], env); return None if a == b else (m[2] if (a < b) == (m[1] == "smaller") else m[3])
    if k == "div_remainder": m = re.search(r"when (.+) is divided by (.+?)[.?]$", q); return str(value(m[1], env) % value(m[2], env))
    if k == "is_factor":
        m = re.fullmatch(r"Is (.+) a factor of (.+)\?", q) or re.fullmatch(r"Does (.+) divide (.+)\?", q); n = re.fullmatch(r"Is (.+) (?:a multiple of|divisible by) (.+)\?", q); a, b = (m[1], m[2]) if m else (n[2], n[1]); return str(value(b, env) % value(a, env) == 0)
    if k == "gcd": m = re.search(r"(?:factor|divisor) of (.+) and (.+?)[.?]$", q); return str(math.gcd(int(value(m[1], env)), int(value(m[2], env))))
    if k == "lcm":
        m = re.search(r"(?:multiple of|denominator of) (.+) and (.+?)[.?]$", q); a, b = value(m[1], env), value(m[2], env); return str(math.lcm(int(a), int(b)) if "multiple" in q else math.lcm(a.q, b.q))
    if k == "list_prime_factors": m = re.search(r"prime factors of (.+?)[.?]$", q); return ", ".join(map(str, sympy.primefactors(int(value(m[1], env)))))
    if k == "round_number":
        import decimal
        v = None; m = re.search(r"(?:What is|Round) (\S+) (?:rounded )?to (?:the nearest )?(.+?)[.?]$", q); w = m[2].replace("one ", "1 ").replace("ten thousand", "10000").replace("one hundred", "100")
        p = {**{n: i for i, n in enumerate(NUM)}, **{str(i): i for i in range(11)}, "1": 1}[w.split()[0]] if "decimal" in w else -{"10": 1, "100": 2, "1000": 3, "10000": 4, "100000": 5, "1000000": 6, "ten": 1, "hundred": 2, "thousand": 3, "integer": 0, "1000 thousand": 3, "hundred thousand": 5, "million": 6}[w]
        v = value(m[1], env); n = abs(Fr(int(v.p), int(v.q))) * Fr(10) ** p; n = int(n + Fr(1, 2)); r = Fr(n) / Fr(10) ** p; d = decimal.Decimal(r.numerator) / decimal.Decimal(r.denominator); return ("-" if v < 0 and n else "") + (format(d.normalize(), "f") if n else "0")
    if k == "place_value": m = re.search(r"What is the (.+) digit of (.+)\?", q); return str(abs(int(value(m[2], env))) // 10 ** "units,tens,hundreds,thousands,ten thousands,hundred thousands,millions".split(",").index(m[1]) % 10)
    return None


# ---------------------------------------------------------------- short stories
SIDE = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0), "above": (0, 1), "below": (0, -1), "right": (1, 0), "left": (-1, 0)}


def places(P, pat):
    """Coordinates of everything that is joined to the first thing by 'A is <side> of B' lines."""
    L = defaultdict(list)
    for a, s, b in re.findall(pat, P): dx, dy = SIDE[s]; L[b].append((a, dx, dy)); L[a].append((b, -dx, -dy))
    return L


def story(t, P, q):
    W = "bathroom|bedroom|hallway|kitchen|garden|office|school|park|cinema"; ls = P.strip().split("\n")
    if t in (2, 3, 7, 12, 13):
        at, has, hist, last = {}, {}, defaultdict(list), []
        def see(o):
            p = at.get(has[o]) if o in has else None
            if p and (not hist[o] or hist[o][-1] != p): hist[o].append(p)
        for l in ls:
            who = re.findall(r"\b(Mary|John|Daniel|Sandra|Bill|Fred|Jeff|Julie)\b", l); m = re.search(r"\b(went|moved|travelled|journeyed)\b.*\b(" + W + r")\b", l)
            if m:
                who = who or last; last = who
                for w in who:
                    at[w] = m[2]
                    for o in [o for o in has if has[o] == w]: see(o)
            elif re.search(r"\b(got|took|grabbed|picked up)\b", l): o = re.search(r"the (\w+)", l)[1]; has[o] = who[0]; see(o)
            elif re.search(r"\b(dropped|left|discarded|put down)\b", l): has.pop(re.search(r"the (\w+)", l)[1], None)
            elif m := re.search(r"(\w+) (?:gave|passed|handed) the (\w+) (?:there )?to (\w+)", l): has[m[2]] = m[3]; see(m[2])
            else: raise ValueError(l)
        if t == 7: return NUM[sum(v == re.search(r"is (\w+) carrying", q)[1] for v in has.values())].replace("zero", "none")
        x = re.search(r"Where (?:is|was) (?:the )?(\w+)", q)[1]
        if t == 3: h, y = hist[x], re.search(r"before the (\w+)", q)[1]; i = len(h) - 1 - h[::-1].index(y); return h[i - 1] if i else None
        return hist[x][-1] if t == 2 else at[x]
    if t == 4:
        R = re.findall(r"The (\w+) is (north|south|east|west) of the (\w+)", P); m = re.fullmatch(r"What is (north|south|east|west) of the (\w+)\?", q)
        A = {a for a, s, b in R if (s, b) == (m[1], m[2])} if m else {b for a, s, b in R if (a, s) == re.fullmatch(r"What is the (\w+) (\w+) of\?", q).groups()}; return A.pop() if len(A) == 1 else None
    if t == 10:
        w, x = re.fullmatch(r"Is (\w+) in the (\w+)\?", q).groups(); l = [l for l in ls if l.startswith(w + " ")][-1]; S = set(re.findall(W, l)); return "no" if x not in S else "maybe" if "either" in l else "yes"
    if t == 14:
        w, x = re.fullmatch(r"Where was (\w+) before the (\w+)\?", q).groups(); T = ["yesterday", "this morning", "this afternoon", "this evening"]; V = {[i for i, z in enumerate(T) if z in l.lower()][0]: re.findall(W, l)[0] for l in ls if re.search(rf"\b{w}\b", l)}; V = [V[i] for i in sorted(V)]
        return V[V.index(x) - 1] if V.count(x) == 1 and V.index(x) else None
    one = lambda s: {"mice": "mouse", "wolves": "wolf", "sheep": "sheep", "cats": "cat"}.get(s.lower(), s.lower())
    if t == 15: w = re.search(r"What is (\w+) afraid", q)[1]; k = [one(b) for a, b in re.findall(r"(\w+) is an? (\w+)", P) if a.lower() == w.lower()][0]; return [one(b) for a, b in re.findall(r"(\w+) are afraid of (\w+)", P) if one(a) == k][0]
    if t == 16:
        w = re.search(r"What color is (\w+)", q)[1]; K = dict(re.findall(r"(\w+) is an? (\w+)", P)); C = {a: c for a, c in re.findall(r"(\w+) is (\w+)\.", P) if c not in ("a", "an")}; S = {C[a] for a in K if K[a] == K[w] and a in C}; return S.pop() if len(S) == 1 else None
    if t == 17:
        L = places(P, r"The ([\w ]+?) is (?:to the )?(left|right|above|below) (?:of )?the ([\w ]+)\."); a, s, b = re.fullmatch(r"Is the ([\w ]+?) (?:to the )?(left|right|above|below) (?:of )?the ([\w ]+)\?", q).groups(); D = {b: (0, 0)}; Q = [b]
        for u in Q:
            for v, x, y in L[u]:
                if v not in D: D[v] = (D[u][0] + x, D[u][1] + y); Q.append(v)
        return "yes" if sum(i * j for i, j in zip(D[a], SIDE[s])) > 0 else "no"
    if t == 18:
        G = defaultdict(set)
        for a, r, b in re.findall(r"The ([\w ]+?) (fits inside|is bigger than) the ([\w ]+)\.", P): G[b if r[0] == "f" else a].add(a if r[0] == "f" else b)
        m = re.fullmatch(r"Is the ([\w ]+?) bigger than the ([\w ]+)\?", q); n = re.fullmatch(r"Does the ([\w ]+?) fit in the ([\w ]+)\?", q); a, b = (m[1], m[2]) if m else (n[2], n[1])
        def under(x):
            S, Q = set(), [x]
            for u in Q: Q += [v for v in G[u] - S if not S.add(v)]
            return S
        return "yes" if b in under(a) else "no" if a in under(b) else None
    if t == 19:
        L = places(P, r"The (\w+) is (north|south|east|west) of the (\w+)"); a, b = re.search(r"from the (\w+) to the (\w+)", q).groups(); N = {v: k for k, v in list(SIDE.items())[:4]}
        A = {f"{N[x, y]} {N[z, w]}" for u, x, y in L[a] for v, z, w in L[u] if v == b}; return A.pop() if len(A) == 1 else None


def order(P, q):
    """yes / no / unknown for 'is A <relation> B', by following the lines of the same direction."""
    R = {"larger|bigger|greater": ("s", 1), "smaller|tinier": ("s", -1), "north": ("n", 1), "south": ("n", -1), "east": ("e", 1), "west": ("e", -1), "in front|ahead": ("f", 1), "behind": ("f", -1), "right": ("r", 1), "left": ("r", -1), "later|after": ("t", 1), "earlier|before|prior|previous": ("t", -1)}
    G = defaultdict(set); f = lambda s: next(v for k, v in R.items() if re.search(rf"\b(?:{k})\b", s))
    end = r"((?:to the )?(?:larger|bigger|greater|smaller|tinier|north|south|east|west|in front|ahead|behind|right|left|later|after|earlier|before|prior|previous)\b(?: than| of| to)?) (?:the )?([\w ]+)"
    for l in P.strip().split("\n"):
        a, r, b = re.fullmatch(r"(?:The )?([\w ]+?) (?:is|was) " + end + r"\.", l).groups(); k, s = f(r); G[k, a.lower() if s > 0 else b.lower()].add(b.lower() if s > 0 else a.lower())
    a, r, b = re.fullmatch(r"(?:Is|Was) (?:the )?([\w ]+?) " + end + r"\?", q).groups(); k, s = f(r); a, b = (a.lower(), b.lower()) if s > 0 else (b.lower(), a.lower())
    def far(x):
        S, Q = set(), [x]
        for u in Q: Q += [v for v in G[k, u] - S if not S.add(v)]
        return S
    return "yes" if b in far(a) else "no" if a in far(b) else "unknown"


def path(P, q):
    """The only way from one place to another over the 'is north of' lines; None if there are several."""
    G = defaultdict(set); [(G[a].add(b), G[b].add(a)) for a, b in re.findall(r"The ([\w ]+?) is (?:to the )?(?:north|south|east|west) of the ([\w ]+)\.", P)]; a, b = re.search(r"from the ([\w ]+) to the ([\w ]+)\?", q).groups()
    def walk(u, seen): return [[u]] if u == b else [[u] + p for v in G[u] - seen for p in walk(v, seen | {v})]
    R = walk(a, {a}); return "unknown" if not R else ", ".join(R[0]) if len(R) == 1 else "several"


def graph(t, q):
    if t == "flow":
        C = defaultdict(int); m = re.search(r"from node (\d+) to node (\d+)\?", q); s, e = m[1], m[2]; F = 0
        for a, b, c in re.findall(r"from node (\d+) to node (\d+) with capacity (\d+)", q): C[a, b] += int(c)
        V = {x for k in list(C) for x in k}
        while True:
            pre = {s: None}; Q = [s]
            for u in Q: Q += [v for v in V if v not in pre and C[u, v] > 0 and not pre.update({v: u})]
            if e not in pre: return str(F)
            p = []; v = e
            while v != s: p.append((pre[v], v)); v = pre[v]
            c = min(C[k] for k in p); F += c
            for a, b in p: C[a, b] -= c; C[b, a] += c
    if t == "matching":
        J = defaultdict(list); M = {}; [J[a].append(b) for a, b in re.findall(r"Applicant (\d+) is interested in job (\d+)", q)]
        def go(a, S):
            for j in J[a]:
                if j not in S:
                    S.add(j)
                    if j not in M or go(M[j], S): M[j] = a; return True
            return False
        return str(sum(go(a, set()) for a in list(J)))
    n = int(re.search(r"numbered from 0 to (\d+)", q)[1]) + 1; E = [(int(a), int(b)) for a, b in re.findall(r"\((\d+),(\d+)\)", q)]; A = defaultdict(set); [(A[a].add(b), A[b].add(a)) for a, b in E]
    U = list(range(n)); f = lambda x: x if U[x] == x else f(U[x]); loop = False
    for a, b in E: a, b = f(a), f(b); loop |= a == b; U[a] = b
    if t == "cycle": return "Yes" if loop else "No"
    m = re.search(r"between node (\d+) and node (\d+)\?", q); return "Yes" if f(int(m[1])) == f(int(m[2])) else "No"


def kind(a): return "integer" if re.fullmatch(r"-?\d+", a) else "sequence" if ", " in a else "word"


def source(src):
    """(type, question, answer, our own answer or None) for every puzzle of the six sources."""
    import pandas as pd
    def ours(f, *x):
        try: r = f(*x); return None if r is None else str(r)
        except (TypeError, AttributeError, KeyError, IndexError, ValueError, StopIteration, NotImplementedError, SyntaxError, ZeroDivisionError): return None
    rng = random.Random(27)
    for t, hint in MATHS.items():
        R = [(q, a) for s in ("train-easy", "train-medium") for q, a in re.findall(r'"q": "([^"\\]*)(?:\\n)?",\s*"a": "([^"\\]*?)(?:\\n)?"', open(f"{src}/dm/{s}_{t}.json").read()) if len(q) < 400 and (t != "measurement__conversion" or len(a) < 9)]; rng.shuffle(R)
        for q, a in R: yield "dm_" + t.split("__")[1].replace("linear_2d_composed", "linear_2d_steps").replace("_composed", ""), q.strip() + (" " + hint if hint else ""), a.strip(), lambda q=q, t=t: ours(maths, t, q.strip())
    for i, n in STORY.items():
        d = pd.read_parquet(glob.glob(f"{src}/tasks/*task_{i}-*train*")[0]); hint = {7: "The answer is a number word, or none.", 10: "The answer is yes, no or maybe.", 14: "", 17: YN, 18: YN, 19: "The answer is the two directions in order, separated by a space, such as north east."}.get(i, "The answer is one word.") or "The answer is one word."
        for r in d.sample(frac=1, random_state=3).itertuples():
            if len(r.passage) < 1700: yield "st_" + n, r.passage.strip() + "\n" + r.question.strip() + " " + hint, r.answer.strip(), lambda i=i, r=r: ours(story, i, r.passage, r.question.strip())
    for n in STEPS:
        for r in pd.read_parquet(f"{src}/steps/dataset_{n}_{n}-test.parquet").sample(frac=1, random_state=3).itertuples():
            if r.leaf in ("OrderRequestHow", "PathFindingRequestHow"): continue
            a = list(r.answer); u = r.leaf_label == "unknown"; none = a[0] in ("nobody", "nothing", "nowhere"); a = "unknown" if u else a[0] if none or n not in ("listing", "pathfinding") else ", ".join(a if n == "pathfinding" else sorted(a))
            hint = ("The answer is the places in order from start to end, separated by commas, or unknown if it can't be known." if n == "pathfinding" else "The answer is the names in alphabetical order, separated by commas, or nobody, or nothing, or unknown if it can't be known." if n == "listing"
                    else "The answer is yes, no, or unknown if it can't be known." if "Polar" in r.leaf else "The answer is before, after, or unknown if it can't be known." if "When" in r.leaf else "The answer is the name asked for, or nobody, nothing or nowhere, or unknown if it can't be known.")
            yield "bs_" + n, r.world_enumerate.strip() + "\n" + r.story.strip() + "\n" + r.question.strip() + " " + hint, a, lambda n=n, r=r: ours(order, r.story, r.question.strip()) if n.endswith("order") else ours(path, r.story, r.question.strip()) if n == "pathfinding" else None
    d = pd.read_parquet(f"{src}/nl.parquet"); d = d[d.Question.str.len() < 1100].sample(frac=1, random_state=3)
    for r in d.itertuples():
        if r.Task in GRAPH:
            q = re.sub(r" Your main answer should .*$", "", r.Question.strip(), flags=re.S)
            if r.Task == "matching": q = q.split("Q: ")[0] + "Q: What is the largest number of applicants that can find a job they are interested in? The answer is an integer."
            else: q += " The answer is an integer." if r.Task == "flow" else " The answer is Yes or No."
            yield "gr_" + r.Task, q, str(r.Answer).strip().split("\n")[0].strip(), lambda r=r: ours(graph, r.Task, r.Question)
    d = pd.read_parquet(f"{src}/rt.parquet").sample(frac=1, random_state=3)
    for r in d.itertuples():
        c = {"depth-2": "rule_theory", "depth-3": "rule_theory", "NatLang": "rule_story", "depth-3ext-NatLang": "rule_story"}.get(r.config)
        if c and len(r.context) < 1100: yield "rt_" + c, r.context.strip() + f"\n\nAnything that can't be worked out from the text counts as false. Is this statement true or false: {r.question.strip()} The answer is true or false.", "true" if r.label == "entailment" else "false", lambda: None
    for n, P in RULES.items():
        R = [(s["context"].strip(), x["question"].strip(), x["answer"].strip()) for p in P for l in {"one_or_other": ["propositional_logic"]}.get(n, ["propositional_logic", "first_order_logic"])
             for s in next(v for v in json.load(open(f"{src}/lb/{l}_{p}_data_instances.json")).values() if isinstance(v, list)) for x in s["qa_pairs"]]; R = [r for r in R if not re.search("mustn't|shouldn't", r[1])]; R = [tuple(x.replace("tshe", "the").replace(" ther ", " this ") for x in r) for r in R]; rng.shuffle(R)
        for c, q, a in R: yield "lb_" + n, f"{c}\n{q[0].upper() + q[1:]} The answer is yes only if it must follow from the text, otherwise no.", a, lambda: None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--n", type=int, default=120); a = ap.parse_args()
    from evaluate import normalize_answer
    k, per, seen, out, C = Counter(), Counter(), set(), [], defaultdict(Counter); few = {"True", "False", "yes", "no", "Yes", "No", "true", "false", "unknown", "maybe", "nobody", "nothing", "none"}
    for f, q, t, ours in source(a.src):
        lim = a.n // 2 if t in ("True", "False", "yes", "no", "Yes", "No", "true", "false") else a.n // 3 if t in few else a.n // 5
        if f in ("bs_sizeorder", "bs_spatialorder", "bs_temporalorder", "st_either_or"): lim = a.n // 3
        if f in ("st_time_of_day", "st_two_facts", "st_three_facts", "st_pair_moves", "st_pronoun_moves", "st_simple_deduction", "st_simple_induction", "st_map_relations", "st_carry_counting", "dm_nearest_integer_root", "dm_pair", "gr_matching"): lim = a.n // 2
        if k[f] >= a.n or per[f, t] >= lim or " ".join(q.split()) in seen or not normalize_answer(t, kind(t)): continue
        s = ours(); C[f]["unread" if s is None else "same" if s == t else "different"] += 1
        if s not in (None, t):
            if C[f]["different"] <= 2: print("DIFFERENT", f, "|", q[-260:].replace("\n", " / "), "| theirs", t, "| ours", s)
            continue
        seen.add(" ".join(q.split())); k[f] += 1; per[f, t] += 1; out.append({"id": f"p-rv_{f}-{k[f]:05d}", "family": "rv_" + f, "difficulty": 0, "answer_type": kind(t), "question": q, "answer": t, "solution": ""})
    for f in k: print(f, k[f], dict(C[f]))
    old = [json.loads(l) for l in open("ext/part_J.jsonl")]; names = {"rv_" + x for x in PILE + BEAM}; old = [r for r in old if r["family"] in names]; best = {"rv_" + x for x in PILE[:12] + BEAM[:12]}
    G = [out + [r for r in old if r["family"] in best], [r for r in old if r["family"] not in best]]; random.Random(9).shuffle(G[0]); R = G[0] + G[1]
    assert len({r["id"] for r in R}) == len({r["question"] for r in R}) == len(R)
    make_more.save("ext/part_J.jsonl", R); print("new", len(out), "types", len(k), "| whole part J", len(R), "types", len({r["family"] for r in R}), "| worked out again", sum(c["same"] for c in C.values()), "different", sum(c["different"] for c in C.values()))

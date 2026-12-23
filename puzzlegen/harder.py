"""Harder versions (difficulty 4-5) of the eight official puzzle types, with solutions in the organisers' style."""
from fractions import Fraction as F
from math import isqrt, gcd
import datetime as dt
from .core import *
from .csp import Clue, Problem, Writer, pick_clues, explain


def oneof(xs, conj="or"):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {conj} " + xs[-1]


# ------------------------------------------------------------------ seating
def _row_clues(rng, ppl, sol, n):
    C = []
    seat = {s: p for p, s in sol.items()}
    for a in ppl:
        s = sol[a]
        if rng.random() < .5:
            C.append(Clue([a], lambda x, s=s: x == s, f"{a} sits {ORD[s]} from the left end."))
        else:
            C.append(Clue([a], lambda x, s=s: x == s, f"{a} sits {ORD[n + 1 - s]} from the right end."))
        if s in (1, n):
            C += [Clue([a], lambda x: x in (1, n), f"{a} sits at one of the ends.")] * 2
        else:
            C.append(Clue([a], lambda x: x not in (1, n), f"{a} does not sit at either end."))
        for b in ppl:
            if a == b:
                continue
            d = sol[b] - s
            if d > 0:
                k = d
                if k == 1:
                    C.append(Clue([a, b], lambda x, y: y - x == 1, f"{a} sits immediately to the left of {b}."))
                    C.append(Clue([a, b], lambda x, y: y - x == 1, f"{b} sits immediately to the right of {a}."))
                    C.append(Clue([a, b], lambda x, y: abs(y - x) == 1, f"{a} and {b} are neighbours."))
                elif k <= 4:
                    C.append(Clue([a, b], lambda x, y, k=k: y - x == k, f"{b} sits {ORD[k]} to the right of {a}."))
                    C.append(Clue([a, b], lambda x, y, k=k: y - x == k, f"{a} sits {ORD[k]} to the left of {b}."))
                if k >= 2:
                    C.append(Clue([a, b], lambda x, y, k=k: abs(y - x) == k,
                                  f"Exactly {NUM[k - 1]} {'person sits' if k == 2 else 'people sit'} between {a} and {b}."))
                    if rng.random() < .3:
                        C.append(Clue([a, b], lambda x, y: abs(y - x) != 1, f"{a} and {b} are not neighbours."))
                if rng.random() < .4:
                    C.append(Clue([a, b], lambda x, y: x < y, f"{a} sits somewhere to the left of {b}."))
        if 1 < s < n:
            l, r = seat[s - 1], seat[s + 1]
            C.append(Clue([a, l, r], lambda x, y, z: {y, z} == {x - 1, x + 1}, f"{a} sits between {l} and {r}, next to both."))
    return C


def _ring_clues(rng, ppl, sol, n):
    C = []
    for a in ppl:
        for b in ppl:
            if a == b:
                continue
            d = (sol[b] - sol[a]) % n        # clockwise steps from a to b; clockwise neighbour is on the left (facing centre)
            if d <= 3:
                w = "immediately" if d == 1 else ORD[d]
                C.append(Clue([a, b], lambda x, y, d=d: (y - x) % n == d, f"{b} sits {w} to the left of {a}."))
                C.append(Clue([a, b], lambda x, y, d=d: (y - x) % n == d, f"{a} sits {w} to the right of {b}."))
            if d == 1:
                C.append(Clue([a, b], lambda x, y: (y - x) % n in (1, n - 1), f"{a} and {b} are immediate neighbours."))
            if n % 2 == 0 and d == n // 2 and a < b:
                C += [Clue([a, b], lambda x, y: (y - x) % n == n // 2, f"{a} sits directly opposite {b}.")] * 2
            if d not in (1, n - 1) and a < b and rng.random() < .3:
                C.append(Clue([a, b], lambda x, y: (y - x) % n not in (1, n - 1), f"{a} and {b} are not immediate neighbours."))
    return C


@family("seating", "harder")
def seating(rng, d):
    n = rng.choice([7, 8] if d <= 4 else [8, 9])
    ppl = rng.sample(NAMES, n)
    perm = ppl[:]
    rng.shuffle(perm)
    sol = {p: i + 1 for i, p in enumerate(perm)}
    at = Writer(lambda v, xs: f"{v} is in seat {oneof(xs)}",
                lambda g, p, v: f"Seat {p} can only go to {v}, so {v} is in seat {p}." if v else f"Nobody can take seat {p}.")
    ring = rng.random() < .5
    pool = (_ring_clues if ring else _row_clues)(rng, ppl, sol, n)
    rng.shuffle(pool)
    if ring:
        anchor = ppl[0]
        sh = sol[anchor] - 1
        sol = {p: (s - 1 - sh) % n + 1 for p, s in sol.items()}
        P = pick_clues(rng, [ppl], n, sol, pool, rng.choice([0, 1]), fix={anchor: 1})
        intro = rng.choice([
            f"{NUM[n].capitalize()} friends, {join(ppl)}, sit around a round table at equal distances, all facing the centre. Left and right are from each person's own point of view.",
            f"{join(ppl)} are seated around a circular table, evenly spaced and facing the centre. Left and right are as seen by the people seated."])
        head = (f"Only relative positions matter, so put {anchor} in seat 1 and number the seats 1 to {n} clockwise as seen from above. "
                "Facing the centre, the next seat clockwise is on a person's left and the next seat anticlockwise is on their right.")
    else:
        P = pick_clues(rng, [ppl], n, sol, pool, rng.choice([0, 1]))
        face = rng.choice(["north", "south"])
        intro = rng.choice([
            f"{NUM[n].capitalize()} people, {join(ppl)}, sit in a single row of {n} seats, all facing {face}. Left and right are from the point of view of the people seated.",
            f"{join(ppl)} are standing in a line, side by side, all facing {face}. Left and right are from their own point of view."])
        head = f"Number the seats 1 to {n} from the left end; 'immediately to the left' means one seat number lower."
    seat = {s: p for p, s in sol.items()}
    a = rng.choice(ppl)
    kind = rng.choice(["rel", "rel", "abs", "between"])
    if kind == "rel" or (kind == "abs" and ring):
        k, side = rng.choice([1, 2, 3]), rng.choice(["left", "right"])
        step = k if (side == "left") == ring else -k
        t = sol[a] + step
        if ring:
            t = (t - 1) % n + 1
        elif not 1 <= t <= n:
            raise Retry
        q = f"Who sits {'immediately' if k == 1 else ORD[k]} to the {side} of {a}?"
        lines, D = explain(P, at, [a, seat[t]])
        lines.append(f"{a} is in seat {sol[a]}; {k} seat{'s' if k > 1 else ''} to the {side} is seat {t}, which is {seat[t]}.")
        ans, ty = seat[t], "name"
    elif kind == "abs":
        s = rng.randint(1, n)
        q = f"Who sits {ORD[s]} from the left end?" if rng.random() < .5 else f"Who sits {ORD[n + 1 - s]} from the right end?"
        lines, D = explain(P, at, [seat[s]])
        lines.append(f"The position asked about is seat {s}, which is {seat[s]}.")
        ans, ty = seat[s], "name"
    else:
        b = rng.choice([p for p in ppl if p != a])
        lines, D = explain(P, at, [a, b])
        if ring:
            side = rng.choice(["left", "right"])
            dd = (sol[b] - sol[a]) % n if side == "left" else (sol[a] - sol[b]) % n
            q = f"Counting from {a} towards {a}'s {side}, how many people sit between {a} and {b}?"
            lines.append(f"{a} is in seat {sol[a]} and {b} is in seat {sol[b]}. Going {'clockwise' if side == 'left' else 'anticlockwise'}, "
                         f"{b} is {dd} seat{'s' if dd > 1 else ''} away, so {dd - 1} in between.")
        else:
            dd = abs(sol[a] - sol[b])
            q = f"How many people sit between {a} and {b}?"
            lines.append(f"{a} is in seat {sol[a]} and {b} is in seat {sol[b]}, so {dd} - 1 = {dd - 1} in between.")
        ans, ty = dd - 1, "integer"
    text = intro + "\n\n" + "\n".join(f"{i + 1}. {c.text}" for i, c in enumerate(P.clues)) + f"\n\n{q}"
    return text, ans, ty, head + "\n" + "\n".join(lines)


# ------------------------------------------------------------------ scheduling
SCHED = [
    ("speakers", "talk", "gives a talk", {"topic": "Biology Chemistry Economics History Law Physics Statistics Geology".split(),
                                          "city": CITIES}),
    ("doctors", "shift", "works a shift", {"ward": "Cardiology Maternity Neurology Oncology Paediatrics Surgery Trauma Radiology".split(),
                                           "city": CITIES}),
    ("students", "viva", "has a viva", {"subject": "Algebra Botany Civics Drama Geography Music Sanskrit Zoology".split(),
                                        "city": CITIES}),
]


@family("scheduling", "harder")
def scheduling(rng, d):
    n = 6 if d <= 4 else rng.choice([6, 7])
    ppl = rng.sample(NAMES, n)
    who, ev, does, attrs = rng.choice(SCHED)
    an = rng.choice(list(attrs))
    vals = rng.sample(attrs[an], n)
    use2 = rng.random() < .75
    groups = [ppl] + ([vals] if use2 else [])
    sol = {}
    for g in groups:
        ds = list(range(1, n + 1))
        rng.shuffle(ds)
        sol.update(zip(g, ds))
    lab = {**{p: f"{p}'s {ev}" for p in ppl}, **{v: f"the {v} {ev}" for v in vals}}
    allv = [v for g in groups for v in g]
    C = []
    for a in allv:
        s = sol[a]
        C.append(Clue([a], lambda x, s=s: x == s, f"{lab[a]} is on {DAYS[s - 1]}."))
        o = rng.choice([x for x in range(1, n + 1) if x != s])
        C.append(Clue([a], lambda x, o=o: x != o, f"{lab[a]} is not on {DAYS[o - 1]}."))
        if s <= 2:
            C.append(Clue([a], lambda x: x <= 2, f"{lab[a]} is on Monday or Tuesday."))
        for b in allv:
            if a == b:
                continue
            k = sol[b] - s
            same = (a in ppl) == (b in ppl)
            if k == 0:
                C += [Clue([a, b], lambda x, y: x == y, f"{lab[a]} and {lab[b]} are on the same day." if rng.random() < .3 else
                           (f"{a} has the {b} {ev}." if a in ppl else f"{b} has the {a} {ev}."))] * 2
            elif k == 1:
                C += [Clue([a, b], lambda x, y: y - x == 1, f"{lab[b]} is on the day immediately after {lab[a]}."),
                      Clue([a, b], lambda x, y: y - x == 1, f"{lab[a]} is on the day immediately before {lab[b]}.")]
            elif k > 1:
                C.append(Clue([a, b], lambda x, y, k=k: abs(y - x) == k, f"There {'is exactly one day' if k == 2 else f'are exactly {NUM[k - 1]} days'} between {lab[a]} and {lab[b]}."))
                if rng.random() < .6:
                    C.append(Clue([a, b], lambda x, y: x < y, f"{lab[a]} is on an earlier day than {lab[b]}."))
            if k != 0 and not same and rng.random() < .15:
                C.append(Clue([a, b], lambda x, y: x != y, f"{a if a in ppl else b} does not have the {b if a in ppl else a} {ev}."))
    for c in C:
        c.text = c.text[0].upper() + c.text[1:]
    rng.shuffle(C)
    P = pick_clues(rng, groups, n, sol, C, rng.choice([0, 1, 2]), max_clues=16)
    if sum(len(c.vars) == 1 and "not" not in c.text for c in P.clues) > n // 2 + (2 if use2 else 0):
        raise Retry
    W = Writer(lambda v, xs: f"{lab[v]} is on {oneof([DAYS[x - 1] for x in xs])}",
               lambda g, p, v: f"Only {lab[v]} can be on {DAYS[p - 1]}, so {lab[v]} is on {DAYS[p - 1]}." if v else f"Nothing can be on {DAYS[p - 1]}.")
    kind = rng.choice(["day", "who", "attr"] if use2 else ["day", "whoday"])
    p = rng.choice(ppl)
    inv = {sol[v]: v for v in vals} if use2 else {}
    if kind == "day":
        t = rng.choice(allv)
        q, ans, ty, qv = f"On which day is {lab[t]}?", DAYS[sol[t] - 1], "day", [t]
        end = f"So {lab[t]} is on {ans}."
    elif kind == "whoday":
        q, ans, ty, qv = f"Who has the {ev} on {DAYS[sol[p] - 1]}?", p, "name", [p]
        end = f"So {DAYS[sol[p] - 1]} has {lab[p]}."
    else:
        v = inv[sol[p]]
        qv = [p, v]
        end = f"{lab[p]} and {lab[v]} are both on {DAYS[sol[p] - 1]}, so {p} has the {v} {ev}."
        if kind == "who":
            q, ans, ty = f"Who has the {v} {ev}?", p, "name"
        else:
            q, ans, ty = f"Which {an} does {p} have?", v, "word"
    lines, _ = explain(P, W, qv)
    txt = (f"{NUM[n].capitalize()} {who}, {join(ppl)}, each have exactly one {ev} this week, on {n} different days from Monday to {DAYS[n - 1]} (one per day). "
           + (f"Each {ev} is for a different {an}: {join(sorted(vals))}. " if use2 and an != "city" else f"Each {ev} is in a different city: {join(sorted(vals))}. " if use2 else "")
           + "'Exactly k days between' counts the days strictly in between, in either order.\nClues:\n"
           + "\n".join(f"{i + 1}. {c.text}" for i, c in enumerate(P.clues)) + "\n" + q)
    lines = [l[0].upper() + l[1:] for l in lines + [end]]
    return txt, ans, ty, "Track the possible days of each item; items of the same kind never share a day.\n" + "\n".join(lines)


# ------------------------------------------------------------------ blood relations
RELW = ("father, mother, son, daughter, brother, sister, grandfather, grandmother, grandson, granddaughter, uncle, aunt, nephew, "
        "niece, husband, wife, cousin, father-in-law, mother-in-law, son-in-law, daughter-in-law, brother-in-law, sister-in-law")
GEN = {"parent": ("father", "mother"), "child": ("son", "daughter"), "sibling": ("brother", "sister"), "spouse": ("husband", "wife"),
       "grandparent": ("grandfather", "grandmother"), "grandchild": ("grandson", "granddaughter"), "auncle": ("uncle", "aunt"),
       "nibling": ("nephew", "niece"), "cousin": ("cousin", "cousin"), "parent-in-law": ("father-in-law", "mother-in-law"),
       "child-in-law": ("son-in-law", "daughter-in-law"), "sibling-in-law": ("brother-in-law", "sister-in-law")}


class Tree:
    def __init__(self, rng):
        m, f = rng.sample(MALE, 14), rng.sample(FEMALE, 14)
        self.sex, self.par, self.sp = {}, {}, {}

        def person(s=None):
            s = s if s is not None else rng.randint(0, 1)
            if not (m, f)[s]:
                raise Retry
            nm = (m, f)[s].pop()
            self.sex[nm] = s
            return nm

        def couple(a):
            b = person(1 - self.sex[a])
            self.sp[a], self.sp[b] = b, a
            return b

        def kids(a, k):
            out = []
            for _ in range(k):
                c = person()
                self.par[c] = (a, self.sp[a])
                out.append(c)
            return out
        g = person()
        couple(g)
        for c in kids(g, rng.choice([2, 3])):
            if rng.random() < .8:
                s = couple(c)
                if rng.random() < .35:
                    a = person()
                    couple(a)
                    self.par[s] = (a, self.sp[a])
                    kids(a, 1)
                for e in kids(c, rng.choice([1, 2])):
                    if rng.random() < .3 and len(m) > 2 and len(f) > 2:
                        couple(e)
        self.all = list(self.sex)

    def P(self, x):
        return set(self.par.get(x, ()))

    def sib(self, a, b):
        return a != b and bool(self.P(a)) and self.P(a) == self.P(b)

    def edge(self, a, b):
        """a is b's ___ (direct links only)"""
        if a in self.P(b): return "parent"
        if b in self.P(a): return "child"
        if self.sp.get(a) == b: return "spouse"
        if self.sib(a, b): return "sibling"

    def rel(self, a, b):
        e = self.edge(a, b)
        if e: return e
        if any(a in self.P(p) for p in self.P(b)): return "grandparent"
        if any(b in self.P(p) for p in self.P(a)): return "grandchild"
        if any(self.sib(a, p) for p in self.P(b)): return "auncle"
        if any(self.sib(b, p) for p in self.P(a)): return "nibling"
        if any(self.sib(p, q) for p in self.P(a) for q in self.P(b)): return "cousin"
        s, t = self.sp.get(b), self.sp.get(a)
        # as in the organisers' data: an aunt's husband is an uncle, and a spouse's nephew is a nephew
        if t and any(self.sib(t, p) for p in self.P(b)): return "auncle"
        if s and any(self.sib(s, p) for p in self.P(a)): return "nibling"
        if s and a in self.P(s): return "parent-in-law"
        if t and b in self.P(t): return "child-in-law"
        if (s and self.sib(a, s)) or (t and self.sib(t, b)): return "sibling-in-law"


NEUT = {"auncle": "uncle or aunt", "nibling": "nephew or niece"}


@family("blood", "harder")
def blood(rng, d):
    T = Tree(rng)
    L = rng.choice([4, 5] if d <= 4 else [5, 6])
    path = [rng.choice(T.all)]
    while len(path) < L + 1:
        nx = [y for y in T.all if y not in path and T.edge(y, path[-1]) and T.rel(y, path[0])]
        if not nx: raise Retry
        path.append(rng.choice(nx))
    b, a = path[0], path[-1]
    if len(path) > 2 and T.edge(a, b): 
        if rng.random() < .7: raise Retry
    known = {}
    facts = []

    def say(x, y):          # "x is y's r": reveals x's sex
        known[x] = 1
        w = GEN[T.edge(x, y)][T.sex[x]]
        return rng.choice([f"{x} is {y}'s {w}.", f"{x} is the {w} of {y}."])
    for x, y in zip(path[1:], path[:-1]):
        facts.append(say(x, y) if rng.random() < .5 else say(y, x))
    for _ in range(rng.choice([1, 2, 3])):
        o = [(x, y) for x in T.all if x not in path for y in path if T.edge(x, y) and T.edge(x, y) != "parent"]
        if o:
            x, y = rng.choice(o)
            if not any(f.startswith(x + " ") for f in facts):
                facts.append(say(x, y))
                known.pop(x)
    if a not in known:
        facts.append(f"{a} is {'female' if T.sex[a] else 'male'}.")
    rng.shuffle(facts)

    def w(x, r):
        return GEN[r][T.sex[x]] if x in known or x == a else NEUT.get(r, r)
    lines = ["Chain of links: " + " - ".join(reversed(path)) + ". Work outwards from " + b + "."]
    lines.append(f"{path[1]} is {b}'s {w(path[1], T.edge(path[1], b))}.")
    for y, x in zip(path[1:-1], path[2:]):
        lines.append(f"{x} is {y}'s {w(x, T.edge(x, y))} and {y} is {b}'s {w(y, T.rel(y, b))}, so {x} is {b}'s {w(x, T.rel(x, b))}.")
    ans = GEN[T.rel(a, b)][T.sex[a]]
    q = (" ".join(facts) + " Assume every marriage is between a man and a woman, nobody has married more than once, there are no step- or "
         "half-relations, and there are no family links other than those implied by the statements. "
         + rng.choice([f"How is {a} related to {b}?", f"What is {a} to {b}?"]) + f" Complete the sentence \"{a} is {b}'s ____.\" Choose one word from: {RELW}.")
    return q, ans, "word", "\n".join(lines + [f"Therefore {a} is {b}'s {ans}."])


# ------------------------------------------------------------------ direction sense
COMP = ["North", "East", "South", "West"]
VEC = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def octant(x, y):
    return ("North" if y > 0 else "South" if y < 0 else "") + ("-" if x and y else "") + ("East" if x > 0 else "West" if x < 0 else "")


def _walk(rng, who, k, lines, start):
    h = rng.randrange(4)
    L = rng.randint(2, 15)
    x, y = VEC[h][0] * L, VEC[h][1] * L
    t = [f"{who} walks {L} km towards the {COMP[h]}."]
    lines.append(f"Walk {L} km {COMP[h]}: position ({x}, {y}).")
    for _ in range(k - 1):
        turn = rng.choice(["left", "right", "right", "left", "around"])
        h = (h + {"left": 3, "right": 1, "around": 2}[turn]) % 4
        L = rng.randint(2, 15)
        x, y = x + VEC[h][0] * L, y + VEC[h][1] * L
        t.append(f"Then {who} turns {turn} and walks {L} km.")
        lines.append(f"Turn {turn}, now facing {COMP[h]}; walk {L} km: position ({x}, {y}).")
    return " ".join(t), x, y


@family("direction", "harder")
def direction(rng, d):
    who, other = rng.sample(NAMES, 2)
    two = rng.random() < .45
    place = rng.choice(["home", "the bus stand", "the temple", "the library"])
    lines = [f"Place {place} at (0, 0) with North as +y and East as +x."]
    k = rng.choice([6, 7] if d <= 4 else [8, 9])
    if two:
        lines.append(f"{who}:")
        t1, x1, y1 = _walk(rng, who, (k + 1) // 2 + 1, lines, place)
        lines.append(f"{other}:")
        t2, x2, y2 = _walk(rng, other, (k + 1) // 2, lines, place)
        text = f"{who} and {other} both start from {place}. {t1} {t2}"
        x, y = x2 - x1, y2 - y1
        lines.append(f"{other} relative to {who}: ({x2} - ({x1}), {y2} - ({y1})) = ({x}, {y}).")
    else:
        t, x, y = _walk(rng, who, k, lines, place)
        text = f"{who} starts from {place}. {t}"
    if (x, y) == (0, 0): raise Retry
    if rng.random() < .5:
        q = f"At the end, in which direction is {other} from {who}?" if two else f"In which direction is {who}'s final position from {place}?"
        a = octant(x, y)
        return f"{text} {q}", a, "direction", "\n".join(lines + [f"The offset ({x}, {y}) points {a}."])
    r = isqrt(x * x + y * y)
    if r * r != x * x + y * y or (0 in (x, y) and rng.random() < .8): raise Retry
    q = f"What is the straight-line distance (in km) between {who} and {other} at the end?" if two else f"What is the straight-line distance (in km) between {who}'s final position and {place}?"
    return f"{text} {q}", r, "integer", "\n".join(lines + [f"Distance = sqrt({abs(x)}^2 + {abs(y)}^2) = sqrt({x * x} + {y * y}) = sqrt({x * x + y * y}) = {r}."])


# ------------------------------------------------------------------ coding-decoding
WORDS = """ANCHOR BASKET BRIDGE BUTTON CAMERA CANDLE CARPET CASTLE CHEESE CIRCLE COFFEE COPPER COTTON DANGER DESERT DINNER DOCTOR
DRAGON ENGINE FABRIC FARMER FLOWER FOREST GARDEN GINGER GUITAR HAMMER HARBOUR HONEST ISLAND JACKET JUNGLE KITCHEN LADDER LEMON
LIZARD MARBLE MARKET MIRROR MONKEY MOTHER MUSEUM NATURE NEEDLE NUMBER OCEAN ORANGE PALACE PARROT PENCIL PEPPER PICTURE PLANET
POCKET POTATO PRINCE PUZZLE RABBIT RIBBON ROCKET SADDLE SAILOR SCHOOL SHADOW SILVER SINGER SPIDER SPRING SQUARE STREAM SUMMER
SUNDAY TEMPLE THREAD TICKET TIGER TOMATO TRAVEL TUNNEL TURTLE VALLEY VIOLIN WINDOW WINTER YELLOW ZEBRA""".split()


def _c(i): return chr((i - 1) % 26 + 65)
def _p(c): return ord(c) - 64


@family("coding", "harder")
def coding(rng, d):
    k, j = rng.randint(1, 9), rng.randint(1, 9)
    mode = rng.choice(["alt", "prog", "revshift", "revprog", "atbashshift", "vowel", "numcode"])
    w1, w2, w3 = rng.sample(WORDS, 3)
    if mode == "numcode":
        m, c = rng.randint(2, 4), rng.randint(1, 12)
        val = lambda w: m * sum(map(_p, w)) + c * len(w)
        if len(w1) == len(w2) or val(w1) == val(w2): raise Retry
        S1, S2, S3 = (sum(map(_p, w)) for w in (w1, w2, w3))
        q = (f"In a number code, the code of a word is a x (sum of the alphabet positions of its letters) + b x (number of letters), where a and b are fixed "
             f"positive whole numbers. {w1} = {val(w1)} and {w2} = {val(w2)}. What number is {w3} coded as?")
        n1, n2, n3 = len(w1), len(w2), len(w3)
        det = S1 * n2 - S2 * n1
        if det == 0: raise Retry
        A = val(w1) * n2 - val(w2) * n1
        sm = lambda w: "+".join(str(_p(c)) for c in w)
        s = (f"Letter sums: {w1}: {sm(w1)} = {S1}, {n1} letters. {w2}: {sm(w2)} = {S2}, {n2} letters.\n"
             f"{S1}a + {n1}b = {val(w1)} and {S2}a + {n2}b = {val(w2)}.\n"
             f"Eliminate b: ({S1} x {n2} - {S2} x {n1})a = {val(w1)} x {n2} - {val(w2)} x {n1}, so {det}a = {A}, a = {m}.\n"
             f"Then {n1}b = {val(w1)} - {m * S1} = {c * n1}, b = {c}.\n"
             f"{w3}: {sm(w3)} = {S3}, {n3} letters. Code = {m} x {S3} + {c} x {n3} = {m * S3} + {c * n3} = {val(w3)}.")
        return q, val(w3), "integer", s
    if mode in ("alt", "prog", "vowel"):
        sh = {"alt": lambda i, c: k if i % 2 == 0 else -j, "prog": lambda i, c: k + i,
              "vowel": lambda i, c: k if c in "AEIOU" else -j}[mode]
        enc = lambda w: "".join(_c(_p(c) + sh(i, c) + 26) for i, c in enumerate(w))
        rule = {"alt": f"letters in odd positions move +{k}, letters in even positions move -{j}",
                "prog": f"the letters move +{k}, +{k + 1}, +{k + 2}, ... in turn",
                "vowel": f"vowels move +{k}, consonants move -{j}"}[mode]
        pre = lambda w: w
    else:
        sh = {"revshift": lambda i, c: k, "revprog": lambda i, c: k + i, "atbashshift": lambda i, c: 0}[mode]
        if mode == "atbashshift":
            enc = lambda w: "".join(_c(27 - _p(c) + k) for c in w)
            rule = f"each letter is replaced by its mirror letter (A-Z, B-Y, ...) and then moved +{k}"
        else:
            enc = lambda w: "".join(_c(_p(c) + sh(i, c)) for i, c in enumerate(w[::-1]))
            rule = "the word is reversed, then " + (f"every letter moves +{k}" if mode == "revshift" else f"the letters move +{k}, +{k + 1}, +{k + 2}, ... in turn")
        pre = lambda w: w[::-1]
    if mode == "vowel" and len({c in "AEIOU" for c in w1}) < 2: raise Retry
    e1, e2, e3 = enc(w1), enc(w2), enc(w3)

    def diff(a, b):
        out = []
        for x, y in zip(a, b):
            t = (_p(y) - _p(x)) % 26
            t = t if t <= 13 else t - 26
            out.append(f"{x}->{y} {t:+d}")
        return ", ".join(out)
    q0 = (f"In a certain code language, every word is coded by the same rule. Letters are counted in alphabetical order with wrap-around "
          f"(after Z comes A, and before A comes Z). {w1} is written as {e1} and {w2} is written as {e2}. ")
    if mode == "atbashshift":
        s = f"Direct shifts are not constant, so try mirror letters (A-Z, B-Y, ...).\n{w1} mirrored is {''.join(_c(27 - _p(c)) for c in w1)}; compare with {e1}: {diff(''.join(_c(27 - _p(c)) for c in w1), e1)}."
    elif pre(w1) != w1:
        s = f"Compare {w1} with {e1} directly: {diff(w1[:3], e1[:3])}, ... no clear pattern, so reverse the word first.\n{w1} reversed is {pre(w1)}: {diff(pre(w1), e1)}."
    else:
        s = f"Compare {w1} with {e1}: {diff(w1, e1)}."
    s += f"\nRule: {rule}.\nCheck with {w2}: " + ("mirrored " + "".join(_c(27 - _p(c)) for c in w2) + f", moved +{k} gives {e2}." if mode == "atbashshift" else f"{diff(pre(w2), e2)}. It fits.")
    if mode == "atbashshift":
        mid = "".join(_c(27 - _p(c)) for c in w3)
        s += f"\n{w3} mirrored is {mid}; moved +{k}: {diff(mid, e3)}, giving {e3}."
    else:
        s += f"\n{w3}" + (f" reversed is {pre(w3)}" if pre(w3) != w3 else "") + f": {diff(pre(w3), e3)}, giving {e3}."
    return q0 + f"How is {w3} written in that code?", e3, "sequence", s


# ------------------------------------------------------------------ series
@family("series", "harder")
def series(rng, d):
    mode = rng.choice(["diff2", "interleave", "mulinc", "altops", "poly", "letters", "digitsum", "fibplus"])
    n = 7
    if mode == "letters":
        a, b, k, m = rng.randint(1, 26), rng.randint(1, 26), rng.randint(2, 6), rng.randint(1, 5)
        x, inc, num, seq = a, k, rng.randint(1, 9), []
        r = rng.choice([2, 3])
        for i in range(n):
            seq.append((x, (b - m * i - 1) % 26 + 1, num))
            x, inc, num = (x + inc - 1) % 26 + 1, inc + 1, num * r + 1
        t = [f"{_c(p)}{q}{_c(s)}" for p, s, q in seq]
        s = (f"First letters: {', '.join(_c(p) for p, _, _ in seq[:-1])}: steps " + ", ".join(f"+{k + i}" for i in range(n - 2)) + f", so the next step is +{k + n - 2}: {_c(seq[-1][0])}.\n"
             f"Numbers: {', '.join(str(q) for _, _, q in seq[:-1])}: each is {r} times the previous plus 1, so next {seq[-2][2]} x {r} + 1 = {seq[-1][2]}.\n"
             f"Last letters: {', '.join(_c(q) for _, q, _ in seq[:-1])}: steps -{m} each, so next {_c(seq[-1][1])}.\nThe next term is {t[-1]}.")
        return f"What comes next in the series {', '.join(t[:-1])}, ...?", t[-1], "sequence", s
    if mode == "diff2":
        dd = [rng.randint(2, 6) * i + rng.randint(0, 0) for i in (1,)][0]
        base, r = rng.randint(1, 9), rng.choice([2, 3])
        dif = [dd * r ** i + base for i in range(n)]
        x = [rng.randint(1, 30)]
        for v in dif: x.append(x[-1] + v)
        if x[-1] > 9000: raise Retry
        dif2 = [dif[i + 1] - dif[i] for i in range(n - 1)]
        s = (f"Differences: {', '.join(map(str, dif[:-1]))}.\nSecond differences: {', '.join(map(str, dif2[:-1]))}: each is {r} times the previous.\n"
             f"Next second difference: {dif2[-2]} x {r} = {dif2[-1]}; next difference: {dif[-2]} + {dif2[-1]} = {dif[-1]}.\nNext term: {x[-2]} + {dif[-1]} = {x[-1]}.")
    elif mode == "interleave":
        a, k, b, r = rng.randint(1, 40), rng.randint(3, 15), rng.randint(2, 9), rng.choice([2, 3])
        n2 = rng.choice([8, 9])
        x = [a + k * (i // 2) if i % 2 == 0 else b * r ** (i // 2) for i in range(n2)]
        o = x[(n2 - 1) % 2::2]
        s = (f"The differences are irregular, so split the series into alternate terms.\nOdd positions: {', '.join(map(str, x[:-1][0::2]))} (add {k}).\n"
             f"Even positions: {', '.join(map(str, x[:-1][1::2]))} (multiply by {r}).\nThe next term is in an {'odd' if n2 % 2 else 'even'} position: "
             + (f"{o[-2]} + {k}" if n2 % 2 else f"{o[-2]} x {r}") + f" = {x[-1]}.")
    elif mode == "mulinc":
        x, c = [rng.randint(1, 6)], rng.randint(-3, 6)
        for i in range(1, 7): x.append(x[-1] * i + c)
        if c == 0 or min(x) < 1: raise Retry
        sg = f"{'+' if c > 0 else '-'} {abs(c)}"
        s = ("The terms grow faster and faster, so try multiplying by 1, 2, 3, ... and adding a constant.\n" +
             "; ".join(f"{x[i - 1]} x {i} {sg} = {x[i]}" for i in range(1, 6)) + f".\nNext term: {x[5]} x 6 {sg} = {x[6]}.")
    elif mode == "altops":
        m, c = rng.choice([2, 3]), rng.randint(2, 11)
        x = [rng.randint(2, 12)]
        for i in range(7): x.append(x[-1] * m if i % 2 == 0 else x[-1] - c)
        if min(x) < 1: raise Retry
        s = ("Look at each step: " + "; ".join(f"{x[i]} -> {x[i + 1]} is {'x ' + str(m) if i % 2 == 0 else '- ' + str(c)}" for i in range(6)) +
             f".\nThe steps alternate x {m} and - {c}. The next step is x {m}: {x[6]} x {m} = {x[7]}.")
    elif mode == "poly":
        k, c, e = rng.randint(1, 4), rng.randint(-5, 9), rng.choice([2, 3])
        x = [(i + k) ** e + c * (i + k) for i in range(n)]
        if c == 0 or min(x) < 0: raise Retry
        sg = f"{'+' if c > 0 else '-'} {abs(c)}"
        s = (f"Compare with {'squares' if e == 2 else 'cubes'}: try n^{e} {sg}n starting at n = {k}.\n" +
             "; ".join(f"{i + k}^{e} {sg} x {i + k} = {(i + k) ** e} {'+' if c > 0 else '-'} {abs(c) * (i + k)} = {x[i]}" for i in range(4)) +
             f". It fits.\nNext n = {k + n - 1}: {(k + n - 1) ** e} {'+' if c > 0 else '-'} {abs(c) * (k + n - 1)} = {x[-1]}.")
    elif mode == "digitsum":
        x = [rng.randint(11, 99)]
        for _ in range(6): x.append(x[-1] + sum(map(int, str(x[-1]))))
        s = ("Differences: " + ", ".join(str(x[i + 1] - x[i]) for i in range(5)) + ".\nEach difference equals the digit sum of the term before it: " +
             "; ".join(f"{x[i]}: {'+'.join(str(x[i]))} = {x[i + 1] - x[i]}" for i in range(3)) + f".\nNext: {x[5]} + ({'+'.join(str(x[5]))}) = {x[6]}.")
    else:
        c = rng.randint(1, 5)
        x = [rng.randint(1, 8), rng.randint(2, 12)]
        while len(x) < 8: x.append(x[-1] + x[-2] + c)
        s = (f"Test sums of two neighbours: {x[0]} + {x[1]} = {x[0] + x[1]}, and the next term is {x[2]} ({c} more).\n" +
             "; ".join(f"{x[i]} + {x[i + 1]} + {c} = {x[i + 2]}" for i in range(1, 5)) + f".\nNext: {x[5]} + {x[6]} + {c} = {x[7]}.")
    return rng.choice([f"What comes next in the series {', '.join(map(str, x[:-1]))}, ...?",
                       f"Find the next term of the sequence: {', '.join(map(str, x[:-1]))}, ?"]), x[-1], "integer", s


# ------------------------------------------------------------------ clocks and calendars
MON = "January February March April May June July August September October November December".split()


@family("calendar", "harder")
def calendar(rng, d):
    mode = rng.choice(["weekday", "nth", "faulty", "gainloss", "angle", "travel"])
    if mode == "weekday":
        y1, y2 = rng.randint(1950, 2060), 0
        a = dt.date(y1, rng.randint(1, 12), rng.randint(1, 28))
        b = dt.date(y1 + rng.randint(8, 35), rng.randint(1, 12), rng.randint(1, 28))
        w = lambda t: DAYS[t.weekday()]
        f = lambda t: f"{t.day} {MON[t.month - 1]} {t.year}"
        mid = dt.date(b.year, a.month, a.day)
        ys = b.year - a.year
        leaps = [y for y in range(a.year, b.year + 1) if (y % 4 == 0 and (y % 100 or y % 400 == 0)) and a < dt.date(y, 2, 29) <= mid]
        lo, hi = min(mid, b), max(mid, b)
        parts, tot = [], 0
        t = lo
        while (t.year, t.month) != (hi.year, hi.month):
            nx = dt.date(t.year + (t.month == 12), t.month % 12 + 1, 1)
            k = (nx - t).days - (1 if t == lo else 0) if t == lo else (nx - t).days
            parts.append(f"{k} ({'rest of ' if t == lo else ''}{MON[t.month - 1][:3]})")
            tot += k
            t = nx
        parts.append(f"{hi.day if parts else (hi - lo).days} ({MON[hi.month - 1][:3]})")
        D = (hi - lo).days
        sg = 1 if b >= mid else -1
        o1 = ys + len(leaps)
        net = (o1 + sg * D) % 7
        s = (f"An ordinary year has 1 odd day, a leap year has 2.\nFrom {f(a)} to {f(mid)}: {ys} years with {len(leaps)} leap day{'s' * (len(leaps) != 1)}"
             + (f" ({', '.join(map(str, leaps))})" if leaps else "") + f", so {ys} + {len(leaps)} = {o1} odd days; {o1} mod 7 = {o1 % 7}.\n"
             f"From {f(lo)} to {f(hi)}: {' + '.join(parts)} = {D} days; {D} mod 7 = {D % 7}{'' if sg > 0 else ' (to subtract)'}.\n"
             f"Net shift: {o1 % 7} {'+' if sg > 0 else '-'} {D % 7} = {o1 % 7 + sg * (D % 7)}, which is {net} mod 7.\n{w(a)} + {net} days = {w(b)}.")
        return f"{f(a)} was a {w(a)}. What day of the week is {f(b)}? Use the Gregorian calendar.", w(b), "day", s
    if mode == "nth":
        m, y = rng.randint(1, 12), rng.randint(2001, 2060)
        L = (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.date(y, m, 1)).days
        i, j = rng.sample(range(7), 2)
        first = dt.date(y, m, 1).weekday()
        k = rng.randint(1, 4)
        d1 = 1 + (i - first) % 7 + 7 * (k - 1)
        if rng.random() < .5:
            d2 = 1 + (j - first) % 7
            tot = sum(range(d2, L + 1, 7))
            q = f"In a {L}-day month, the {ORD[k]} {DAYS[i]} falls on the {ordn(d1)}. What is the sum of the dates of all the {DAYS[j]}s in that month?"
            sh = (j - i) % 7
            s = (f"{DAYS[j]} is {sh} days after {DAYS[i]}, so the {ordn(d1 + sh) if d1 + sh <= L else ordn(d1 + sh - 7)} is a {DAYS[j]}.\nStep by 7 days within 1 to {L}: "
                 f"{', '.join(map(str, range(d2, L + 1, 7)))}.\nSum = {' + '.join(map(str, range(d2, L + 1, 7)))} = {tot}.")
            return q, tot, "integer", s
        c = sum((first + t) % 7 not in (5, 6) for t in range(L))
        q = f"In a {L}-day month, the {ordn(d1)} is a {DAYS[i]}. An office is closed on Saturdays and Sundays. On how many days of that month is it open?"
        e = [(first + t) % 7 for t in range(28, L)]
        s = (f"The {ordn(d1)} is a {DAYS[i]}, so the {ordn((d1 - 1) % 7 + 1)} is a {DAYS[i]} and the 1st is a {DAYS[first]}.\nThe first 28 days are 4 full weeks: 4 x 5 = 20 open days.\n"
             + (f"The extra day{'s' * (L > 29)} (29th{' to ' + ordn(L) if L > 29 else ''}): {', '.join(DAYS[x] for x in e)}, of which {sum(x < 5 for x in e)} are working days.\n" if e else "There are no extra days.\n")
             + f"Total = 20 + {c - 20} = {c}.")
        return q, c, "integer", s
    if mode in ("faulty", "gainloss"):
        g = rng.choice([3, 4, 5, 6, 8, 10, 12])
        sign = rng.choice([1, -1])
        st = rng.randrange(5 * 60, 12 * 60, 30)
        H = rng.randint(5, 30)
        word = "gains" if sign > 0 else "loses"
        dayname = rng.randrange(7)
        if mode == "faulty":
            true = H * 60
            shown = st + true + sign * g * H
            q = f"A clock {word} {g} minutes every hour. It is set right at {hhmm(st)} on {DAYS[dayname]}. What time does it show after exactly {H} true hours?"
            s = (f"In {H} hours it {word} {g} x {H} = {g * H} minutes.\nTrue time: {hhmm(st)} + {H} h = {hhmm(st + true)}.\n"
                 f"Shown time: {hhmm(st + true)} {'+' if sign > 0 else '-'} {g * H // 60} h {g * H % 60} min = {hhmm(shown)}.")
            return q, hhmm(shown), "time", s
        per = 60 + sign * g
        k = rng.randint(3, 14)
        q = f"A clock {word} {g} minutes every true hour. It was set right at {hhmm(st)}. It now shows {hhmm(st + per * k)}, {'less than a day' } after it was set. What is the true time?"
        if per * k >= 1440: raise Retry
        s = (f"In 60 true minutes the clock moves {per} minutes.\nThe clock has moved from {hhmm(st)} to {hhmm(st + per * k)}: {per * k // 60} h {per * k % 60} min = {per * k} minutes.\n"
             f"True time passed = {per * k} / {per} = {k} hours.\nTrue time = {hhmm(st)} + {k} h = {hhmm(st + 60 * k)}.")
        return q, hhmm(st + 60 * k), "time", s
    if mode == "angle":
        h, m, a = rng.randint(1, 12), rng.randint(1, 59), rng.randint(10, 100)
        t = (h % 12 * 60 + m + a) % 720
        H, M = t // 60, t % 60
        x = abs(F(60 * H + M, 2) - 6 * M)
        small = min(x, 360 - x)
        s = (f"{h}:{m:02d} plus {a} minutes is {H or 12}:{M:02d}.\nHour hand: 30 x {H} + 0.5 x {M} = {fmt(F(60 * H + M, 2))} degrees. Minute hand: 6 x {M} = {6 * M} degrees.\n"
             f"Difference = {fmt(x)} degrees" + (f"; the smaller angle is 360 - {fmt(x)} = {fmt(small)}." if x > 180 else ", which is at most 180, so it is the smaller angle."))
        return f"A clock shows {h}:{m:02d}. What will be the smaller angle (in degrees) between its hands {a} minutes later?", fmt(small), "decimal", s
    st = rng.randrange(0, 1440, 5)
    legs = [rng.randrange(35, 400, 5) for _ in range(3)]
    st2 = [rng.randrange(10, 75, 5) for _ in range(2)]
    hm = lambda v: f"{v // 60} h {v % 60} min" if v >= 60 else f"{v} min"
    seq = [("travel", legs[0]), ("halt", st2[0]), ("travel", legs[1]), ("halt", st2[1]), ("travel", legs[2])]
    T, tot = st, []
    for nme, v in seq:
        T += v
        tot.append(f"{nme} {hm(v)}: {hhmm(T)}")
    if rng.random() < .5:
        q = f"A bus leaves at {hhmm(st)}. It runs for {hm(legs[0])}, halts for {hm(st2[0])}, runs for {hm(legs[1])}, halts for {hm(st2[1])} and then runs for {hm(legs[2])}. At what time does it arrive?"
        return q, hhmm(T), "time", f"Start {hhmm(st)}.\n" + "\n".join(x[0].upper() + x[1:] + "." for x in tot) + (f"\nIt arrives at {hhmm(T)}" + (" the next day." if T >= 1440 else "."))
    q = f"A bus arrives at {hhmm(T)}. On the way it ran for {hm(legs[0])}, halted for {hm(st2[0])}, ran for {hm(legs[1])}, halted for {hm(st2[1])} and ran for {hm(legs[2])}. At what time did it leave?"
    tt = sum(v for _, v in seq)
    s = f"Total time = {' + '.join(str(v) for _, v in seq)} = {tt} minutes = {hm(tt)}.\n{hhmm(T)} - {tt // 60} h = {hhmm(T - tt // 60 * 60)}; minus {tt % 60} min = {hhmm(st)}."
    return q, hhmm(st), "time", s


# ------------------------------------------------------------------ arithmetic
@family("arith", "harder")
def arith(rng, d):
    mode = rng.choice(["work3", "discount", "ages3", "avg", "ci3", "runrate", "split", "alligprofit"])
    a, b, c = rng.sample(NAMES, 3)
    if mode == "work3":
        x, y, z = rng.sample([6, 8, 9, 10, 12, 15, 18, 20, 24, 30, 36], 3)
        t = rng.randint(1, 3)
        R = F(1, x) + F(1, y) + F(1, z)
        left = 1 - t * R
        if left <= 0: raise Retry
        r2 = F(1, y) + F(1, z)
        T = t + left / r2
        q = f"{a}, {b} and {c} can finish a job alone in {x}, {y} and {z} days respectively. They start together, but {a} leaves after {t} day{'s' * (t > 1)} and the other two finish the job. How many days does the job take in total? Give the exact value."
        s = (f"All three: 1/{x} + 1/{y} + 1/{z} = {fr(R)} per day.\nIn {t} day{'s' * (t > 1)}: {fr(t * R)} done, {fr(left)} left.\n{b} and {c}: 1/{y} + 1/{z} = {fr(r2)} per day.\n"
             f"Time for the rest = {fr(left)} / ({fr(r2)}) = {fr(left / r2)} days.\nTotal = {t} + {fr(left / r2)} = {fr(T)}" + (f" = {fmt(T)}" if T.denominator > 1 else "") + " days.")
        return q, fmt(T), "decimal", s
    if mode == "discount":
        cp, m, d1, d2 = rng.randrange(400, 6000, 50), rng.choice([25, 40, 50, 60, 80]), rng.choice([10, 20, 25]), rng.choice([5, 10, 15])
        mp = F(cp * (100 + m), 100); s1 = mp * (100 - d1) / 100; sp = s1 * (100 - d2) / 100
        g = sp - cp
        pct = g * 100 / cp
        if g == 0: raise Retry
        q = f"A shopkeeper buys an article for ₹{cp:,}, marks it {m}% above cost and gives two successive discounts of {d1}% and {d2}%. What is the {'profit' if g > 0 else 'loss'} percentage? Give the exact value."
        s = (f"Marked price = {cp} x {fmt(F(100 + m, 100))} = {fmt(mp)}.\nAfter {d1}%: {fmt(mp)} x {fmt(F(100 - d1, 100))} = {fr(s1) if s1.denominator == 1 else fmt(s1)}.\n"
             f"Overall factor = {fmt(F(100 + m, 100))} x {fmt(F(100 - d1, 100))} x {fmt(F(100 - d2, 100))} = {float(sp / cp):.6g}.\n"
             f"That is {fmt(abs(pct))}% {'above' if g > 0 else 'below'} cost.")
        return q, fmt(abs(pct)), "decimal", s
    if mode == "ages3":
        x, y, z = rng.randint(5, 50), rng.randint(5, 50), rng.randint(5, 50)
        k = rng.randint(2, 4)
        if y != k * x or len({x, y, z}) < 3:
            y = k * x
            if y > 75 or z in (x, y): raise Retry
        t = rng.randint(2, 12)
        diff = z - x
        if diff <= 0: raise Retry
        S = x + y + z + 3 * t
        q = f"{b} is {NUM[k]} times as old as {a}. {c} is {diff} years older than {a}. In {t} years, the sum of their three ages will be {S}. How old is {c} now?"
        s = (f"Let {a} be x now. Then {b} = {k}x and {c} = x + {diff}.\nSum now = {S} - 3 x {t} = {S - 3 * t}.\n{k + 2}x + {diff} = {S - 3 * t}, so {k + 2}x = {S - 3 * t - diff} and x = {x}.\n{c} = {x} + {diff} = {z}.")
        return q, z, "integer", s
    if mode == "avg":
        n, A, wrong, right = rng.randint(8, 30), rng.randint(20, 70), rng.randint(11, 99), rng.randint(11, 99)
        r2 = rng.randint(20, 90)
        T = n * A - wrong + right + r2
        if wrong == right: raise Retry
        ans = F(T, n + 1)
        q = f"The average of {n} numbers was found to be {A}. Later it turned out that one number, {right}, had been read as {wrong}. After correcting this, another number, {r2}, is added. What is the average of the {n + 1} numbers? Give the exact value."
        s = f"Wrong total = {n} x {A} = {n * A}.\nCorrected total = {n * A} - {wrong} + {right} = {n * A - wrong + right}.\nWith the new number: {n * A - wrong + right} + {r2} = {T}.\nAverage = {T} / {n + 1} = {fmt(ans)}."
        return q, fmt(ans), "decimal", s
    if mode == "ci3":
        p, r = rng.randrange(1000, 20001, 1000), rng.choice([5, 10, 20])
        v = [F(p)]
        for _ in range(3): v.append(v[-1] * (100 + r) / 100)
        si = F(p * r * 3, 100)
        ans = v[3] - p - si
        q = f"What is the difference between the compound interest (compounded annually) and the simple interest on ₹{p:,} for 3 years at {r}% per annum? Give the exact value."
        s = "Compound: " + "; ".join(f"year {i + 1}: {fmt(v[i])} x {fmt(F(100 + r, 100))} = {fmt(v[i + 1])}" for i in range(3)) + f".\nCI = {fmt(v[3])} - {p} = {fmt(v[3] - p)}.\nSI = {p} x {r} x 3 / 100 = {fmt(si)}.\nDifference = {fmt(ans)}."
        return q, fmt(ans), "decimal", s
    if mode == "runrate":
        o1, o2 = rng.randint(6, 20), rng.randint(6, 20)
        r1, r2 = F(rng.randint(35, 75), 10), F(rng.randint(35, 75), 10)
        tot, tgt = 50, rng.randint(230, 330)
        got = r1 * o1 + r2 * o2
        if got.denominator > 1 or got >= tgt: raise Retry
        need, left = tgt - got, tot - o1 - o2
        q = f"A team chasing {tgt} in 50 overs scores at {fmt(r1)} runs per over for the first {o1} overs and at {fmt(r2)} runs per over for the next {o2} overs. What run rate does it need in the remaining overs to reach {tgt} exactly? Give the exact value."
        s = f"Runs so far = {o1} x {fmt(r1)} + {o2} x {fmt(r2)} = {fmt(o1 * r1)} + {fmt(o2 * r2)} = {fmt(got)}.\nRuns needed = {tgt} - {fmt(got)} = {fmt(need)}.\nOvers left = 50 - {o1} - {o2} = {left}.\nRate = {fmt(need)} / {left} = {fmt(need / left)}."
        return q, fmt(need / left), "decimal", s
    if mode == "split":
        ppl = rng.sample(NAMES, 4)
        bal = {p: 0 for p in ppl}
        bills, lines = [], []
        for it in rng.sample(["hotel rooms", "petrol", "dinner", "museum tickets", "a boat ride", "snacks"], 4):
            pay, g = rng.choice(ppl), sorted(rng.sample(ppl, rng.choice([2, 3, 4])), key=ppl.index)
            sh = rng.randrange(20, 700, 10)
            amt = sh * len(g)
            bills.append(f"{pay} paid ₹{amt:,} for {it}, to be split equally among {join(g) if len(g) < 4 else 'all of them'}.")
            bal[pay] += amt
            for p in g: bal[p] -= sh
            lines.append(f"{it.capitalize()}: {amt} / {len(g)} = {sh} each for {join(g)}; {pay} paid {amt}. Balances: " + ", ".join(f"{p} {bal[p]:+d}" for p in ppl) + ".")
        hi = rng.random() < .5
        v = sorted(ppl, key=lambda p: bal[p], reverse=hi)
        if bal[v[0]] == bal[v[1]]: raise Retry
        q = f"{join(ppl)} went on a trip. {' '.join(bills)} To settle up, who {'should receive' if hi else 'has to pay'} the largest amount?"
        return q, v[0], "name", "Track balance = paid - share.\n" + "\n".join(lines) + f"\nThe {'highest' if hi else 'lowest'} balance is {v[0]} ({bal[v[0]]:+d})."
    p1, p2 = rng.sample(range(20, 121, 2), 2)
    w1, w2 = rng.randint(2, 12), rng.randint(2, 12)
    g = rng.choice([10, 20, 25, 40, 50])
    cost = F(p1 * w1 + p2 * w2, w1 + w2)
    sp = cost * (100 + g) / 100
    q = f"A grocer mixes {w1} kg of rice costing ₹{p1} per kg with {w2} kg costing ₹{p2} per kg. At what price per kg (in rupees) must he sell the mixture to gain {g}%? Give the exact value."
    s = f"Total cost = {w1} x {p1} + {w2} x {p2} = {w1 * p1} + {w2 * p2} = {w1 * p1 + w2 * p2}.\nTotal weight = {w1 + w2} kg.\nTotal sale = {w1 * p1 + w2 * p2} x {fmt(F(100 + g, 100))} = {fmt(sp * (w1 + w2))}.\nPrice per kg = {fmt(sp * (w1 + w2))} / {w1 + w2} = {fmt(sp)}."
    return q, fmt(sp), "decimal", s

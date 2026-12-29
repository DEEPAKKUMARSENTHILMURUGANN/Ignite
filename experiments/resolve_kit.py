"""Second, separate check of arithmetic, calendar, coding and series puzzles: solves them from the question text alone and compares with the stored answer.
python experiments/resolve_kit.py puzzles.jsonl   (check_data.py does the same for blood, direction, scheduling and seating)"""
import datetime as dt, itertools, json, re, sys
from collections import Counter
from fractions import Fraction as F
W = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MON = "January February March April May June July August September October November December".split()
TIMES = dict(two=2, three=3, four=4, five=5, six=6, twice=2, thrice=3)
ints = lambda s: [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", s)]


def number(q):
    n = ints(q)
    dec = [F(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", q)]
    if q.startswith("A grocer"): a, p, b, r, g = n[:5]; return F(a * p + b * r, a + b) * (100 + g) / 100
    if "finish a job alone" in q and "leaves after" in q:
        a, b, c, k = n[:4]; names = re.match(r"(\w+), (\w+) and (\w+) can", q).groups(); who = re.search(r"but (\w+) leaves", q)[1]
        d = dict(zip(names, (a, b, c))); return k + (1 - k * sum(F(1, x) for x in d.values())) / sum(F(1, v) for x, v in d.items() if x != who)
    if q.startswith("The average of"): k, m, right, wrong, new = n[:5]; return F(k * m - wrong + right + new, k + 1)
    if q.startswith("A shopkeeper buys"): c, up, d1, d2 = n[:4]; s = c * F(100 + up, 100) * F(100 - d1, 100) * F(100 - d2, 100); x = (s - c) / c * 100; assert (x > 0) == ("profit percentage" in q); return abs(x)
    if q.startswith("What is the difference between the compound"): p, y, r = n[:3]; return p * F(100 + r, 100) ** y - p - F(p * y * r, 100)
    if q.startswith("A team chasing"): t, o, r1, o1, r2, o2 = dec[:6]; return (t - r1 * o1 - r2 * o2) / (o - o1 - o2)
    if "times as old as" in q or "twice as old as" in q:
        a, k, b = re.match(r"(\w+) is (\w+)(?: times)? as old as (\w+)", q).groups(); k = TIMES.get(k) or int(k)
        c, d, s, _ = re.search(r"\. (\w+) is (\d+) years (older|younger) than (\w+)", q).groups(); y, tot = map(int, re.search(r"In (\d+) years, the sum of their three ages will be (\d+)", q).groups())
        for m in range(1, 200):
            age = {b: m, a: k * m}; age[c] = age[_] + (int(d) if s == "older" else -int(d))
            if sum(age.values()) + 3 * y == tot: return age[re.search(r"How old is (\w+)", q)[1]]
    raise NotImplementedError


def trip(q):
    names = re.split(r", | and ", re.match(r"(.*?) went on a trip", q)[1]); bal = dict.fromkeys(names, F(0))
    for who, amt, among in re.findall(r"(\w+) paid ₹([\d,]+) for [^,]*, to be split equally among ([^.]*)\.", q):
        g = names if among == "all of them" else re.split(r", | and ", among); amt = int(amt.replace(",", "")); bal[who] += amt
        for x in g: bal[x] -= F(amt, len(g))
    if "receive the largest" in q: v = max(bal.values())
    elif "pay the largest" in q: v = min(bal.values())
    else: raise NotImplementedError
    x = [a for a in names if bal[a] == v]; assert len(x) == 1, "tie"; return x[0]


def calendar(q):
    n = ints(q); hm = [int(a) * 60 + int(b) for a, b in re.findall(r"(\d\d?):(\d\d)", q)]; show = lambda t: f"{int(t) // 60 % 24:02d}:{int(t) % 60:02d}"
    if m := re.match(r"(\d+) (\w+) (\d+) was a (\w+)\. What day of the week (?:is|was) (\d+) (\w+) (\d+)", q):
        a, b = dt.date(int(m[3]), MON.index(m[2]) + 1, int(m[1])), dt.date(int(m[7]), MON.index(m[6]) + 1, int(m[5])); assert W[a.weekday()] == m[4]; return W[b.weekday()]
    if m := re.search(r"smaller angle .* its hands(?: (\d+) minutes (later|earlier))?", q):
        t = hm[0] + (int(m[1]) * (1 if m[2] == "later" else -1) if m[1] else 0); a = abs(F(t % 720, 2) - (t % 60) * 6) % 360; return min(a, 360 - a)
    if m := re.search(r"clock (loses|gains) (\d+) minutes every.*after exactly (\d+) true hours", q): return show(hm[0] + int(m[3]) * (60 + int(m[2]) * (1 if m[1] == "gains" else -1)))
    if m := re.search(r"clock (loses|gains) (\d+) minutes every true hour", q):
        s = (hm[1] - hm[0]) % 1440; t = F(s * 60, 60 + int(m[2]) * (1 if m[1] == "gains" else -1)); assert t.denominator == 1; return show(hm[0] + t)
    dur = sum(int(a or 0) * 60 + int(b or 0) for a, b in re.findall(r"(?:(\d+) h(?: |\b))?(?:(\d+) min)?", q) if a or b)
    if "At what time does it arrive" in q: return show(hm[0] + dur)
    if "At what time did it leave" in q: return show((hm[0] - dur) % 1440)
    if m := re.match(r"In a (\d+)-day month, the (\w+) (\w+) falls on the (\d+)\w\w\. What is the sum of the dates of all the (\w+)s", q):
        o = W.index(m[3]) - int(m[4]); assert (int(m[4]) - 1) // 7 == "first second third fourth fifth".split().index(m[2]); return sum(d for d in range(1, int(m[1]) + 1) if (d + o) % 7 == W.index(m[5]))
    if m := re.match(r"In a (\d+)-day month, the (\d+)\w\w is a (\w+)\. An office is closed on (.*?)\. On how many", q):
        shut = [W.index(x.strip()[:-1]) for x in re.split(r",| and ", m[4])]; o = W.index(m[3]) - int(m[2]); return sum((d + o) % 7 not in shut for d in range(1, int(m[1]) + 1))
    raise NotImplementedError


A = lambda w: [ord(c) - 65 for c in w]
T = lambda v: "".join(chr(x % 26 + 65) for x in v)


def coding(q):
    if "number code" in q:
        ex = [(sum(x + 1 for x in A(w)), len(w), int(v)) for w, v in re.findall(r"([A-Z]{2,}) = (\d+)", q)]; w = re.search(r"number is ([A-Z]+) coded", q)[1]; s, l = sum(x + 1 for x in A(w)), len(w)
        got = {a * s + b * l for a in range(1, 200) for b in range(1, 200) if all(a * x + b * y == z for x, y, z in ex)}
        assert len(got) == 1, got; return got.pop()
    ex, w = re.findall(r"([A-Z]{2,}) is written as ([A-Z]+)", q), re.search(r"How is ([A-Z]+) written", q)
    if not w: raise NotImplementedError
    got = set()          # a rule: letters turned round or not, mirrored (A-Z, B-Y) or not, then shifts that start at s and change by t at each place, or alternate, or depend on vowel / consonant
    rules = [lambda i, x, s, t: s + t * i, lambda i, x, s, t: t if i % 2 else s, lambda i, x, s, t: s if x in (0, 4, 8, 14, 20) else t]
    for back, mirror, late, f, s, t in itertools.product((0, 1), (0, 1), (0, 1), rules, range(26), range(26)):
        def code(z):
            v = A(z)[::-1] if back and not late else A(z)
            v = [(25 - x if mirror else x) + f(i, x, s, t) for i, x in enumerate(v)]; return T(v[::-1] if back and late else v)
        if code(ex[0][0]) == ex[0][1] and all(code(a) == b for a, b in ex): got.add(code(w[1]))
    if not got: raise NotImplementedError
    assert len(got) == 1, ("more than one simple rule fits", got); return got.pop()


def numbers(v, deep=1):
    """All next values from simple rules: constant or steadily changing steps, x k + c, x k + growing c, x growing k + c, plus the digit sum,
    the sum of the last two + c, two steps taking turns, or steps that follow one of these rules themselves."""
    out = set(); d = [b - a for a, b in zip(v, v[1:])]; n = len(v); same = lambda x: len(set(x)) == 1
    if n > 3 and same([b - a for a, b in zip(d, d[1:])]): out.add(v[-1] + 2 * d[-1] - d[-2])
    for k in range(1, 13):
        e = [b - a * k for a, b in zip(v, v[1:])]
        if same(e): out.add(v[-1] * k + e[0])
        elif n > 4 and k > 1 and same([y - x for x, y in zip(e, e[1:])]): out.add(v[-1] * k + 2 * e[-1] - e[-2])
        if n > 4 and k > 1:
            for o in (0, 1):
                c = {b - a for i, (a, b) in enumerate(zip(v, v[1:])) if i % 2 != o}
                if len(c) == 1 and all(b == a * k for i, (a, b) in enumerate(zip(v, v[1:])) if i % 2 == o): out.add(v[-1] * k if (n - 1) % 2 == o else v[-1] + c.pop())
    if n > 4:
        for o in range(0, 4):
            e = [b - a * (i + o) for i, (a, b) in enumerate(zip(v, v[1:]))]
            if same(e): out.add(v[-1] * (n - 1 + o) + e[0])
        digits = lambda x: sum(map(int, str(abs(x))))
        if all(b == a + digits(a) for a, b in zip(v, v[1:])): out.add(v[-1] + digits(v[-1]))
        e = [z - x - y for x, y, z in zip(v, v[1:], v[2:])]
        if same(e): out.add(v[-1] + v[-2] + e[0])
        if deep: out |= {v[-1] + x for x in numbers(d, deep - 1)}
    return out


def mixed(v):
    """Two series taking turns, each with a constant step or a constant factor."""
    h, o = v[len(v) % 2::2], v[1 - len(v) % 2::2]
    def nxt(x):
        r = {x[-1] + x[1] - x[0]} if len({b - a for a, b in zip(x, x[1:])}) == 1 else set()
        if all(x) and len({F(b, a) for a, b in zip(x, x[1:])}) == 1: r.add(x[-1] * F(x[1], x[0]))
        return r
    return nxt(h) if min(len(h), len(o)) > 2 and nxt(o) else set()


def series(q):
    s = re.search(r"(?:sequence|series):? (.*?)(?:, \?|, \.\.\.)", q)[1].split(", ")
    if all(re.fullmatch(r"-?\d+", x) for x in s):
        got = numbers(list(map(int, s))) | mixed(list(map(int, s)))
        if not got: raise NotImplementedError
        assert len(got) == 1, ("more than one simple rule fits", got); return got.pop()
    p = [re.fullmatch(r"([A-Z]*)(\d*)([A-Z]*)", x) for x in s]
    if not all(p): raise NotImplementedError
    out = ""
    for g in (1, 2, 3):
        x = [m[g] for m in p]
        if not any(x): continue
        if g == 2: k = numbers(list(map(int, x))); assert len(k) == 1; out += str(k.pop()); continue
        for c in zip(*x):
            v = A("".join(c)); d = [(b - a) % 26 for a, b in zip(v, v[1:])]; e = {(b - a) % 26 for a, b in zip(d, d[1:])}; assert len(e) == 1, d; out += T([v[-1] + d[-1] + e.pop()])
    return out


if __name__ == "__main__":
    ok, bad, no, out = Counter(), Counter(), Counter(), []
    for r in map(json.loads, open(sys.argv[1])):
        f, q = r["family"], r["question"]
        if f not in ("arith", "calendar", "coding", "series"): continue
        try: x = (trip(q) if "went on a trip" in q else number(q)) if f == "arith" else globals()[f](q)
        except NotImplementedError: no[f] += 1; out.append(r["id"]); print("NOT READ", f, q[:300].replace("\n", " ")) if no[f] < 4 else 0; continue
        except AssertionError as e: x = repr(e)
        try: same = abs(F(x) - F(r["answer"].replace(",", ""))) <= F(51, 10000)
        except Exception: same = str(x) == r["answer"]
        if same: ok[f] += 1
        else: bad[f] += 1; out.append(r["id"]); print("DIFFERENT", f, x, r["answer"], q[:400].replace("\n", " ")) if bad[f] < 5 else 0
    print("same answer", dict(ok), "different", dict(bad), "not read", dict(no))
    print("NOT CONFIRMED", json.dumps(out))
    sys.exit(bool(bad))

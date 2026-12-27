"""Rewrite worked solutions of the kit types so that no small step is skipped. The question and the answer never change.
Version 23's mistakes on calendar, clocks, seating and scheduling were mostly slips in steps that the kit's solutions do in one jump
("670 x 66/60 = 737", "seats 1 and 4 would break clue 3"). Each rule below recomputes the step; if anything does not match, the line stays as it was.

clearer(row) -> (new solution, number of lines changed). Used on training data only, never when the model answers."""
import re
from fractions import Fraction

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
DAY = "(" + "|".join(DAYS) + ")"
MON = dict(Jan=31, Feb=28, Mar=31, Apr=30, May=31, Jun=30, Jul=31, Aug=31, Sep=30, Oct=31, Nov=30, Dec=31)
num = lambda x: f"{float(x):.4f}".rstrip("0").rstrip(".")


# ---- calendar and clocks ----
def _sums(l):
    """12 (rest of Jun) + 31 (Jul) + ... = 163: say where the rest comes from and add up one month at a time."""
    m = re.search(r"((?:\d+ \([^()]*\) \+ )+\d+ \([^()]*\)) = (\d+)", l)
    if not m: return l
    parts, tot, run = re.findall(r"(\d+) \(([^()]*)\)", m[1]), 0, []
    for n, _ in parts: tot += int(n); run.append(tot)
    if tot != int(m[2]): return l
    out = []
    for n, w in parts:
        r = re.fullmatch(r"rest of (\w{3})", w)
        if r and r[1] != "Feb": out.append(f"{MON[r[1]]} - {MON[r[1]] - int(n)} = {n} ({w})")
        else: out.append(f"{n} ({w})")
    new = " + ".join(out) if len(parts) > 1 else out[0]
    steps = f"; adding up: {', '.join(map(str, run))}; total" if len(parts) > 2 else ""
    return l[:m.start()] + new.replace(" + ", ", ") + steps + (" " if steps else " = ") + m[2] + l[m.end():]


def _mod(l):
    def f(m):
        a, r = int(m[1]), int(m[2]); q = a // 7
        return f"7 x {q} = {7 * q} and {a} - {7 * q} = {r}, so {m[0]}" if a >= 7 and a % 7 == r else m[0]
    l = re.sub(r"(?<![-\d])(\d+) mod 7 = (\d)", f, l)
    def g(m):
        a, q, r = map(int, m.groups())
        return f"7 x {q} = {7 * q} and {a} - {7 * q} = {r}, so {m[0]}" if 7 * q + r == a and a >= 14 else m[0]
    return re.sub(r"(\d+) = 7 x (\d+) \+ (\d)(?!\d)", g, l)


def _rate(l):
    m = re.search(r"(\d+) x (\d+)/60 = (\d+) minutes = ", l)
    if not m: return l
    t, r, v = map(int, m.groups()); g = abs(r - 60)
    if Fraction(t * r, 60) != v or not g: return l
    s = "+" if r > 60 else "-"
    return l[:m.start()] + f"{t} x {r}/60 minutes. {'Gain' if r > 60 else 'Loss'}: {t} x {g} = {t * g}, {t * g} / 60 = {t * g // 60}. {t} {s} {t * g // 60} = {v}. {v} minutes = " + l[m.end():]


def _walk_days(l):
    def seq(start, k, sign): return ", ".join(DAYS[(DAYS.index(start) + sign * i) % 7] for i in range(1, k + 1))
    for pat, sign in ((rf"is (\d) days? after {DAY} in the week: {DAY}", 1), (rf"Move (\d) days? forward from {DAY}: {DAY}", 1),
                      (rf"Move (\d) days? back from {DAY}: {DAY}", -1), (rf"count (\d) days? back from {DAY}: {DAY}", -1)):
        m = re.search(pat, l)
        if m and int(m[1]) > 1 and DAYS[(DAYS.index(m[2]) + sign * int(m[1])) % 7] == m[3]:
            return l[:m.start(3)] + seq(m[2], int(m[1]), sign) + ". So " + m[3] + l[m.end():]
    m = re.search(rf"The 1st is a {DAY}, so the first {DAY} is the (\d)\w\w \((\d) days? later\)\.", l)
    if m and int(m[4]) > 1 and DAYS[(DAYS.index(m[1]) + int(m[4])) % 7] == m[2] and int(m[3]) == int(m[4]) + 1:
        s = ", ".join(f"{i + 1} {DAYS[(DAYS.index(m[1]) + i) % 7]}" for i in range(int(m[3])))
        return l[:m.start()] + f"The 1st is a {m[1]}. Count on: {s}. So the first {m[2]} is the {m[3]}{'rd' if m[3] == '3' else 'th'}." + l[m.end():]
    return l


def _times(l):
    def f(m):
        h, mi, dh, dm, H, M = int(m[1]), int(m[2]), int(m[4]), int(m[5]), int(m[6]), int(m[7])
        s = 1 if m[3] == "+" else -1
        if (h * 60 + mi + s * (dh * 60 + dm)) % 1440 != H * 60 + M: return m[0]
        a = h * 60 + mi + s * dh * 60; b = a + s * dm
        c = lambda x: f"{x % 1440 // 60:02d}:{x % 60:02d}"
        return f"{m[1]}:{m[2]} {m[3]} {dh} hour{'s' * (dh != 1)} = {c(a)}, then {c(a)} {m[3]} {dm} minutes = {c(b)}"
    return re.sub(r"(\d\d):(\d\d) ([+-]) (\d+) hours? (\d+) minutes? = (\d\d):(\d\d)", f, l)


def _hands(l):
    def f(m):
        a = int(m[1])
        return f"|30 x {m[2]} - 5.5 x {a}| = |{m[3]} - ({5 * a} + {num(a / 2)})| = |{m[3]} - {m[4]}|" if 5.5 * a == float(m[4]) and a > 1 else m[0]
    return re.sub(r"\|30 x (?P<h>\d+) - 5\.5 x (\d+)\| = \|(\d+) - ([\d.]+)\|", lambda m: f(_M(m)), l)


class _M:       # the same match with the minutes first
    def __init__(self, m): self.m = m
    def __getitem__(self, i): return self.m[{0: 0, 1: 2, 2: 1, 3: 3, 4: 4}[i]]


def _muldiv(l):
    def f(m):
        a, b, c, r = int(m[1]), int(m[2]), int(m[3]), m[4]
        return f"{a} x {b} / {c}: {a} x {b} = {a * b}, {a * b} / {c} = {r}" if c and abs(a * b / c - float(r)) < 0.0051 else m[0]
    return re.sub(r"(?<![\d.])(\d+) x (\d+) / (\d+) = (\d+(?:\.\d+)?)(?![\d.]*\d)", f, l)


def calendar(q, s):
    out = []
    for l in s.split("\n"):
        for f in (_sums, _mod, _rate, _walk_days, _times, _hands, _muldiv): l = f(l)
        out.append(l)
    return "\n".join(out)


# ---- seating: say why a seat breaks a clue ----
ORD = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh".split())}
NUM = {w: i for i, w in enumerate("zero one two three four five six".split())}
P = r"([A-Z][a-z]+)"
REL = [(rf"{P} (?:sits|is seated) immediately to {P}'s (left|right)\.", "off"), (rf"{P} (?:sits|is seated) immediately to the (left|right) of {P}\.", "off2"),
       (rf"{P} (?:sits|is seated) (second|third) to the (left|right) of {P}\.", "offk"), (rf"{P} and {P} are the two immediate neighbours of {P}\.", "mid"),
       (rf"{P} sits between {P} and {P}, next to both of them\.", "mid2"), (rf"{P} is an immediate neighbour of {P}\.", "adj"), (rf"{P} and {P} sit next to each other\.", "adj"),
       (rf"{P} and {P} are not neighbours\.", "nadj"), (rf"{P} does not sit next to {P}\.", "nadj"),
       (rf"(?:There are exactly|Exactly) (\w+) (?:people|person) (?:sits? )?between {P} and {P}\.", "gap"), (rf"{P} (?:is seated|sits) somewhere to {P}'s (left|right)\.", "side"),
       (rf"{P} (?:is seated|sits) somewhere to the (left|right) of {P}\.", "side2"), (rf"{P} sits directly opposite {P}\.", "opp"), (rf"{P} and {P} sit facing each other across the table\.", "opp"),
       (rf"{P} (?:sits at one of the two ends of the row|occupies an end seat)\.", "end"), (rf"{P} (?:does not sit at either end of the row|is not seated at an end)\.", "nend")]


def parse(c):
    for pat, k in REL:
        m = re.fullmatch(pat, c)
        if not m: continue
        g = m.groups()
        if k == "off": return "off", g[0], g[1], 1 if g[2] == "right" else -1          # g0 = g1 + d
        if k == "off2": return "off", g[0], g[2], 1 if g[1] == "right" else -1
        if k == "offk": return "off", g[0], g[3], ORD[g[1]] * (1 if g[2] == "right" else -1)
        if k == "mid": return "mid", g[2], g[0], g[1]
        if k == "mid2": return "mid", g[0], g[1], g[2]
        if k == "gap": return ("gap", g[1], g[2], NUM[g[0]] + 1) if g[0] in NUM else None
        if k == "side": return "side", g[0], g[1], g[2]
        if k == "side2": return "side", g[0], g[2], g[1]
        return (k, *g)
    return None


def seating(q, s):
    clues = {int(a): parse(b.strip()) for a, b in re.findall(r"^(\d+)\. (.*)$", q, re.M)}
    m = re.search(r"number the seats 1 to (\d+)", s, re.I)
    if not m: return s
    n, ring, at, out = int(m[1]), "clockwise" in s, {}, []

    def where(p, x, d):
        """Seat of someone d seats to the right of x (row: numbers go up to the right; ring: numbers go down to the right)."""
        t = x - d if ring else x + d
        return (t - 1) % n + 1 if ring else t

    def state(t, me, who):
        if not ring and not 1 <= t <= n: return "which does not exist"
        if at.get(who) is not None: return None if at[who] == t else f"but {who} is in seat {at[who]}"
        for p, x in at.items():
            if x == t and p != who: return f"taken by {p}"
        return None

    def why(p, x, k):
        """A short reason why p in seat x breaks clue k by itself, or None."""
        c = clues.get(k)
        if not c or p not in c[1:]: return None
        at2 = dict(at); at2[p] = x
        def need(who, t):
            if not ring and not 1 <= t <= n: return f"{who} would need seat {t}, which does not exist"
            if who in at: return None if at[who] == t else f"{who} would need seat {t} but is in seat {at[who]}"
            for z, y in at2.items():
                if y == t: return f"{who} would need seat {t}, taken by {z}"
            return None
        if c[0] == "off":
            return need(c[2], where(None, x, -c[3])) if p == c[1] else need(c[1], where(None, x, c[3]))
        sides = lambda y, d=1: [t for t in {where(None, y, d), where(None, y, -d)} if ring or 1 <= t <= n]
        if c[0] in ("adj", "gap", "opp"):
            d = 1 if c[0] == "adj" else c[3] if c[0] == "gap" else n // 2
            if c[0] == "gap" and ring: return None
            o = c[2] if p == c[1] else c[1]; t = sorted(sides(x, d))
            if not t: return f"{o} would have no seat"
            if any(need(o, y) is None for y in t): return None
            if o in at: return f"{o} would need seat {' or '.join(map(str, t))} but is in seat {at[o]}"
            return f"{o} would need seat {' or '.join(map(str, t))}, already taken" if len(t) > 1 else need(o, t[0])
        if c[0] == "nadj":
            o = c[2] if p == c[1] else c[1]
            return f"it is next to {o} in seat {at[o]}" if o in at and at[o] in sides(x) else None
        if c[0] == "mid":
            if p == c[1]:
                t = sorted(sides(x))
                if len(t) < 2: return f"an end seat has only one neighbour"
                a, b = c[2], c[3]
                for y in t:
                    z = [w for w, v in at.items() if v == y and w not in (a, b)]
                    if z: return f"{z[0]} is next to it in seat {y}"
                for o in (a, b):
                    if o in at and at[o] not in t: return f"{o} is in seat {at[o]}, not next to it"
                return None
            o, mid = (c[3] if p == c[2] else c[2]), c[1]
            if mid in at: return f"it is not next to {mid} in seat {at[mid]}" if x not in sides(at[mid]) else None
            if o in at:
                ok = any(where(None, x, 2 * e) == at[o] and need(mid, where(None, x, e)) is None for e in (1, -1))
                return None if ok else f"{mid} would not fit between seat {x} and {o} in seat {at[o]}"
            return None
        if c[0] == "end": return f"it is not an end seat" if x not in (1, n) else None
        if c[0] == "nend": return f"it is an end seat" if x in (1, n) else None
        if c[0] == "side" and not ring:
            o = c[2] if p == c[1] else c[1]; right = (c[3] == "right") == (p == c[1])      # p must be to the right of o
            if o in at: return None if (x > at[o]) == right else f"{o} is in seat {at[o]}"
            return f"no seat is left for {o} beyond it" if x == (1 if right else n) else None
        return None

    seatlist = lambda t: [int(z) for z in re.findall(r"\d+", t)]
    changed = 0
    for l in s.split("\n"):
        m = re.match(rf"(?:Only relative positions matter, so put {P} in seat 1)", l)
        if m: at[m[1]] = 1; out.append(l); continue
        m = re.match(rf"{P} could only use the free seats? ([\d, and]+); (.*?)\. So \1 is in seat (\d+)\.$", l)
        if m:
            p, why_txt, ok = m[1], [], True
            for seats, k, given in re.findall(r"seats? ([\d, and]+) would break clue (\d+)((?: \(given clues? [\d, and]+\))?)", m[3]):
                for x in seatlist(seats):
                    r = why(p, x, int(k))
                    if r is None: ok = False; break
                    why_txt.append((x, f"In seat {x}, clue {k} fails: {r}"))
            free = seatlist(m[2])
            if ok and why_txt and sorted([x for x, _ in why_txt] + [int(m[4])]) == sorted(free):
                l = f"{p} could only use the free seats {m[2]}. " + ". ".join(t for _, t in sorted(why_txt)) + f". So {p} is in seat {m[4]}."; changed += 1
            at[p] = int(m[4]); out.append(l); continue
        if "Suppose" in l:
            m = re.search(rf"so {P} is in seat (\d+)\.$", l)
            if m: at[m[1]] = int(m[2])
            out.append(l); continue
        m = re.match(rf"Clue (\d+): since {P} is in seat (\d+), {P} must be in seat (\d+)", l)
        c = clues.get(int(m[1])) if m else None
        if c and c[0] == "off" and {c[1], c[2]} == {m[2], m[4]}:
            d = c[3] if m[4] == c[1] else -c[3]; d = -d if ring else d       # change of the seat number from the known person to the new one
            x, t = int(m[3]), int(m[3]) + d; wrap = (t - 1) % n + 1 if ring else t
            if wrap == int(m[5]):
                side = "left" if (d > 0) == ring else "right"
                l = f"Clue {m[1]}: {m[4]} is {abs(d)} seat{'s' * (abs(d) > 1)} to {m[2]}'s {side}, and {m[2]} is in seat {x}: {x} {'+' if d > 0 else '-'} {abs(d)} = {t}{f', which is seat {wrap}' if wrap != t else ''}. So {m[4]} must be in seat {wrap}" + l[m.end():]
        for a, b in re.findall(rf"{P} (?:is|must be|, )?\s?in seat (\d+)", l): at[a] = int(b)
        m = re.search(r"Only seat (\d+) is still free, so ([A-Z][a-z]+) sits there", l)
        if m: at[m[2]] = int(m[1])
        out.append(l)
    return "\n".join(out)


# ---- scheduling: list the day pairs a clue allows, and who is on the other days ----
def _days(t): return {DAYS.index(d) for d in re.findall(DAY, t)}


def scheduling(q, s):
    m = re.search(rf"from {DAY} to {DAY}", q)
    if not m: return s
    ALL = set(range(DAYS.index(m[1]), DAYS.index(m[2]) + 1))
    lists = [re.split(r", | and ", x) for x in re.findall(r"(?:[A-Z]\w+, )+[A-Z]\w+ and [A-Z]\w+", q)]
    low = lambda x: x[0].lower() + x[1:] if x.startswith("The ") else x
    rel = {}
    for k, c in re.findall(r"^(\d+)\. (.*)\.$", q, re.M):
        for pat, f in ((r"(.+) is on the day immediately before (.+)", lambda d, g: d == -1), (r"(.+) is on the day immediately after (.+)", lambda d, g: d == 1),
                       (r"(.+) is (?:some time before|on an earlier day than) (.+)", lambda d, g: d < 0), (r"(.+) is (?:some time after|on a later day than) (.+)", lambda d, g: d > 0),
                       (r"(.+) and (.+) are on consecutive days", lambda d, g: abs(d) == 1), (r"There (?:is|are) exactly (?P<n>\w+) days? between (.+) and (.+)", lambda d, g: abs(d) == NUM.get(g, 99) + 1)):
            m = re.fullmatch(pat, c)
            if m:
                g = [x for x in m.groups()]; n = g.pop(0) if "exactly" in pat else None
                rel[int(k)] = (low(g[0]), low(g[1]), lambda d, f=f, n=n: f(d, n)); break
    dom, out = {}, []
    get = lambda x: dom.setdefault(low(x), set(ALL))
    name = lambda x: next((w for li in lists for w in li if re.search(rf"\b{w}\b", x)), None)

    def facts(t):
        """item -> set of days, from a phrase such as 'The Pune meeting can only be on Tuesday or Wednesday and Aditi's meeting is not on Friday'."""
        r = {}
        for a, v, d in re.findall(rf"((?:[Tt]he )?[A-Z]?[\w' ]+?) (is on|is not on|can only be on|must be on|cannot be on) ((?:{DAY[1:-1]})(?:(?:, | or )(?:{DAY[1:-1]}))*)", t):
            a = low(re.sub(r"^\s*(?:and|so)\s+", "", a).strip()); x = _days(d)
            r[a] = ALL - x if "not" in v else x
        return r

    for l in s.split("\n"):
        m = re.fullmatch(r"- (.*), so by clue (\d+), (.*)\.", l)
        if m and int(m[2]) in rel:
            a, b, f = rel[int(m[2])]; F, G = facts(m[1]), facts(m[3])
            if set(F) | set(G) <= {a, b}:
                pr = [(x, y) for x in sorted(F.get(a, ALL)) for y in sorted(F.get(b, ALL)) if x != y and f(x - y)]
                got = {a: {x for x, _ in pr}, b: {y for _, y in pr}}
                if pr and len(pr) <= 5 and G and all(got[z] == v for z, v in G.items()):
                    t = " or ".join(f"{DAYS[x]} and {DAYS[y]}" for x, y in pr)
                    l = f"- {m[1]}. Clue {m[2]} then allows {a} and {b} on {t}. So {m[3]}."
        m = re.fullmatch(rf"- Among the (\w+), only (\w+) can still be on {DAY}, so (.*)\.", l)
        if m:
            li = next((x for x in lists if m[2] in x), None); d = DAYS.index(m[3])
            its = {w: [k for k in dom if re.search(rf"\b{w}\b", k)] for w in li or []}
            def off(w): return any(d not in dom[k] for k in its[w]) or any(dom[k] == {d} for z in li if z != w for k in its[z])
            if li and all(off(w) for w in li if w != m[2]):
                say = [f"{w} is on {DAYS[min(dom[its[w][0]])]}" if its[w] and len(dom[its[w][0]]) == 1 else f"{w} cannot be on {m[3]}" for w in li if w != m[2]]
                l = f"- Who can be on {m[3]}? {', '.join(say)}. Among the {m[1]}, only {m[2]} is left, so {m[4]}."
        m = re.fullmatch(rf"- The only day left for (.*) is {DAY}\.", l)
        if m:
            w = name(m[1]); li = next((x for x in lists if w in x), []); say = []
            for d in sorted(ALL - {DAYS.index(m[2])}):
                z = next((z for z in li if z != w for k in dom if re.search(rf"\b{z}\b", k) and dom[k] == {d}), None)
                if z: say.append(f"{DAYS[d]} is taken by {z}")
                elif d not in get(m[1]): say.append(f"{DAYS[d]} is ruled out")
                else: say = None; break
            if say: l = f"- For {m[1]}: {', '.join(say)}. The only day left is {m[2]}."
            dom[low(m[1])] = {DAYS.index(m[2])}
        out.append(l)
        t = re.split(r", so by clue \d+, |\. So |, so |By clue \d+, ", l)[-1]
        for k, v in facts(t).items():
            if name(k): dom[k] = get(k) & v or v
    return "\n".join(out)


# ---- letter codes ----
POS = {c: i + 1 for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}


def _arrow(m):
    """M->U (+8) becomes M(13)->U(21) (+8)."""
    a, b, k = m[1], m[2], int(m[4])
    return f"{a}({POS[a]})->{b}({POS[b]}) {m[3]}{m[4]}" if (POS[b] - POS[a] - k) % 26 == 0 else m[0]


def _shift(m):
    """Y+5=D becomes Y(25)+5=30-26=4=D."""
    a, k, b = m[1], int(m[2]), m[3]
    n = POS[a] + k
    if (n - POS[b]) % 26 or abs(n - POS[b]) > 26: return m[0]
    return f"{a}({POS[a]}){m[2]}={n}" + ("" if n == POS[b] else f"{'-' if n > 26 else '+'}26={POS[b]}") + f"={b}"


def _add(v):
    """8, 15, 14 becomes 8+15=23, +14=37."""
    t, out = v[0], []
    for i, x in enumerate(v[1:]): t += x; out.append(f"{v[0]}+{x}={t}" if i == 0 else f"+{x}={t}")
    return ", ".join(out)


def coding(q, sol):
    """Letter positions next to every letter that moves, and letter sums added up one letter at a time."""
    rev = "Z=1, Y=2" in sol
    def total(m):
        v = [27 - POS[c] if rev else POS[c] for c in m[1]]
        return f"{m[1]} ({m[2]} letters): {_add(v)}, sum {m[3]}" if len(v) > 1 and sum(v) == int(m[3]) == sum(v) and len(v) == int(m[2]) else m[0]
    def final(m):
        v = [int(x) for x in m[2].split("+")]
        return f"Now {m[1]}: {m[2]}; {_add(v)}" if sum(v) == int(m[3]) else m[0]
    out = []
    for l in sol.split("\n"):
        if not l.startswith("ANSWER"):
            l = re.sub(r"\b([A-Z])->([A-Z]) (\(?)([+-]\d+)", _arrow, l)
            l = re.sub(r"\b([A-Z])([+-]\d+)=([A-Z])\b", _shift, l)
            l = re.sub(r"\b([A-Z]{2,}) \((\d+) letters\): sum (\d+)", total, l)
            l = re.sub(r"^Now ([A-Z]+): (\d+(?:\+\d+)+) = (\d+)", final, l)
        out.append(l)
    return "\n".join(out)


FN = {"calendar": calendar, "coding": coding, "seating": seating, "scheduling": scheduling}


def clearer(r, limit=850):
    """limit: estimated tokens; a longer solution stays as it was, so that everything fits the 1,024 tokens of an answer."""
    from puzzlegen.core import approx_tokens
    f = FN.get(r["family"])
    if not f: return r["solution"], 0
    s = f(r["question"], r["solution"])
    if approx_tokens(s) > limit: return r["solution"], 0
    assert s.split("\n")[-1] == r["solution"].split("\n")[-1], r["id"]
    return s, sum(a != b for a, b in zip(s.split("\n"), r["solution"].split("\n")))


def plain_ending(row):
    """A teacher solution whose last line is always the plain "ANSWER: <known answer>", without bold or headings.
    Only the ending changes; a solution that doesn't end in an answer line stays as it is."""
    s = row["solution"].rstrip()
    m = list(re.finditer(r"(?i)ANSWER[*_`]*\s*[:\uff1a]\s*(.+)", s))
    if not m: return s
    m, start = m[-1], s.rfind("\n", 0, m[-1].start()) + 1
    if not re.fullmatch(r"(?i)[^\w]*(final\s+)?", s[start:m.start()]) or s[m.end():].strip("*_` \n"): return s
    return s[:start].rstrip() + f"\n\nANSWER: {row['answer']}"

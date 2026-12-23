"""Position puzzles (seating, floors, schedules, grids): clue objects, a uniqueness check and a written deduction.

This runs only when training data is made. The model never has access to it."""
from __future__ import annotations
from itertools import product
from .core import Retry


class Clue:
    def __init__(self, vars, pred, text):
        self.vars, self.pred, self.text = tuple(vars), pred, text

    def ok(self, sol):
        return self.pred(*(sol[v] for v in self.vars))


class Problem:
    def __init__(self, groups, n, clues, fix=None):
        self.fix = fix or {}        # {variable: position} given for free (round tables: one person is the reference)
        self.groups, self.n, self.clues = groups, n, clues   # groups: lists of variables, all different inside a group
        self.vars = [v for g in groups for v in g]
        self.group_of = {v: g for g in groups for v in g}

    def full(self):
        D = {v: frozenset(range(1, self.n + 1)) for v in self.vars}
        for v, x in self.fix.items():
            for u in self.group_of[v]:
                D[u] = D[u] - {x}
            D[v] = frozenset([x])
        return D

    # --- plain propagation, used for solving ---
    def _prop(self, D):
        D = dict(D)
        changed = True
        while changed:
            changed = False
            for c in self.clues:
                new = [set() for _ in c.vars]
                for t in product(*(D[v] for v in c.vars)):
                    if c.pred(*t):
                        for s, x in zip(new, t):
                            s.add(x)
                for v, s in zip(c.vars, new):
                    if len(s) < len(D[v]):
                        if not s:
                            return None
                        D[v] = frozenset(s)
                        changed = True
            for g in self.groups:
                for v in g:
                    if len(D[v]) == 1:
                        for u in g:
                            if u != v and D[v] <= D[u]:
                                D[u] = D[u] - D[v]
                                if not D[u]:
                                    return None
                                changed = True
                for p in range(1, self.n + 1):
                    w = [v for v in g if p in D[v]]
                    if not w:
                        return None
                    if len(w) == 1 and len(D[w[0]]) > 1:
                        D[w[0]] = frozenset([p])
                        changed = True
        return D

    def count(self, limit=2, D=None):
        D = self._prop(D or self.full())
        if D is None:
            return 0
        open_ = [v for v in self.vars if len(D[v]) > 1]
        if not open_:
            return 1
        v = min(open_, key=lambda u: len(D[u]))
        n = 0
        for x in sorted(D[v]):
            n += self.count(limit - n, {**D, v: frozenset([x])})
            if n >= limit:
                break
        return n


def pick_clues(rng, groups, n, sol, pool, keep_extra=0, max_clues=16, fix=None):
    """Smallest-ish subset of true clues (pool, shuffled) that has exactly one solution."""
    chosen = []
    P = Problem(groups, n, chosen, fix)
    for c in pool:
        assert c.ok(sol), c.text
        chosen.append(c)
        if len(chosen) >= n - 2 and P.count() == 1:
            break
    else:
        raise Retry
    extra = keep_extra
    for c in list(chosen):
        if len(chosen) <= 2:
            break
        P.clues = [x for x in chosen if x is not c]
        if P.count() == 1:
            if extra > 0:
                extra -= 1
            else:
                chosen = P.clues
        P.clues = chosen
    if len(chosen) > max_clues:
        raise Retry
    rng.shuffle(chosen)
    return Problem(groups, n, chosen, fix)


class Writer:
    """How a domain is worded. at(v, xs) -> 'Ravi is in seat 5' / 'Ravi is in seat 2 or 4'."""

    def __init__(self, at, among="", start=""):
        self.at, self.among, self.start = at, among, start


def explain(P, W, query_vars, depth=1, max_steps=40):
    """Human-style deduction: one line per clue use, cut back to the lines the answer depends on.
    Uses short trial assumptions ('Try ...') when direct deduction is stuck."""
    steps = []            # (text, reads:set[step], )
    lines = _run(P, W, P.full(), {v: None for v in P.vars}, steps, set(query_vars), depth, max_steps)
    if lines is None:
        raise Retry
    D, src = lines
    need, stack = set(), [src[v] for v in query_vars if src[v] is not None]
    while stack:
        i = stack.pop()
        if i in need:
            continue
        need.add(i)
        stack += [j for j in steps[i][1] if j is not None]
    return [steps[i][0] for i in sorted(need) if steps[i][0]], D


def _phr(W, D, n, vs):
    """Known facts about vs worth quoting (skip variables that are still unrestricted)."""
    return [W.at(v, sorted(D[v])) for v in vs if len(D[v]) < n]


def _run(P, W, D, src, steps, goal, depth, max_steps):
    D, src = dict(D), dict(src)
    n = full = P.n

    def add(text, reads):
        steps.append((text, set(reads)))
        if len(steps) > 160:
            raise Retry
        return len(steps) - 1

    while True:
        if goal and all(len(D[v]) == 1 for v in goal):
            return D, src
        best = None
        # 1. clues, preferring those that fix a variable, then those that shrink the most
        for k, c in enumerate(P.clues):
            new = [set() for _ in c.vars]
            for t in product(*(D[v] for v in c.vars)):
                if c.pred(*t):
                    for s, x in zip(new, t):
                        s.add(x)
            ch = [(v, frozenset(s)) for v, s in zip(c.vars, new) if len(s) < len(D[v])]
            if any(not s for _, s in ch):
                facts = _phr(W, D, full, c.vars)
                i = add(f"Clue {k + 1} fails" + (f" because {' and '.join(facts)}." if facts else "."), [src[v] for v in c.vars])
                return ("contra", i)
            if ch:
                fixed = sum(len(s) == 1 for _, s in ch)
                score = (fixed > 0, -min(len(s) for _, s in ch), sum(len(D[v]) - len(s) for v, s in ch))
                if best is None or score > best[0]:
                    best = (score, k, c, ch)
        # 2. only one place / only one candidate left (cheap, try before weak clue uses)
        hid = None
        for g in P.groups:
            for p in range(1, n + 1):
                w = [v for v in g if p in D[v]]
                if not w:
                    i = add(f"Nobody can take position {p}, which is impossible." if not W.among else W.among(g, p, None),
                            [src[v] for v in g])
                    return ("contra", i)
                if len(w) == 1 and len(D[w[0]]) > 1 and hid is None:
                    hid = (g, p, w[0])
        if best and best[0][0]:
            pass
        elif hid:
            g, p, v = hid
            i = add(W.among(g, p, v), [src[u] for u in g])
            D[v], src[v] = frozenset([p]), i
            r = _elim(P, D, src, [v], add, W)
            if r is not None:
                return ("contra", r)
            continue
        if best:
            _, k, c, ch = best
            facts = _phr(W, D, full, c.vars)
            res = " and ".join(W.at(v, sorted(s)) for v, s in ch)
            i = add(f"Clue {k + 1}: " + (f"since {' and '.join(facts)}, " if facts else "") + res + ".",
                    [src[v] for v in c.vars])
            for v, s in ch:
                D[v], src[v] = s, i
            r = _elim(P, D, src, [v for v, s in ch if len(s) == 1], add, W)
            if r is not None:
                return ("contra", r)
            continue
        # 3. stuck: assume one value of the most restricted variable and refute it
        if depth <= 0:
            return None
        open_ = sorted((v for v in P.vars if len(D[v]) > 1), key=lambda v: (len(D[v]), -sum(v in c.vars for c in P.clues)))
        done = False
        cand = None
        for v in open_[:4]:
            for x in sorted(D[v]):
                sub = []
                r = _run(P, W, {**D, v: frozenset([x])}, {**src, v: None}, _Offset(steps, sub), None, 0, max_steps)
                if isinstance(r, tuple) and r[0] == "contra":
                    chain = _slice(sub, r[1], len(steps))
                    ext = {j for t, rd in chain for j in rd if j is not None and j < len(steps)} | {src[v]}
                    if cand is None or len(chain) < len(cand[2]):
                        cand = (v, x, chain, ext)
        if cand and len(cand[2]) <= 6:
            v, x, chain, ext = cand
            rest = D[v] - {x}
            i = add(f"Try {W.at(v, [x])}. " + " ".join(t for t, _ in chain if t) + f" Contradiction, so {W.at(v, sorted(rest))}.", ext)
            D[v], src[v] = rest, i
            if len(rest) == 1:
                r = _elim(P, D, src, [v], add, W)
                if r is not None:
                    return ("contra", r)
            done = True
        if not done:
            return None


class _Offset(list):
    """Steps of a trial branch, numbered after the main steps but stored apart."""

    def __init__(self, base, sub):
        self.base, self.sub = len(base), sub

    def append(self, x):
        self.sub.append(x)

    def __len__(self):
        return self.base + len(self.sub)


def _slice(sub, last, base):
    need, stack = set(), [last]
    while stack:
        i = stack.pop()
        if i is None or i < base or i in need:
            continue
        need.add(i)
        stack += list(sub[i - base][1])
    return [sub[i - base] for i in sorted(need)]


def _elim(P, D, src, fixed, add, W):
    """Silent 'position taken' bookkeeping; a variable fixed this way gets its own line."""
    queue = list(fixed)
    while queue:
        v = queue.pop()
        p = next(iter(D[v]))
        for u in P.group_of[v]:
            if u == v or p not in D[u]:
                continue
            if len(D[u]) == 1:
                return add(f"{W.at(v, [p])} and {W.at(u, [p])} clash.", [src[v], src[u]])
            D[u] = D[u] - {p}
            reads = [src[u], src[v]] + [src[w] for w in P.group_of[v] if len(D[w]) == 1 and w != u]
            if len(D[u]) == 1:
                src[u] = add(f"So {W.at(u, sorted(D[u]))} (the only one left).", reads)
                queue.append(u)
            else:
                steps_ref = _Merge(reads)
                src[u] = add("", steps_ref)
    return None


class _Merge(list):
    pass

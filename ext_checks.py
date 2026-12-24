"""Independent checks of SynLogic answers: each puzzle is solved again from its question text alone. Only training data is checked here;
nothing in this file is used when the model answers a puzzle."""
import ast, re, string
from fractions import Fraction

AZ = string.ascii_uppercase
SYM = "◇♡◎☆⊕▽□⊗○♢⊙△"

# ---- made-up operators ----


def solve_operators(q):
    """Read the definitions and the order of operations from the question and work out the expression exactly."""
    rules = {}
    for sym, body in re.findall(rf"(?:Define|and) ([{SYM}]), the rules are as follows:\n(.*?)(?=\nand [{SYM}],|\nThe precedence)", q, re.S):
        rules[sym] = [(c.strip(), e.strip()) for c, s, e in re.findall(r"(on the real number field|when [^,]+|otherwise), x (\S) y = (.+?)[;.](?=\n|$)", body) if s == sym]
    order = re.search(r"The precedence of operations: (.+?)\.\n", q).group(1)
    levels = [[o.strip() for o in part.split("=")] for part in order.split(">")]
    prec = {o: len(levels) - i for i, l in enumerate(levels) for o in l}

    def holds(c, x, y):
        if c in ("on the real number field", "otherwise"): return True
        if m := re.fullmatch(r"when ([xy]) is a multiple of (\d+)", c): return {"x": x, "y": y}[m[1]] % int(m[2]) == 0
        if m := re.fullmatch(r"when ([xy]) is (odd|even)", c): return {"x": x, "y": y}[m[1]] % 2 == (m[2] == "odd")
        if m := re.fullmatch(r"when x and y are both (odd|even)", c): return x % 2 == y % 2 == (m[1] == "odd")
        if m := re.fullmatch(r"when the sum of x and y is (odd|even)", c): return (x + y) % 2 == (m[1] == "odd")
        return {"when x is less than y": x < y, "when x is greater than y": x > y, "when x is equal to y": x == y}[c]

    def apply(o, a, b, depth):
        if o in rules:
            return run(next(e for c, e in rules[o] if holds(c, a, b)), {"x": a, "y": b}, depth + 1)
        if o == "**":
            if b.denominator != 1 or abs(b) > 8: raise ValueError("power")
            return a ** int(b)
        return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b, "%": lambda: a % b}[o]()

    def run(expr, env, depth=0):
        if depth > 12: raise ValueError("too deep")
        tok, i = re.findall(rf"\d+|\*\*|[A-Za-z]+|[-+*/%()]|[{SYM}]", expr), 0

        def atom():
            nonlocal i
            t = tok[i]; i += 1
            if t.isdigit(): return Fraction(t)
            if t in env: return env[t]
            if t == "-": return -climb(prec["*"])
            if t.lower() == "abs": i += 1; v = abs(climb(0)); i += 1; return v
            if t == "(": v = climb(0); i += 1; return v
            raise ValueError(t)

        def climb(low):
            nonlocal i
            v = atom()
            while i < len(tok) and tok[i] in prec and prec[tok[i]] > low:
                o = tok[i]; i += 1
                v = apply(o, v, climb(prec[o] - (o == "**")), depth)
            return v
        v = climb(0)
        if i != len(tok): raise ValueError("left over")
        return v
    return run(re.search(r"\nWork out (.+)\n", q).group(1), {})


# ---- ciphers ----
MORSE = dict(zip(AZ, ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --..".split()))


def tables(rule):
    """Substitution tables written in the rule, as 26-letter strings."""
    out = {m for m in re.findall(r"(?<![A-Z])[A-Z]{26}(?![A-Z])", rule) if len(set(m)) == 26}
    for m in re.findall(r"\{[^{}]*\}", rule):
        d = dict(re.findall(r"['\"]?([A-Z])['\"]?\s*:\s*['\"]([A-Z])['\"]", m))
        if len(d) == 26: out.add("".join(d[c] for c in AZ))
    for m in re.findall(r"(?:['\"]?[A-Z]['\"]?,?\s*){26}", rule):
        s = "".join(re.findall("[A-Z]", m))
        if len(set(s)) == 26: out.add(s)
    return out - {AZ}


def cipher_ok(q, answer):
    """True only if encoding the plain text by a method and key written in the rule gives exactly the coded text."""
    rule, ask = q.split("### Question:", 1)
    m = re.search(r"(Plaintext|Ciphertext)\W*?[:：]\s*\"?([^\"\n]+)", ask)
    if not m: return None
    given, enc = m.group(2).strip(), "Give the encrypted" in ask
    if enc != (m.group(1) == "Plaintext"): return None
    P, C = (given, answer) if enc else (answer, given)
    if not re.fullmatch("[A-Z]+", P): return None
    low, n = q.lower(), len(P)
    nums = {abs(int(x)) for x in re.findall(r"-?\d+", q)}
    ps = [AZ.index(c) for c in P]
    if re.fullmatch("[A-Z]+", C):
        if len(C) == n:
            cs = [AZ.index(c) for c in C]
            off = [(c - p) % 26 for p, c in zip(ps, cs)]
            if n >= 4 and len(set(off)) == 1 and off[0] and ("shift" in low or "caesar" in low) and nums & {off[0], 26 - off[0]}: return "shift"
            for t in tables(rule):
                if all(t[p] == c for p, c in zip(ps, C)): return "table"
            if C == P[::-1] and "revers" in low and n >= 4: return "reverse"
            if all((p + c) == 25 for p, c in zip(ps, cs)) and ("atbash" in low or "revers" in low): return "atbash"
            for a, b in re.findall(r"A\W*[:=]\s*(\d+).{0,40}?B\W*[:=]\s*(\d+)", q, re.S):
                if all((int(a) * p + int(b)) % 26 == c for p, c in zip(ps, cs)): return "affine"
            for w in set(re.findall(r"\b[A-Z]{2,15}\b", q)) - {P, C}:
                if n > len(w) and all(o == AZ.index(w[i % len(w)]) for i, o in enumerate(off)): return "vigenere"
            if m2 := re.search(r"even\D{0,30}?(-?\d+).{0,60}?odd\D{0,30}?(-?\d+)", rule, re.S):
                e, o = int(m2[1]) % 26, int(m2[2]) % 26
                if n >= 4 and all(x == (o if i % 2 else e) for i, x in enumerate(off)): return "even/odd shift"
            for l in re.findall(r"\[([^\[\]]*)\]", q):
                k = [int(x) for x in re.findall(r"-?\d+", l)]
                if len(k) >= 2 and not re.search("[A-Za-z]", l):
                    if n > len(k) and all(x == k[i % len(k)] % 26 for i, x in enumerate(off)): return "shift list"
                    if sorted(k) == list(range(n)) and len(set(k)) == n:
                        if "".join(P[i] for i in k) == C or "".join(C[i] for i in k) == P: return "reorder"
        for w, c in ((r"repeat_count\D*(\d+)", lambda k: "".join(x * k for x in P)),):
            if (m3 := re.search(w, q)) and c(int(m3[1])) == C: return "repeat"
        return None
    if re.fullmatch("[01]+", C) and len(C) == 8 * n and "8-bit" in low:
        return "binary" if "".join(f"{ord(c):08b}" for c in P) == C else None
    if re.fullmatch(r"\d+(?:\s*,\s*\d+)+", C):
        v = [int(x) for x in C.split(",")]
        if len(v) == n:
            for k in nums | {1}:
                if k and "ascii" in low and all(x == ord(c) * k for x, c in zip(v, P)): return "ascii times key"
            for k in nums:
                if "ascii" in low and all(x == ord(c) + k for x, c in zip(v, P)): return "ascii plus key"
        return None
    if re.fullmatch(r"[.\-\s/]+", C): return "morse" if " ".join(MORSE[c] for c in P) == " ".join(C.replace("/", " ").split()) else None
    d = dict(re.findall(r"['\"]([A-Z])['\"]\s*:\s*['\"](\d+)['\"]", rule))
    if d and set(P) <= set(d) and "".join(d[c] for c in P) == C: return "number table"
    return None

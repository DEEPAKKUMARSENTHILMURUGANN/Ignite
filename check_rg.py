"""Spot checks of the Reasoning Gym rows with independent formulas, where the question is easy to parse. python check_rg.py rg/pool.jsonl"""
import collections, json, math, re, sys
C = collections.Counter
R = [json.loads(l) for l in open(sys.argv[1])]
print(dict(C(r["family"] for r in R)))
for f in sorted({r["family"] for r in R}): print(f, C(r["answer"] for r in R if r["family"] == f).most_common(3))
n, bad = C(), C()
for r in R:
    f, q, a, x = r["family"][3:], r["question"], r["answer"], None
    if f in ("gcd", "lcm"): x = getattr(math, f)(*map(int, re.findall(r"\d+", q.split("numbers:")[1].split(".")[0].split("\n")[0])))
    elif f == "coin_flip" and (m := re.search(r"exactly (\d+) \w+ in (\d+)", q)): x = math.comb(int(m[2]), int(m[1])) / 2 ** int(m[2])
    elif f == "spell_backward": x = re.search(r": (\w+)\n", q)[1][::-1]
    elif f == "letter_counting" and (m := re.search(r'letter "(\w)" appear in the text: "(.*)"', q, re.S)): x = m[2].lower().count(m[1].lower())
    elif f == "simple_equations" and (m := re.search(r"for (\w): (.*)=(.*)", q)):
        x = a if abs(eval(re.sub(rf"\b{m[1]}\b", f"({a})", m[2])) - eval(re.sub(rf"\b{m[1]}\b", f"({a})", m[3].split(chr(10))[0]))) < 1e-9 else "wrong"
    elif f == "count_primes" and (m := re.search(r"between (\d+) and (\d+)", q)): x = sum(p > 1 and all(p % k for k in range(2, int(p ** .5) + 1)) for p in range(int(m[1]), int(m[2]) + 1))
    elif f == "self_reference":
        T = re.findall(r"Statement \d+: '(.*?)'\n", q); N = len(T); x = 0
        prime = lambda k: k > 1 and all(k % j for j in range(2, k))
        for w in range(2 ** N):
            v = [w >> i & 1 == 1 for i in range(N)]; ok = True
            for t, s in zip(v, T):
                k = sum(v) if "true" in s and "Either" not in s else N - sum(v)
                if m := re.match(r"(At least|At most|Exactly) (\d+)", s): h = {"At least": k >= int(m[2]), "At most": k <= int(m[2]), "Exactly": k == int(m[2])}[m[1]]
                elif m := re.match(r"Either Statement (\d+) or Statement (\d+) is (true|false), but not both", s): h = v[int(m[1]) - 1] != v[int(m[2]) - 1]
                elif "prime" in s: h = prime(k)
                elif "composite" in s: h = k > 1 and not prime(k)
                else: h = None
                if h is None: ok = None; break
                if h != t: ok = False; break
            if ok is None: x = None; break
            x += ok
    elif f == "maze":
        g = [l for l in q.split("```")[1].strip().split("\n")]
        a0, b0 = re.search(r"from '(.)' \(start\) to '(.)'", q).groups(); wall = re.search(r"'(.)' = Wall", q)[1]
        pos = {ch: (i, j) for i, l in enumerate(g) for j, ch in enumerate(l)}; D = {pos[a0]: 0}; Q = [pos[a0]]
        for i, j in Q:
            for p in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= p[0] < len(g) and 0 <= p[1] < len(g[p[0]]) and g[p[0]][p[1]] != wall and p not in D: D[p] = D[(i, j)] + 1; Q.append(p)
        x = D[pos[b0]]
    elif f == "chain_sum": x = eval(re.search(r": (.*)=", q)[1])
    elif f == "products": x = eval(re.search(r": ([\d* ]+)\.", q)[1])
    elif f == "decimal_chain_sum": x = a if abs(eval(re.search(r": (.*)=", q)[1]) - float(a)) < 1e-6 else "wrong"
    elif f == "count_bits": x = bin(int(re.search(r"number (\d+)", q)[1])).count("1")
    elif f == "largest_island":
        L = {(i, j) for i, l in enumerate(l for l in q.split("\n") if re.fullmatch(r"[01]( [01])*", l)) for j, v in enumerate(l.split()) if v == "1"}; x = 0
        while L:
            st, k = [L.pop()], 0
            while st:
                i, j = st.pop(); k += 1
                for p in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if p in L: L.remove(p); st.append(p)
            x = max(x, k)
    elif f == "needle_haystack":
        w = re.search(r"\nWho (.*)\? Reply", q)[1]; hit = [t.split(" ")[0] for t in re.split(r"\. ?", q) if t.split(" ", 1)[-1] == w]
        x = a if a in hit else str(hit)
    elif f == "string_insertion":
        t = q.strip().split(" ")[-1].split("\n")[-1]; R4 = dict(re.findall(r"substring (\w{4}) in the string, insert the character (\w)", q)); i = 0; x = ""
        while i < len(t):
            if t[i:i + 4] in R4: x += t[i:i + 4] + R4[t[i:i + 4]]; i += 4
            else: x += t[i]; i += 1
    elif f == "time_intervals" and (m := re.search(r"at (\d\d):(\d\d) and ended at (\d\d):(\d\d)\.", q)):
        k = (int(m[3]) * 60 + int(m[4]) - int(m[1]) * 60 - int(m[2])) % 1440; x = f"{k // 60:02d}:{k % 60:02d}"
    elif f == "dice":
        D = {0: 1}; T = 1
        for s in map(int, re.findall(r"1d(\d+)", q.split("What are")[0])):
            T *= s; E = C()
            for v, w in D.items():
                for z in range(1, s + 1): E[v + z] += w
            D = E
        k = sum(w for v, w in D.items() if v >= int(re.search(r"rolling (\d+) or", q)[1])); g = math.gcd(k, T); x = f"{k // g}/{T // g}"
    elif f == "prime_factorization":
        k, P = int(re.search(r"factorization of (\d+)", q)[1]), []
        for p in range(2, k + 1):
            while k % p == 0: P.append(str(p)); k //= p
        x = " × ".join(P)
    elif f == "word_sorting":
        x = ", ".join(sorted(re.search(r"separated list: (.*)", q)[1].split(", "), reverse="in descending order (" in q))
    elif f == "word_sequence_reversal": x = ", ".join(re.search(r"list of words: (.*)", q)[1].split(", ")[::-1])
    elif f == "caesar_cipher":
        t = re.search(r"cipher text: (.*?)\. Provide", q)[1]
        x = a if a in ["".join(chr((ord(ch) - 65 - k) % 26 + 65) if ch.isalpha() else ch for ch in t) for k in range(1, 26)] else "wrong"
    elif f == "knights_knaves":
        N = re.search(r"inhabitants: (.*?)\.", q)[1].replace("and ", "").split(", "); good = re.search(r"\. (\w+?)s always tell the truth", q)[1].lower()
        bad_ = re.search(r"truth, and (\w+?)s always lie", q)[1].lower()
        def ev(e, w):
            e = e.strip()
            if m := re.fullmatch(r"if (.*) then (.*)", e, re.I): return not ev(m[1], w) or ev(m[2], w)
            for sep, fn in ((" if and only if ", lambda p, r: p == r), (" and ", lambda p, r: p and r), (" or ", lambda p, r: p or r)):
                if sep in e: p, r = e.split(sep, 1); return fn(ev(p, w), ev(r, w))
            m = re.fullmatch(r"(\w+) is (not )?an? (\w+)", e)
            if not m or m[3].lower() not in (good, bad_): raise ValueError(e)
            return (w[m[1]] == (m[3].lower() == good)) != bool(m[2])
        seg = q.split("inhabitants: ")[1].split(". ", 1)[1].split("So who is")[0].split('"')
        said = [m for m in (re.search("|".join(N), seg[0]) or re.search("|".join(N), seg[2]),) if m]
        S = [(said[0][0], seg[1]), (N[said[0][0] == N[0]], seg[3])] if said and len(seg) == 5 else []
        try:
            if S:
                W = [w for w in ({N[0]: i, N[1]: j} for i in (True, False) for j in (True, False)) if all(ev(st.rstrip(".,!?"), w) == w[who] for who, st in S)]
                A = {m[0]: m[1].lower() == good for m in re.findall(r"(\w+) is an? (\w+)", a)}
                x = a if W == [A] else str(W)
        except ValueError: pass
    if x is not None:
        n[f] += 1
        if str(x) != a and not (f == "coin_flip" and abs(x - float(a)) < 1e-4):
            bad[f] += 1
            if bad[f] < 3: print("MISMATCH", f, x, a, q[-160:])
print("checked", dict(n), "mismatches", dict(bad)); sys.exit(bool(bad))

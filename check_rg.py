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
    if x is not None:
        n[f] += 1
        if str(x) != a and not (f == "coin_flip" and abs(x - float(a)) < 1e-4):
            bad[f] += 1
            if bad[f] < 3: print("MISMATCH", f, x, a, q[-160:])
print("checked", dict(n), "mismatches", dict(bad)); sys.exit(bool(bad))

"""Eleven more puzzle types for the teacher to solve: ext/part_D.jsonl, solved by experiments/solve_part.py like parts A to C.

<python with reasoning-gym==0.1.25> make_part_d.py
All from Reasoning Gym (Apache-2.0). Their own answers are whole grids, word lists or one of many right paths, so each question asks for one
short part instead (a row, a number, a length). Every answer is worked out here from the question text alone, and used only if it is the only
possible one and fits the library's answer. Left out: manipulate_matrix (its text doesn't say which way a "horizontal mirror" goes)
and cryptarithm (almost every puzzle it makes has several solutions)."""
import glob, json, random, re
from collections import Counter, deque
from itertools import permutations, product
import make_more

OPT = {"mini_sudoku": {"min_empty": 6, "max_empty": 10}, "futoshiki": {"min_board_size": 4, "max_board_size": 4}, "survo": {"min_board_size": 4, "max_board_size": 4, "min_empty": 3, "max_empty": 4},
       "kakurasu": {"min_rows": 3, "max_rows": 4, "min_cols": 3, "max_cols": 4}, "rotate_matrix": {"min_n": 3, "max_n": 6, "max_rotations": 6}, "pool_matrix": {"min_rows": 4, "max_rows": 8, "min_cols": 4, "max_cols": 8, "min_pool_size": 2},
       "binary_matrix": {"min_n": 3, "max_n": 6}, "path_star": {"node_range": 1000}, "shortest_path": {"min_rows": 4, "max_rows": 6, "min_cols": 4, "max_cols": 6, "p_blocked": 0.3},
       "group_anagrams": {"max_anagram_groups": 6, "max_words_per_group": 4}, "quantum_lock": {"difficulty": 4}}
ORD = ["first", "second", "third", "fourth", "fifth", "sixth"]
SHOW = "Answer with just the numbers of that row, like this: [3, 1, 2]"
nums = lambda t: [[int(x) for x in l.split()] for l in t.strip().split("\n") if re.fullmatch(r"\s*-?\d+(\s+-?\d+)*\s*", l)]


def latin(n, given, ok):
    """All n x n grids with 1..n once in every row and column that keep the given cells and pass ok(rows so far). Stops at two."""
    out = []
    def go(R):
        if len(out) > 1: return
        if len(R) == n: out.append([list(r) for r in R]); return
        for p in permutations(range(1, n + 1)):
            if all(g in (0, v) for g, v in zip(given[len(R)], p)) and all(p[c] != r[c] for r in R for c in range(n)) and ok(R + [p]): go(R + [p])
    go([])
    return out


def row_question(q, grids, rng, what):
    if len(grids) != 1: return None
    i = rng.randrange(len(grids[0])); return f"{q}\n\nWhat is the {ORD[i]} row (from the top) of {what}? {SHOW}", json.dumps(grids[0][i]), "sequence", grids[0]


def make(f, q, rng):
    """New question, answer, answer type and the full solution, or None."""
    if f == "mini_sudoku":
        g = [[0 if x == "_" else int(x) for x in l.split()] for l in re.findall(r"^[_\d](?: [_\d]){3}$", q, re.M)]
        block = lambda R: len(R) % 2 or all(len({*R[-1][c:c + 2], *R[-2][c:c + 2]}) == 4 for c in (0, 2))
        return row_question(q.split("\nFormat your response")[0], latin(4, g, block), rng, "the solved puzzle")
    if f == "futoshiki":
        head, body = q.split("puzzle:\n\n"); body = body.split("\n\nEnsure")[0]; L = body.split("\n"); g, H, V = [], [], []
        for k, l in enumerate(L):
            l = l.ljust(13)
            if k % 2 == 0: g.append([0 if l[4 * c] == "_" else int(l[4 * c]) for c in range(4)]); H += [(k // 2, c, l[4 * c + 2]) for c in range(3) if l[4 * c + 2] in "<>"]
            else: V += [(k // 2, c, l[4 * c]) for c in range(4) if l[4 * c] in "∧∨"]
        def ok(R):
            r = len(R) - 1
            return all((R[r][c] < R[r][c + 1]) == (s == "<") for i, c, s in H if i == r) and all((R[i][c] < R[r][c]) == (s == "∧") for i, c, s in V if i == r - 1)
        return row_question(f"{head}puzzle:\n\n{body}\n\nEvery row and every column must contain each number from 1 to 4 exactly once. < and > compare neighbours in a row. "
                            "∧ means that the number above is smaller than the number below, and ∨ means that it is larger.", latin(4, g, ok), rng, "the solved puzzle")
    if f == "survo":
        g = nums(q); m = re.search(r"\[([\d, ]+)\]", q); pool = [int(x) for x in m[1].split(",")]; n = len(g) - 1; E = [(r, c) for r in range(n) for c in range(n) if g[r][c] == 0]; S = []
        for p in set(permutations(pool)):
            h = [r[:] for r in g]
            for (r, c), v in zip(E, p): h[r][c] = v
            if all(sum(h[r][:n]) == h[r][n] for r in range(n)) and all(sum(h[r][c] for r in range(n)) == h[n][c] for c in range(n)): S.append(h)
        if len(S) != 1 or len(E) != len(pool): return None
        q = re.sub(r"\s*Provide the completed matrix\.?|\s*Please provide the completed matrix[^\n]*", "", q).strip()
        return q + "\n\nWhich numbers go in the empty cells? List them row by row from the top, each row from left to right, like this: [3, 1, 2]", json.dumps([S[0][r][c] for r, c in E]), "sequence", S[0]
    if f == "kakurasu":
        rows, cols = [json.loads(x) for x in re.findall(r"\[[\d, ]+\]", q)[:2]]; C = len(cols); S = []
        for G in product(*[[b for b in product((0, 1), repeat=C) if sum(j + 1 for j in range(C) if b[j]) == t] for t in rows]):
            if all(sum(i + 1 for i in range(len(rows)) if G[i][c]) == cols[c] for c in range(C)): S.append([list(r) for r in G])
        if len(S) != 1: return None
        q = (f"In a Kakurasu puzzle with {len(rows)} rows and {C} columns, every cell gets a 1 or a 0. A 1 in the first, second, third, ... column adds 1, 2, 3, ... points to the total of its row. "
             f"A 1 in the first, second, third, ... row adds 1, 2, 3, ... points to the total of its column.\nRow totals from the top: {rows}\nColumn totals from the left: {cols}")
        return row_question(q, S, rng, "the solved grid")
    if f == "rotate_matrix":
        g = nums(q); d = int(re.search(r"by (\d+) degrees clockwise", q)[1]); h = g
        for _ in range(d // 90 % 4): h = [list(r) for r in zip(*h[::-1])]
        return row_question(q.split("Your output should")[0].strip() + "\n\nRotate" + q.split("\n\nRotate")[1], [h], rng, "the rotated matrix")
    if f == "pool_matrix":
        g = nums(q); m = re.search(r"Perform (max|average) pooling on the following matrix with a kernel size of (\d)", q); k = int(m[2])
        if len(g) % k or len(g[0]) % k: return None
        h = [[(lambda v: max(v) if m[1] == "max" else sum(v) / len(v))([g[r + i][c + j] for i in range(k) for j in range(k)]) for c in range(0, len(g[0]), k)] for r in range(0, len(g), k)]
        r, c = rng.randrange(len(h)), rng.randrange(len(h[0])); v = f"{h[r][c]:.2f}".rstrip("0").rstrip(".")
        q = q.split("Your output should")[0].strip() + "\n\nPerform" + q.split("\n\nPerform")[1]
        return f"{q}\n\nWhich number is in the {ORD[r]} row and {ORD[c]} column of the result? Round to 2 decimal places if needed.", v, "decimal", h
    if f == "binary_matrix":
        g = nums(q); Z = [(r, c) for r, l in enumerate(g) for c, x in enumerate(l) if x == 0]
        h = [[min(abs(r - a) + abs(c - b) for a, b in Z) for c in range(len(g))] for r in range(len(g))]
        return row_question(q.split("The output should")[0].strip() + "\n\nFind the distance" + q.split("\n\nFind the distance")[1], [h], rng, "the result")
    if f == "path_star":
        e, t = re.search(r"task:\n\|(.*)/(\d+ \d+) =", q).groups(); G = {}
        for x in e.split("|"): a, b = x.split(); G.setdefault(a, []).append(b); G.setdefault(b, []).append(a)
        s, t = t.split(); S = []
        def walk(p):
            if p[-1] == t: S.append(p); return
            for y in G.get(p[-1], []):
                if y not in p: walk(p + [y])
        walk([s])
        if len(S) != 1: return None
        q = "A network is given as a list of links. Each link joins two places, which are written as numbers.\nLinks: " + ", ".join("-".join(x.split()) for x in e.split("|"))
        return f"{q}\n\nFind the path from {s} to {t} that visits no place twice. List all places on it in order, with the first and the last, like this: [12, 7, 5]", "[" + ", ".join(S[0]) + "]", "sequence", S[0]
    if f == "shortest_path":
        g = [l.split() for l in q.split("\n") if re.fullmatch(r"[OX*#]( [OX*#])+", l.strip())]; at = {x: (r, c) for r, l in enumerate(g) for c, x in enumerate(l)}; D = {at["*"]: 0}; Q = deque(D)
        while Q:
            r, c = Q.popleft()
            for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= a < len(g) and 0 <= b < len(g[0]) and g[a][b] != "X" and (a, b) not in D: D[a, b] = D[r, c] + 1; Q.append((a, b))
        n = D.get(at["#"], -1)
        if n in (0, 1) or n < 0 and rng.random() < .7: return None
        grid = "\n".join(" ".join(l) for l in g)
        return (f"In the grid below, * is the start, # is the goal, O is an open cell and X is a blocked cell. You may move up, down, left or right, one cell at a time, and never into a blocked cell.\n\n{grid}\n\n"
                "What is the smallest number of moves from * to #? If the goal can't be reached, answer -1."), str(n), "integer", n
    if f == "group_anagrams":
        W = json.loads(re.search(r"\[[^\[\]]*\]\s*$", q)[0]); n = len({"".join(sorted(w)) for w in W})
        big = Counter("".join(sorted(w)) for w in W).most_common(1)[0][1]
        head = "Two words are anagrams if one can be made from the other by putting its letters in a different order. Sort the words below into groups, so that all words in a group are anagrams of each other.\n\n" + ", ".join(W) + "\n\n"
        return (head + "How many groups are there?", str(n), "integer", n) if rng.random() < .5 else (head + "How many words are in the largest group?", str(big), "integer", n)
    if f == "quantum_lock":
        start, target = int(re.search(r"Start: (-?\d+) \(red\)", q)[1]), int(re.search(r"Target: (-?\d+)", q)[1])
        B = re.findall(r"^([A-Z]): (Add|Subtract|Multiply) (\d+) \(when (any|red|green)\)", q, re.M); D = {(start, 0): 0}; Q = deque(D); n = None
        while Q and n is None and len(D) < 60000:
            v, s = Q.popleft()
            if v == target: n = D[v, s]; break
            for _, o, x, w in B:
                x = int(x); u = v if w != "any" and w != ("red", "green")[s] else v + x if o == "Add" else v - x if o == "Subtract" else v * x
                if (u, 1 - s) not in D and abs(u) < 100000: D[u, 1 - s] = D[v, s] + 1; Q.append((u, 1 - s))
        if not n or n > 6 or len(B) != len(re.findall(r"^[A-Z]: ", q, re.M)): return None
        q = "In front of you are some buttons, a light and a number. Every press switches the light between red and green, even if the button doesn't change the number. A button changes the number only if the light has the colour given for it before the press.\n\n" + q[q.index("Start:"):].strip()
        return q + "\n\nWhat is the smallest number of presses that reaches the target?", str(n), "integer", n


def agrees(f, full, e):
    """Does our solution fit the library's answer?"""
    a = e["answer"]
    if f in ("mini_sudoku", "survo", "kakurasu", "rotate_matrix", "binary_matrix"): return full == nums(a)
    if f == "futoshiki": return full == [[int(x) for x in re.findall(r"\d", l)] for l in a.split("\n")[::2]]
    if f == "pool_matrix": return all(abs(x - y) < .006 for r, s in zip(full, [[float(x) for x in l.split()] for l in a.split("\n")]) for x, y in zip(r, s))
    if f == "path_star": return full == a.split()
    if f == "shortest_path": return full == (-1 if a == "infeasible" else len(a.split()))
    if f == "group_anagrams": return full == len(json.loads(a))
    return full == len(a.split("→"))


if __name__ == "__main__":
    import reasoning_gym
    from evaluate import normalize_answer
    norm = lambda q: " ".join(q.split()); old = {norm(json.loads(l)["question"]) for p in glob.glob("ext/*.jsonl") + glob.glob("rg/*.jsonl") if "part_D" not in p for l in open(p)}
    N, rows, bad, tried = 400, [], Counter(), Counter()
    for f, opt in OPT.items():
        rng = random.Random(9); seen = set(); D = reasoning_gym.create_dataset(f, size=N * 30, seed=700001, **opt)
        for i in range(N * 30):
            if len(seen) == N: break
            e = D[i]; x = make(f, e["question"].strip(), rng); tried[f] += 1
            if x is None: continue
            q, a, kind, full = x
            if not agrees(f, full, e): bad[f] += 1; continue
            if norm(q) in seen or norm(q) in old: continue
            assert normalize_answer(a, kind); seen.add(norm(q))
            rows.append({"id": f"p-rv_{f}-{len(rows):05d}", "family": "rv_" + f, "difficulty": 0, "answer_type": kind, "question": q, "answer": a, "solution": ""})
        print(f, len(seen), "tried", tried[f], "didn't fit", bad[f], flush=True)
    random.Random(8).shuffle(rows); make_more.save("ext/part_D.jsonl", rows); print("part D", len(rows))

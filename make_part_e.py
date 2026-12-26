"""More puzzle types for the teacher to solve: ext/part_E.jsonl, solved by experiments/solve_part.py like parts A to D.

<python with reasoning-gym==0.1.25, pandas> make_part_e.py --synlogic <folder with easy.parquet and hard.parquet>
SynLogic (MIT) and Reasoning Gym (Apache-2.0). As in make_part_d.py, a question asks for one short part of a big answer. Every answer is worked
out here from the puzzle itself; a puzzle is used only if that part is certain (one solution) and fits the answer of the source."""
import argparse, ast, glob, json, math, random, re
from collections import Counter, deque
from itertools import combinations, permutations
import make_more
from make_part_d import ORD, SHOW, latin

ORD = ORD + ["seventh", "eighth", "ninth", "tenth"]
show = lambda g: "\n".join(" ".join(str(x) for x in r) for r in g)
FACTS = {"The capital of India is Mumbai.": 0, "The capital of France is Paris.": 1, "Penguins can fly.": 0, "The Earth rotates around the Sun.": 1, "Mount Everest is the tallest mountain on Earth.": 1,
         "Diamonds are made of carbon.": 1, "The capital of Nigeria is Abuja.": 1, "The capital of Japan is Tokyo.": 1,
         "The capital of Brazil is Rio de Janeiro.": 0, "The Great Wall of China was built in one year.": 0, "Spiders are insects.": 0, "The Sun revolves around the Earth.": 0, "Pi equals exactly 3.": 0,
         "Sound cannot travel through a vacuum.": 1, "Water boils at 100 degrees Celsius at sea level.": 1, "Gold is a liquid at room temperature.": 0, "Humans have three lungs.": 0, "Antarctica is the coldest continent.": 1,
         "Oxygen is necessary for human survival.": 1, "The human body has 150 bones.": 0, "The chemical symbol for gold is Au.": 1, "Mars is the closest planet to the Sun.": 0, "The Sahara Desert is in Australia.": 0,
         "Sharks are mammals.": 0, "The capital of USA is New York.": 0}
COMPARE = [("is greater than or equal to", ">="), ("is less than or equal to", "<="), ("is not equal to", "!="), ("is greater than", ">"), ("is less than", "<"), ("is equal to", "=="), ("equals", "=="), ("is not", "!=")]


def value(t):
    """Truth value of a boolean expression that uses only comparisons, and/or/not, True/False and the facts above; None for anything else."""
    for f, v in FACTS.items(): t = t.replace(f, str(bool(v)))
    for w, s in COMPARE: t = t.replace(w, s)
    if re.search(r"[A-Za-z]", re.sub(r"\b(True|False|and|or|not)\b", "", t)): return None
    def logic(n):
        if isinstance(n, ast.BoolOp): return all(map(logic, n.values)) and True
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not): return logic(n.operand)
        if isinstance(n, ast.Compare): return len(n.ops) == 1 and not any(isinstance(x, (ast.Compare, ast.BoolOp, ast.Constant)) and (not isinstance(x, ast.Constant) or isinstance(x.value, bool)) for x in ast.walk(n) if x is not n)
        return isinstance(n, ast.Constant) and isinstance(n.value, bool)
    try: e = ast.parse(t.strip(), mode="eval").body
    except SyntaxError: return None
    return bool(eval(compile(ast.Expression(e), "", "eval"), {"__builtins__": {}})) if logic(e) else None


def boolean_expressions(q, g, m, rng):
    O = re.findall(r"^([A-Z])\. (.+)$", q.split("Which options")[0], re.M); V = [value(t) for _, t in O]
    if len(O) < 3 or None in V or not any(V) or len(q) > 1500: return None
    a = [l for (l, _), v in zip(O, V) if v]
    if a != re.findall(r"[A-Z]", str(g["answer"])): return False
    return "Which of these statements are true?\n\n" + "\n".join(f"{l}. {t}" for l, t in O) + "\n\nList the letters of all true statements in alphabetical order, separated by commas.", ",".join(a), "sequence"


def minesweeper(q, g, m, rng):
    G = m["revealed_grid"]; R, C = len(G), len(G[0]); X = [(r, c) for r in range(R) for c in range(C) if G[r][c] == "X"]
    N = [(int(G[r][c]), [p for p in X if max(abs(p[0] - r), abs(p[1] - c)) == 1]) for r in range(R) for c in range(C) if G[r][c] != "X"]
    F = sorted({p for _, ps in N for p in ps})
    if R * C > 36 or not F or len(F) > 16: return None
    at = {p: i for i, p in enumerate(F)}; masks = [(n, sum(1 << at[p] for p in ps)) for n, ps in N]; sure, some = (1 << len(F)) - 1, 0
    for b in range(1 << len(F)):
        if all((b & k).bit_count() == n for n, k in masks): sure &= b; some = 1
    if not some: return False
    A = [p for p in F if sure >> at[p] & 1]
    if not set(map(tuple, m["current_mines"])) <= set(A): return False
    if not A: return None
    return (f"This is a Minesweeper grid. A number shows how many of the up to 8 cells around it contain a mine. X is a cell that is still covered.\n\n{show(G)}\n\n"
            "How many of the covered cells must contain a mine, whatever the other covered cells hold?"), str(len(A)), "integer"


def campsite(q, g, m, rng):
    G, rows, cols = m["grid"], m["row_constraints"], m["col_constraints"]; R, C = len(G), len(G[0]); T = [(r, c) for r in range(R) for c in range(C) if G[r][c] == "T"]; near = lambda r, c: sum(abs(r - a) + abs(c - b) == 1 for a, b in T)
    if not 2 <= len(T) <= 5 or R * C > 25: return None
    E = [(r, c) for r in range(R) for c in range(C) if G[r][c] == "X" and near(r, c) == 1 and rows[r] and cols[c]]
    S = [s for s in combinations(E, len(T)) if all(max(abs(a - c), abs(b - d)) > 1 for (a, b), (c, d) in combinations(s, 2)) and Counter(r for r, _ in s) == Counter({r: n for r, n in enumerate(rows) if n}) and Counter(c for _, c in s) == Counter({c: n for c, n in enumerate(cols) if n})]
    if len(S) != 1: return None
    if sorted(S[0]) != [(r, c) for r in range(R) for c in range(C) if m["solution"][r][c] == "C"]: return False
    r = rng.choice([r for r in range(R) if rows[r]])
    return (f"Put {len(T)} tents on the empty cells (X) of this campsite. T is a tree.\n\n{show(G)}\n\nRules: every tent has exactly one tree directly above, below, left or right of it. Tents don't touch each other, not even diagonally.\n"
            f"Tents per row, from the top: {rows}\nTents per column, from the left: {cols}\n\nIn which columns are the tents of the {ORD[r]} row? Count columns from the left, starting with 1, and answer like this: [1, 3]"), json.dumps(sorted(c + 1 for a, c in S[0] if a == r)), "sequence"


def numbrix(q, g, m, rng):
    G = m["grid"]; n = len(G)
    if n > 5: return None
    fix = {G[r][c]: (r, c) for r in range(n) for c in range(n) if G[r][c] != "X"}; taken = set(fix.values()); S, steps = [], [0]
    def go(p, k, path):
        steps[0] += 1
        if len(S) > 1 or steps[0] > 200000: return
        if k == n * n: S.append(dict(path)); return
        for v in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)):
            if min(v) >= 0 and max(v) < n and v not in path and (fix[k + 1] == v if k + 1 in fix else v not in taken): path[v] = k + 1; go(v, k + 1, path); del path[v]
    for s in [fix[1]] if 1 in fix else [(r, c) for r in range(n) for c in range(n) if (r, c) not in taken]: go(s, 1, {s: 1})
    if len(S) != 1 or steps[0] > 200000: return None
    H = [[S[0][r, c] for c in range(n)] for r in range(n)]
    if H != m["solution"]: return False
    r = rng.choice([r for r in range(n) if "X" in G[r]])
    return f"Fill this grid with the numbers from 1 to {n * n}, each used once, so that every two consecutive numbers are directly next to each other (left, right, above or below). X is an empty cell.\n\n{show(G)}\n\nWhat is the {ORD[r]} row (from the top) of the solved grid? {SHOW}", json.dumps(H[r]), "sequence"


def calcudoko(q, g, m, rng):
    n = m["grid_size"]
    if n > 4: return None
    Z = [([(int(c[1]) - 1, int(c[3]) - 1) for c in z["cells"]], z["target"], z["operator"]) for z in m["regions"]]
    def fits(v, t, o):
        if o in "+*": return (sum(v) if o == "+" else math.prod(v)) == t
        a, *b = sorted(v, reverse=True); return a - sum(b) == t if o == "-" else a == t * math.prod(b)
    if len([c for z in Z for c in z[0]]) != n * n or any(o not in "+*-÷" or len(o) != 1 for *_, o in Z): return None
    def ok(R):
        for cells, t, o in Z:
            if max(r for r, _ in cells) == len(R) - 1:
                v = [R[r][c] for r, c in cells]
                if len(set(v)) < len(v) or not fits(v, t, o): return False
        return True
    S = latin(n, [[0] * n] * n, ok)
    if len(S) != 1: return None
    if S[0] != [[int(x) for x in r.split()] for r in g["answer"].strip("[]").split(",")]: return False
    r = rng.randrange(n); word = {"+": "the sum is", "*": "the product is", "-": "the largest number minus all the others is", "÷": "the largest number divided by all the others is"}
    return (f"Fill a {n}x{n} grid with the numbers from 1 to {n}, so that no number comes twice in a row, a column or a region. (r,c) means row r from the top and column c from the left. The regions are:\n"
            + "\n".join("- " + " ".join(f"({a + 1},{b + 1})" for a, b in cells) + f": {word[o]} {t}" for cells, t, o in Z) + f"\n\nWhat is the {ORD[r]} row of the grid? {SHOW}"), json.dumps(S[0][r]), "sequence"


def custom_alphabet(q, g, m, rng):
    F = m["front_letters"].split(","); W = m["words"]; alpha = F + [chr(97 + i) for i in range(26) if chr(97 + i) not in F]
    if len(set(W)) != len(W) or not all(re.fullmatch("[a-z]+", w) for w in W) or len(W) > 7: return None
    a = sorted(W, key=lambda w: [alpha.index(x) for x in w], reverse=m["order"] == -1)
    if a == sorted(W, reverse=m["order"] == -1): return None
    if a != [w.strip() for w in str(g["answer"]).split(",")]: return False
    return f"In a changed alphabet, the letters {', '.join(F)} come first, in this order. All other letters follow in their usual order. Sort these words by the changed alphabet, from {'last to first' if m['order'] == -1 else 'first to last'}: {', '.join(W)}\n\nAnswer with the sorted words, separated by commas.", ",".join(a), "sequence"


def close_brackets(q, g, m, rng):
    s, P, st = m["question_sequence"], dict(zip("([{<", ")]}>")), []
    for x in s:
        if x in P: st.append(P[x])
        elif not st or st.pop() != x: return False
    if len(st) < 2 or len(s) > 40: return None
    a = "".join(st[::-1])
    if s + a != str(g["answer"]).strip(): return False
    return f"In this sequence of brackets, some brackets at the end are missing:\n\n{s}\n\nWhich closing brackets must be added at the end, so that every bracket is closed in the right order? Answer with only the missing brackets.", a, "sequence"


def n_queens(q, e, rng):
    G = e["metadata"]["puzzle"]; n = len(G); L = [l.split() for l in q.split("\n") if re.fullmatch(r"[_Q]( [_Q])+", l.strip())]; fix = {r: l.index("Q") for r, l in enumerate(L) if "Q" in l}; S = []
    assert L == G
    for p in permutations(range(n)):
        if all(p[r] == c for r, c in fix.items()) and len({p[r] + r for r in range(n)}) == n == len({p[r] - r for r in range(n)}): S.append(p)
    if len(S) != 1 or len(fix) == n: return None
    if [["Q" if c == S[0][r] else "_" for c in range(n)] for r in range(n)] != [l.split() for l in e["answer"].split("\n")]: return False
    free = [r for r in range(n) if r not in fix]
    return f"Queens attack along rows, columns and diagonals. Put {len(free)} more queens on this {n}x{n} board, so that no two queens attack each other. Q is a queen and _ is an empty cell.\n\n{show(G)}\n\nIn which columns do the new queens stand? Go through the new queens from the top row down, count columns from the left starting with 1, and answer like this: [3, 1]", json.dumps([S[0][r] + 1 for r in free]), "sequence"


def game_of_life(q, e, rng):
    G = json.loads(q[q.rindex("[["):q.rindex("]]") + 2]); R, C = len(G), len(G[0])
    if "after 1 steps" not in q: return None
    near = lambda r, c: sum(G[(r + a) % R][(c + b) % C] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b); H = [[int(near(r, c) == 3 or G[r][c] and near(r, c) == 2) for c in range(C)] for r in range(R)]
    if H != json.loads(e["answer"]): return False
    full = [r for r in range(R) if sum(H[r])]
    if not full: return None
    r = rng.choice(full)
    return ("In the Game of Life, every cell looks at the 8 cells around it. A live cell (1) stays alive if 2 or 3 of them are alive. A dead cell (0) comes alive if exactly 3 of them are alive. All other cells are dead in the next step. "
            f"The board wraps around: the top row touches the bottom row, and the left column touches the right column.\n\n{show(G)}\n\nWhat is the {ORD[r]} row (from the top) after one step? {SHOW}"), json.dumps(H[r]), "sequence"


def polynomial_multiplication(q, e, rng):
    t = e["metadata"]["polynomial_expr"]; v = set(re.findall("[a-z]", t + e["answer"]))
    if len(v) != 1 or not re.fullmatch(r"[a-z\d+\-*() ]+", t): return None
    v = v.pop(); f = lambda s, x: eval(s, {"__builtins__": {}}, {v: x})
    c = {}
    for s, k, x, p in re.findall(r"([+-]?)\s*(\d*)\*?([a-z]?)(?:\*\*(\d+))?", e["answer"]):
        if k or x: c[int(p or 1) if x else 0] = int(s + (k or "1"))
    if any(f(t, x) != sum(k * x ** p for p, k in c.items()) for x in range(-9, 10)): return False
    P = [p for p in c if p]
    if len(c) < 3: return None
    p = rng.choice(P); w = lambda s: s.replace("**", "^").replace("*", "")
    return f"Multiply out and collect equal powers of {v}:\n\n{w(t)}\n\nWhat is the coefficient of {v if p == 1 else f'{v}^{p}'}?", str(c[p]), "integer"


def jugs(q, e, rng):
    J = [int(x) for x in re.findall(r"[A-Z]:(\d+)", q)]; t = int(re.search(r"target is: (\d+)", q)[1]); s = (0,) * len(J); D = {s: 0}; Q = deque(D); n = None
    if len(set(J)) != len(J): return None
    while Q:
        s = Q.popleft()
        if t in s: n = D[s]; break
        for i in range(len(J)):
            new = [s[:i] + (v,) + s[i + 1:] for v in (0, J[i])]
            for k in range(len(J)):
                if k != i: x = min(s[i], J[k] - s[k]); u = list(s); u[i] -= x; u[k] += x; new.append(tuple(u))
            for u in new:
                if u not in D: D[u] = D[s] + 1; Q.append(u)
    if n is None or n > len(json.loads(e["answer"])): return False
    if not 2 <= n <= 7: return None
    return (f"You have {len(J)} empty jugs. They hold {', '.join(str(x) for x in J[:-1])} and {J[-1]} litres. In one move you can fill a jug completely, empty a jug, or pour from one jug into another until the first is empty or the second is full.\n\n"
            f"What is the smallest number of moves after which one jug holds exactly {t} litres?"), str(n), "integer"


SYN = {"boolean_expressions": boolean_expressions, "minesweeper": minesweeper, "campsite": campsite, "numbrix": numbrix, "calcudoko": calcudoko, "word_sorting": custom_alphabet, "dyck_language": close_brackets}
RG = {"jugs": (jugs, {"num_jugs": 3, "difficulty": 4}), "n_queens": (n_queens, {"n": 8, "min_remove": 2, "max_remove": 5}), "game_of_life": (game_of_life, {"grid_size_x": 6, "grid_size_y": 6, "filled_cells_weights": 0.35}),
      "polynomial_multiplication": (polynomial_multiplication, {"max_terms": 3, "max_value": 12, "max_degree": 2, "min_polynomials": 2, "max_polynomials": 2, "variables": ("x",)})}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--synlogic", required=True); ap.add_argument("--n", type=int, default=400); a = ap.parse_args()
    import pandas as pd, reasoning_gym
    from evaluate import normalize_answer
    norm = lambda q: " ".join(q.split()); old = {norm(json.loads(l)["question"]) for p in glob.glob("ext/*.jsonl") + glob.glob("rg/*.jsonl") if "part_E" not in p for l in open(p)}; rows = []
    D = pd.concat([pd.read_parquet(f"{a.synlogic}/{f}.parquet") for f in ("easy", "hard")])
    def source(f):
        if f in SYN:
            for r in D[D.data_source == f].itertuples():
                g = json.loads(r.extra_info["game_data_str"]); q = r.prompt[-1]["content"].split("<answer> answer here</answer>.")[-1].strip()
                if f != "boolean_expressions" or not re.search("[\u3000-\u9fff]", q): yield lambda rng: SYN[f](q, g, g.get("metadata") or {}, rng)
        else:
            for e in reasoning_gym.create_dataset(f, size=a.n * 20, seed=700001, **RG[f][1]): yield lambda rng: RG[f][0](e["question"].strip(), e, rng)
    for f in [*SYN, *RG]:
        name = getattr(SYN.get(f), "__name__", f); rng = random.Random(9); seen, c = set(), Counter()
        for go in source(f):
            if len(seen) == a.n: break
            x = go(rng); c["wrong" if x is False else "unused" if x is None else "good"] += 1
            if not x or norm(x[0]) in seen or norm(x[0]) in old: continue
            assert normalize_answer(x[1], x[2]); seen.add(norm(x[0]))
            rows.append({"id": f"p-rv_{name}-{len(rows):05d}", "family": "rv_" + name, "difficulty": 0, "answer_type": x[2], "question": x[0], "answer": x[1], "solution": ""})
        print(name, len(seen), dict(c), flush=True)
    random.Random(8).shuffle(rows); make_more.save("ext/part_E.jsonl", rows); print("part E", len(rows))

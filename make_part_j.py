"""Fifty-six more types for the teacher to solve: ext/part_J.jsonl, solved by experiments/solve_part.py like the other parts, most useful types first.

<python with pandas> make_part_j.py --pile <train-00000.parquet of reasoning-core/procedural-pile> --beam <folder with beam_<domain>.parquet of MarshootLab/beam-verified-reasoning-traces>
26 types from Procedural Pile (CC-BY-4.0) and 30 from Beam Verified Reasoning v7 (Apache-2.0). Both sources compute their answers with programs. Where solve() can
read a question, the answer is worked out again here, and a puzzle that differs is not used."""
import argparse, glob, json, random, re
from collections import Counter
from fractions import Fraction as Fr
from itertools import product
import make_more
from make_part_hi import KIND

PILE = """dynamic_programming graph_pathfinding game_forced_win planar_geometry_relations qualitative_causal_reasoning combinatorics_formula sequential_induction set_missing_element set_expression
arithmetics table_statistics analogical_case_matching table_qa table_equivalence rewrite_system finite_automaton_execution shift_reduce_parsing regex_reasoning attribute_grammar unification_entailment
function_manipulation constrained_continuation syntax_error_detection regex_following controlled_code_execution code_runnability""".split()
BEAM = """constraint_puzzles algebra project_schedule route_planning encoding_chain business_calendar account_simulation unit_conversion inventory_simulation meeting_multihop sensor_cleaning record_dedup shipping_rates
leave_accrual tax_brackets invoice_audit ledger_error bank_reconciliation capital_budgeting sla_credits fsm_simulation dependency_resolution timezone_dst lab_preparation semver_ranges cron_schedule code_tracing
bug_localization unix_permissions firewall_rules""".split()
KINDS = {**KIND, "dec4": "word", "sig4": "word", "time": "word", "list": "sequence"}
num = lambda s: Fr(s.replace(",", ""))


def costs(E, s):
    D = {s: 0}
    for _ in range(len(E)):
        for a, b, w in E:
            if a in D and D[a] + w < D.get(b, 10 ** 9): D[b] = D[a] + w
    return D


def solve(f, q):
    """Our own answer as text, or None if this kind of question isn't read here."""
    if f == "algebra":
        m = re.findall(r"\((-?\d+)\)x \+ \((-?\d+)\)y = (-?\d+)", q); w = re.search(r"exact value of ([xy])\?", q)
        if len(m) != 2 or not w or ")z" in q: return None
        (a, b, e), (c, d, g) = [map(int, r) for r in m]; D = a * d - b * c
        return str(Fr(e * d - b * g, D) if w[1] == "x" else Fr(a * g - e * c, D))
    if f == "project_schedule":
        T = re.findall(r"^\| (\w+) \| (\d+) \| ([^|]+) \|$", q, re.M); E = {}
        if "What is the minimum project duration in days?" not in q: return None
        while len(E) < len(T):
            for n, d, p in T:
                p = [] if p.strip() == "-" else p.split(", ")
                if n not in E and all(x in E for x in p): E[n] = int(d) + max([E[x] for x in p], default=0)
        return str(max(E.values()))
    if f == "route_planning":
        m = re.search(r"What is the minimum total cost to drive from (\w+) to (\w+)", q)
        if not m or re.search(r"clos|toll|one-way", q, re.I): return None
        E = [(a, b, int(w)) for a, b, w in re.findall(r"^\| (\w+) \| (\w+) \| (\d+) \|$", q, re.M)]; return str(costs(E + [(b, a, w) for a, b, w in E], m[1]).get(m[2], "NONE"))
    if f == "capital_budgeting":
        if "What is the net present value (NPV)?" not in q: return None
        r = num(re.search(r"discount rate ([\d.]+)%", q)[1]) / 100; v = sum(num(c) / (1 + r) ** int(y) for y, c in re.findall(r"^\| (\d+) \| (-?[\d,]+) \|$", q, re.M)); n = abs(v) * 100; n = int(n + Fr(1, 2)); return f"{'-' if v < 0 and n else ''}{n // 100}.{n % 100:02d}"
    if f == "set_missing_element":
        m = re.fullmatch(r"Answer with the missing elements in the ordered span of \[([\d, ]+)\] as a Python set\.?", q)
        if not m: return None
        v = {int(x) for x in m[1].split(",")}; w = sorted(set(range(min(v), max(v) + 1)) - v); return "{" + ", ".join(map(str, w)) + "}" if w else "set()"
    if f == "finite_automaton_execution":
        if "Compute the number of accepting states that are active" not in q: return None
        T = {(s, x): set(re.findall(r"\d+", y)) for s, l in re.findall(r"^state (\d+): (.+)$", q, re.M) for x, y in re.findall(r"on (\w) -> \{([^}]*)\}", l)}; S = {re.search(r"start state (\d+)", q)[1]}
        for x in re.search(r"input word is '(\w*)'", q)[1]: S = set().union(*[T.get((s, x), set()) for s in S])
        return str(len(S & set(re.findall(r"\d+", re.search(r"accepting states \{([^}]*)\}", q)[1]))))
    if f == "dynamic_programming":
        if "Find the maximum-score sequence; ties are lexicographic" not in q or "start + emissions + transitions" not in q: return None
        N = re.search(r"^States: (.+)$", q, re.M)[1].split(); O = [int(x) for x in re.search(r"^Observations: (.+)$", q, re.M)[1].split()]; st = {a: int(b) for a, b in re.findall(r"(\w)=(-?\d+)", re.search(r"^Start: (.+)$", q, re.M)[1])}
        t, e = [{a: [int(x) for x in b.split()] for a, b in re.findall(r"^(\w): (-?\d[-\d ]*)$", p, re.M)} for p in q.split("Transitions")[1].split("Emissions")]
        if len(N) ** len(O) > 70000: return None
        sc = lambda s: st[s[0]] + sum(e[a][o] for a, o in zip(s, O)) + sum(t[a][N.index(b)] for a, b in zip(s, s[1:])); return " ".join(min(product(sorted(N), repeat=len(O)), key=lambda s: (-sc(s), s)))
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pile", required=True); ap.add_argument("--beam", required=True); ap.add_argument("--n", type=int, default=80); a = ap.parse_args()
    import pandas as pd
    from evaluate import normalize_answer
    P = pd.read_parquet(a.pile); P = P[(P.level <= 1) & (P.prompt.str.len() < 1600) & (P.answer.str.len() < 60)].sample(frac=1, random_state=4)
    B = pd.concat([pd.read_parquet(p, columns=["id", "family", "difficulty", "prompt_style", "prompt", "answer", "answer_type"]) for p in glob.glob(a.beam + "/beam_*.parquet")])
    B = B[B.prompt_style.isin(["plain", "scenario"]) & B.answer_type.isin(list(KINDS)) & (B.prompt.str.len() < 1900)].sort_values(["difficulty", "id"]); out, seen, tot = [], set(), Counter()
    for f in [x for y in zip(BEAM, PILE) for x in y] + BEAM[len(PILE):]:
        c, k, per, pile = Counter(), 0, Counter(), f in PILE; d = P[P.task == f] if pile else B[B.family == f]; most = a.n // max(1, d.answer.nunique()) + 1 if d.answer.nunique() <= 5 else a.n // 4
        for r in d.itertuples():
            if k == a.n: break
            q, t = r.prompt.strip(), r.answer.strip()
            if "\n" in t or per[t] >= most: continue
            if not pile:
                m = re.search(r"\s*(?:Answer the task above using only the information given\. )?Put your final answer on the last line as `Final answer: <answer>`, where <answer> is (.+)$", q, re.S)
                if not m: continue
                q = q[:m.start()].strip()
            try: s = solve(f, q)
            except (TypeError, AttributeError, KeyError, IndexError, ValueError): s = None
            if s is not None: c["same" if s == t else "different"] += 1
            if s not in (None, t) or q in seen: continue
            if not pile: q += "\n\nThe answer is " + re.sub(r"\s*\(digits only[^)]*\)|\s*\(no currency[^)]*\)", "", m[1].strip())
            kind = ("integer" if re.fullmatch(r"-?\d+", t) and f not in ("regex_following", "constrained_continuation") else "sequence" if re.search(r"[\[({^*+]|, ", t) else "word") if pile else KINDS[r.answer_type]
            if not normalize_answer(t, kind) or " ".join(q.split()) in seen: continue
            seen.add(" ".join(q.split())); k += 1; per[t] += 1; out.append((k, {"id": f"p-rv_{f}-{k:05d}", "family": "rv_" + f, "difficulty": 0, "answer_type": kind, "question": q, "answer": t, "solution": ""}))
        tot.update(c); print(f, k, dict(c), flush=True)
    rank = {f: i for i, f in enumerate(["rv_" + x for x in PILE[:12] + BEAM[:12] + PILE[12:20] + BEAM[12:22] + PILE[20:] + BEAM[22:]])}
    G = [[], [], []]; [G[0 if rank[r["family"]] < 24 else 1 if rank[r["family"]] < 42 else 2].append(r) for _, r in out]; [random.Random(8).shuffle(g) for g in G]; R = G[0] + G[1] + G[2]
    assert len({r["id"] for r in R}) == len({r["question"] for r in R}) == len(R)
    make_more.save("ext/part_J.jsonl", R); print("part J", len(R), "types", len({r["family"] for r in R}), "worked out again", dict(tot))

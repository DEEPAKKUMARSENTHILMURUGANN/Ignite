"""Self-check: the same model learns to say whether a proposed solution is right, and its yes/no weighs that solution's vote.

rows(pool, generations): training rows from puzzles with a known answer and a model's own tries (hard_pool.py): right and wrong solutions in equal numbers.
question(q, solution): the text of the check; solve.py --check sends it to the model and reads how likely "yes" is. No other code looks at the puzzle."""
import random
from collections import defaultdict

ASK = "Check the proposed solution step by step in your head. Is its final answer right? Reply with one word, yes or no."


def question(q, solution):
    return f"{q}\n\nProposed solution:\n{solution.strip()}\n\n{ASK}"


def rows(pool, generations, most=8000, seed=0):
    from self_data import normalize_answer as N
    from solve import extract_answer
    P, tries, rng = {r["id"]: r for r in pool}, defaultdict(dict), random.Random(seed)
    for g in generations:
        r = P.get(g["id"])
        if r is None or not extract_answer(g["text"]) or g["n_tokens"] >= 1000: continue
        tries[r["id"]][g["text"].strip()] = N(extract_answer(g["text"]), r["answer_type"]) == N(r["answer"], r["answer_type"])
    no = [(i, t) for i, x in tries.items() for t, ok in x.items() if not ok]; both = {i for i, t in no}
    yes = [(i, t) for i, x in tries.items() for t, ok in x.items() if ok]; rng.shuffle(no); rng.shuffle(yes)
    fam = defaultdict(list)          # as many right as wrong ones per type and difficulty, first from the same puzzles, so the type alone says nothing
    for i, t in sorted(yes, key=lambda z: z[0] not in both): fam[P[i]["family"], P[i]["difficulty"]].append((i, t))
    out = []
    for i, t in no:
        f = fam[P[i]["family"], P[i]["difficulty"]]
        if f and len(out) + 2 <= most:
            j, s = f.pop(0); out += [(i, t, "no"), (j, s, "yes")]
    rng.shuffle(out)
    return [{"id": f"check-{n}-{i}", "family": "check", "difficulty": P[i]["difficulty"], "answer_type": "word", "question": question(P[i]["question"], t), "answer": a, "solution": a} for n, (i, t, a) in enumerate(out)]

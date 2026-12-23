"""Puzzles from Reasoning Gym 0.1.25 (Apache-2.0, github.com/open-thought/reasoning-gym), converted to the kit's row format.

pip install reasoning-gym==0.1.25 && python make_rg.py        writes rg/pool.jsonl and rg/bench.jsonl (both are in the repository)
It gives questions and answers without worked solutions, so they are only used through self_data.py. gsm_symbolic is left out because
its templates come from another dataset with its own licence, True/False sets because a lucky guess would pass the filter, and number_sequence and calendar_arithmetic because they overlap the kit."""
import json, os, re, sys
import reasoning_gym as rg
from evaluate import normalize_answer
from puzzlegen.core import HINT

TYPES = {  # dataset: (answer type, options)
    "aiw": ("integer", {}), "basic_arithmetic": ("integer", {"min_terms": 3, "max_terms": 5, "max_digits": 2}), "coin_flip": ("decimal", {"max_trials": 7}),
    "color_cube_rotation": ("word", {}), "gcd": ("integer", {}), "lcm": ("integer", {}), "leg_counting": ("integer", {"max_animals": 6}),
    "letter_counting": ("integer", {}), "self_reference": ("integer", {}), "simple_equations": ("integer", {}), "simple_geometry": ("integer", {}),
    "syllogism": ("word", {}), "zebra_puzzles": ("name", {}), "maze": ("integer", {"max_grid_size": 7, "max_dist": 8}),
    "binary_alternation": ("integer", {}), "base_conversion": ("sequence", {"max_value": 400}), "spell_backward": ("word", {}),
    "string_manipulation": ("word", {}),
    "count_primes": ("integer", {"max_n": 120}), "rotten_oranges": ("integer", {"min_n": 4, "max_n": 6}),
}


def syllogism(q):
    """Reasoning Gym 0.1.25 labels some invalid syllogisms 'Yes' (e.g. All A are B, some B are not C, so some A are not C), so the
    answer is worked out again: true in every small world where the premises hold and each class has a member. None if unparsed."""
    S = re.findall(r"(?:^\d\. )?(All|No|Some) (\w+) are (not )?(\w+)", q, re.M)
    names = sorted({x for s in S for x in (s[1], s[3])})
    if len(S) != 3 or len(names) != 3: return None
    kinds = [set(n for i, n in enumerate(names) if k >> i & 1) for k in range(8)]
    def holds(s, w):
        a, b = [k for k in w if s[1] in k], s[3]
        if s[0] == "All": return all(b in k for k in a)
        if s[0] == "No": return all(b not in k for k in a)
        return any((b in k) != bool(s[2]) for k in a)
    for m in range(1, 256):
        w = [kinds[i] for i in range(8) if m >> i & 1]
        if all(any(n in k for k in w) for n in names) and holds(S[0], w) and holds(S[1], w) and not holds(S[2], w): return "No"
    return "Yes"


def rows(name, n, seed):
    t, opt = TYPES[name]
    out, seen = [], set()
    d = rg.create_dataset(name, size=3 * n, seed=seed, **opt)
    for i in range(3 * n):
        e = d[i]
        a, q = str(e["answer"]).strip(), e["question"].strip()
        if name == "syllogism":
            a = syllogism(q) or ""
        if q in seen or not re.fullmatch(r"[\w.\-]{1,24}", a) or normalize_answer(a, t) == "" or len(q) > 2500 or (name == "maze" and q.count("`") != 6): continue
        seen.add(q)
        out.append({"id": f"rg{seed}-{name}-{len(out):04d}", "family": "rg_" + name, "difficulty": 0, "answer_type": t,
                    "question": f"{q}\n{HINT[t]}", "answer": a, "solution": ""})
        if len(out) == n: break
    return out


if __name__ == "__main__":
    os.makedirs("rg", exist_ok=True)
    pool = [r for n in TYPES for r in rows(n, 260, 11)]
    qs = {r["question"] for r in pool}
    bench = [r for n in TYPES for r in rows(n, 60, 977) if r["question"] not in qs]
    for p, x in (("pool", pool), ("bench", bench)):
        with open(f"rg/{p}.jsonl", "w") as f:
            for r in x: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(p, len(x))

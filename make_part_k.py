"""ext/part_K.jsonl: puzzles that a team member's run lost, then the second part of ext/part_J.jsonl (its first 7,000 puzzles are run as part J).

python make_part_k.py <solved_part zips>     a batch is lost when its _in file has no solutions file next to it"""
import json, sys, zipfile
import make_more
lost = []
for p in sys.argv[1:]:
    z = zipfile.ZipFile(p); N = set(z.namelist())
    for n in sorted(N):
        if n.endswith("_in.jsonl") and n.replace("_in.jsonl", ".jsonl") not in N: x = [json.loads(l) for l in z.read(n).decode().split("\n") if l]; print(n, len(x)); lost += x
R = lost + [json.loads(l) for l in open("ext/part_J.jsonl")][7000:]
assert len({r["id"] for r in R}) == len(R); make_more.save("ext/part_K.jsonl", R); print("part K", len(R))

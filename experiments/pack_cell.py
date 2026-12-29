"""python experiments/pack_cell.py <cell.py> <out.txt>: the same cell as one packed text without indentation, so that copying it from a page can't break it. It checks itself before it runs."""
import base64, hashlib, os, sys, zlib
b = open(sys.argv[1], "rb").read(); t = base64.b64encode(zlib.compress(b, 9)).decode(); compile(b, "cell", "exec")
open(sys.argv[2], "w").write(f'''# {os.path.basename(sys.argv[1])[:-3]}, packed so that copying can't break it. The readable code is experiments/{os.path.basename(sys.argv[1])} and is printed below.
import base64, hashlib, zlib
PACKED = """{chr(10).join(t[i:i + 150] for i in range(0, len(t), 150))}"""
CELL = zlib.decompress(base64.b64decode(PACKED)).decode()
assert hashlib.sha256(CELL.encode()).hexdigest()[:12] == "{hashlib.sha256(b).hexdigest()[:12]}", "the text was not copied completely"
print(CELL, flush=True)
exec(CELL)
''')

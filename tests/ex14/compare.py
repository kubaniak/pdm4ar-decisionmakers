"""Compare plan_only json result files side by side: python tests/ex14/compare.py a.json b.json ..."""
import json
import sys
from pathlib import Path

files = [Path(f) for f in sys.argv[1:]]
data = [json.loads(f.read_text()) for f in files]
names = sorted(set().union(*[d.keys() for d in data]))
print(f"{'config':<22}" + "".join(f"{f.stem[:14]:>16}" for f in files))
tot = [0.0] * len(files)
for n in names:
    row = []
    for i, d in enumerate(data):
        s, ok, t = d.get(n, (float("nan"), False, 0))
        s = s if s == s and s is not None else float("nan")
        tot[i] += s
        row.append(f"{s:9.1f}{'' if ok else '!'}{t:5.1f}s")
    print(f"{n:<22}" + "".join(f"{r:>16}" for r in row))
print(f"{'mean':<22}" + "".join(f"{t / len(names):>16.2f}" for t in tot))

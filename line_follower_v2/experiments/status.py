"""Table of all runs, grouped over seeds. Add -v to list every run."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("-v", "--verbose", action="store_true", help="list every run")
args = ap.parse_args()

groups = defaultdict(list)
for folder in sorted(p for p in (Path(__file__).parent / "runs").iterdir() if p.is_dir()):
    log = folder / "log.jsonl"
    if not log.exists() or not log.read_text().strip():
        continue
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    done = (folder / "final.json").exists()
    best = max(rows, key=lambda r: (r["success"], r["score"]))
    first = next((r["step"] for r in rows if r["success"] >= 0.95), None)
    rec = dict(done=done, final=rows[-1]["success"], fscore=rows[-1]["score"],
               best=best["success"], bscore=best["score"], first=first,
               step=rows[-1]["step"], sec=rows[-1]["sec"])
    groups[re.sub(r"_s\d+$", "", folder.name)].append(rec)
    if args.verbose:
        print(folder.name, rec)

print(f"{'group':30} {'seeds':>5} {'done':>4} {'final succ':>16} {'score':>6} {'best':>5} "
      f"{'seeds>=95%':>10} {'steps to 95%':>12} {'min':>5}")
for name, g in groups.items():
    f = [r["final"] for r in g]
    firsts = [r["first"] for r in g if r["first"]]
    print(f"{name:30} {len(g):5} {sum(r['done'] for r in g):4} "
          f"{np.mean(f):6.2f} [{min(f):.2f}-{max(f):.2f}] "
          f"{np.mean([r['fscore'] for r in g]):6.0f} {np.mean([r['best'] for r in g]):5.2f} "
          f"{len(firsts):10} {int(np.median(firsts)) if firsts else '-':>12} "
          f"{np.mean([r['sec'] for r in g]) / 60:5.1f}")

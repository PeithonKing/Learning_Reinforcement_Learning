"""Markdown table of every run group (settings from config.json, results from final.json / log.jsonl)."""
import json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
runs = Path(__file__).resolve().parent.parent / "runs"
G = defaultdict(list)
for f in sorted(runs.glob("*/config.json")):
    G[re.sub(r"_s\d+$", "", f.parent.name)].append(f.parent)
TR = {"square_orig": "sharp", "square": "split", "rounded_square": "split rounded"}
print("| Group | Car | Actor sees | Algo | Memory | Track | Steps | Seeds done | Final success, mean [min-max] | Coins / 200 steps | Seeds reaching 95% |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for g, ds in G.items():
    cfg = json.loads((ds[0] / "config.json").read_text())
    if cfg.get("carried"):
        cfg = {"algo": "sac", "rows": 4, "cols": 3, "memory_mode": cfg["cell"], "layers": 2, **cfg}
    done = [d for d in ds if (d / "final.json").exists()]
    mm = cfg["memory_mode"]
    mem = {"none": "none", "fade": f"fading {cfg.get('decay')}", "multifade": f"two fading ({cfg.get('decays', '-')})",
           "stack": f"last {cfg.get('k')} frames", "rnn": f"RNN window {cfg.get('k')}", "gru": f"GRU window {cfg.get('k')}"}.get(mm, mm)
    if cfg.get("carried"): mem = f"{mm.upper()} carried state (train_rnn.py)"
    if cfg.get("act_memory"): mem += " + own wheel speeds"
    if cfg.get("dir_input"): mem += " + direction flag"
    if cfg.get("actor_reg"): mem += f" (actor penalty {cfg['actor_reg']})"
    sens = cfg.get("actor_sensors", "all")
    sens = {"all": "all", "front": "front row"}.get(sens, "sensors " + sens)
    if cfg.get("critic_sensors") == "actor": sens += " (critic same)"
    car = f"{cfg['rows']}x{cfg['cols']}" + ("" if cfg.get("hidden", 64) == 64 and cfg.get("layers", 2) == 2 else f", net {cfg['layers']}x{cfg['hidden']}")
    if not done:
        res, sc, r95 = "not finished", "", ""
    else:
        fs = [json.loads((d / "final.json").read_text())["final"] for d in done]
        v = [x["success"] * 100 for x in fs]
        res = f"{np.mean(v):.0f}% [{min(v):.0f}-{max(v):.0f}]"
        sc = f"{np.mean([x['score'] for x in fs]):.0f}"
        r95 = sum(any(json.loads(l)["success"] >= 0.95 for l in (d / "log.jsonl").read_text().splitlines()) for d in done)
    print(f"| {g} | {car} | {sens} | {cfg['algo'].upper()} | {mem} | {TR.get(cfg['track'], cfg['track'])} | {cfg['steps'] // 1000}k | {len(done)}/{len(ds)} | {res} | {sc} | {r95} |")

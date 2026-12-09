"""Re-run the experiments from the video, small and named.

    python reproduce.py list                  what is available, and the numbers I got
    python reproduce.py quick                 a couple of minutes, to check that your setup works
    python reproduce.py memory --seeds 3      one experiment, three seeds
    python reproduce.py memory --dry-run      only print the train.py commands

Runs are named my_<experiment>_<setup>_s<seed> and go to runs/.
`python status.py` shows every run grouped over seeds. Finished runs are skipped, so you can stop and restart.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import json

here = Path(__file__).resolve().parent

SHARP = "--track square_orig"          # the sharp 90 degree square
SPLIT = "--track square"               # the same square, half black road and half white road
LADDER = "--algo sac --memory-mode multifade --decays 0.5,0.8 --rows 5 --cols 3 --critic-sensors grid " + SHARP + " --steps 800000"

# experiment -> what it asks, and the runs: setup name -> (train.py options, my result as (mean final success, seeds, minutes per run) or None)
EXPERIMENTS = {
    "quick": dict(
        about="Smoke test: one short SAC run with a fading memory (20k steps). The number means little, it only checks that everything runs.",
        runs={"sac_fade": ("--algo sac --memory-mode fade --decay 0.5 " + SHARP + " --steps 20000 --evals 3", None)}),
    "algorithms": dict(
        about="Does free control of the wheels fix the sharp corner? DDPG, TD3 and SAC, all without memory.",
        runs={"ddpg": ("--algo ddpg --memory-mode none " + SHARP + " --steps 400000", (0.45, 1, 17)),
              "td3": ("--algo td3 --memory-mode none " + SHARP + " --steps 400000", (0.43, 3, 10)),
              "sac": ("--algo sac --memory-mode none " + SHARP + " --steps 400000", (0.55, 5, 22))}),
    "memory": dict(
        about="Sharp square, SAC: no memory, a fading memory (new = now + 0.5 * old), and the last 8 sensor pictures.",
        runs={"none": ("--algo sac --memory-mode none " + SHARP + " --steps 400000", (0.55, 5, 22)),
              "fade50": ("--algo sac --memory-mode fade --decay 0.5 " + SHARP + " --steps 400000", (1.00, 5, 26)),
              "stack8": ("--algo sac --memory-mode stack --k 8 " + SHARP + " --steps 400000", (1.00, 3, 11))}),
    "split": dict(
        about="The same on the split-colour square (half black road, half white road), where one sensor picture can mean two different things.",
        runs={"none": ("--algo sac " + SPLIT + " --steps 600000", (0.31, 3, 25)),
              "fade50": ("--algo sac --memory-mode fade --decay 0.5 " + SPLIT + " --steps 600000", (0.96, 3, 28))}),
    "ladder": dict(
        about="The sensor ladder: what the actor sees, from all 15 sensors down to one (the critic always sees all 15). Two fading sums.",
        runs={"all15": (LADDER + " --actor-sensors all", (1.00, 5, 24)),
              "front5": (LADDER + " --actor-sensors 0,1,2,3,4", (1.00, 5, 23)),
              "front4": (LADDER + " --actor-sensors 0,1,3,4", (0.98, 5, 27)),
              "corners2": (LADDER + " --actor-sensors 0,4", (0.95, 5, 23)),
              "centre1": (LADDER + " --actor-sensors 2", (0.00, 5, 27))}),
    "one_sensor": dict(
        about="One centre sensor only, plus its own past wheel speeds as memory, plus a direction flag.",
        runs={"speeds": (LADDER + " --actor-sensors 2 --act-memory", (0.24, 5, 26)),
              "speeds_flag": (LADDER + " --actor-sensors 2 --act-memory --dir-input", (0.48, 5, 26))}),
}


def final_success(run):
    log = here / "runs" / run / "log.jsonl"
    if log.exists() and log.read_text().strip():
        return json.loads(log.read_text().splitlines()[-1])["success"]
    return None


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("experiment", choices=["list", *EXPERIMENTS], help="'list' shows the experiments")
p.add_argument("--seeds", type=int, default=3, help="seeds per setup (default 3)")
p.add_argument("--steps", type=int, help="override the number of training steps (fewer = faster, but expect different numbers)")
p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)), help="runs at the same time, one CPU thread each")
p.add_argument("--dry-run", action="store_true", help="print the commands and do not run them")
a = p.parse_args()
if a.experiment == "quick":
    a.seeds = 1

if a.experiment == "list":
    for name, e in EXPERIMENTS.items():
        print(f"\n{name}: {e['about']}")
        for setup, (opts, mine) in e["runs"].items():
            info = f"   (mine: {mine[0]:.2f} final success over {mine[1]} seeds, about {mine[2]} min per run)" if mine else ""
            print(f"    {setup:12}{info}")
    sys.exit()

e = EXPERIMENTS[a.experiment]
jobs = []
for setup, (opts, mine) in e["runs"].items():
    for seed in range(1, a.seeds + 1):
        name = f"my_{a.experiment}_{setup}_s{seed}"
        cmd = [sys.executable, "train.py", "--name", name, *opts.split(), "--seed", str(seed)]
        if a.steps:
            cmd += ["--steps", str(a.steps)]
        jobs.append((name, cmd))


def run(job):
    name, cmd = job
    if (here / "runs" / name / "final.json").exists():
        return name, "skipped (already finished)"
    d = here / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "out.txt", "w") as out:
        code = subprocess.run(cmd, cwd=here, stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"}).returncode
    return name, "done" if code == 0 else f"FAILED, see runs/{name}/out.txt"


if a.dry_run:
    for name, cmd in jobs:
        print(" ".join(cmd[1:]))
    sys.exit()

print(f"{len(jobs)} runs, {a.workers} at a time. Each takes minutes to an hour on one CPU thread; progress is printed as runs finish.")
with ThreadPoolExecutor(a.workers) as pool:
    for name, state in pool.map(run, jobs):
        print(f"  {name}: {state}", flush=True)

print(f"\n{'setup':12} {'your final success':>20} {'mine (published)':>20}")
for setup, (opts, mine) in e["runs"].items():
    yours = [s for s in (final_success(f"my_{a.experiment}_{setup}_s{k}") for k in range(1, a.seeds + 1)) if s is not None]
    theirs = f"{mine[0]:.2f} ({mine[1]} seeds)" if mine else "-"
    print(f"{setup:12} {(sum(yours) / len(yours) if yours else float('nan')):20.2f} {theirs:>20}")

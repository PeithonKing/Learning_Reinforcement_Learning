# SuperTuxKart with my own SAC

A reinforcement learning experiment. My agent drives one kart in SuperTuxKart, in 90 second races against four of the game's own drivers at the strongest level. It does not see the screen. It gets numbers about the road, the other karts and the items, ten times a second. The learning code (Soft Actor-Critic) is written in plain PyTorch.

## What I found

Wins out of 240 races per track. "Game AI" is the game's own driver sitting in my agent's seat.

| Track | My agent | Game AI |
|---|---|---|
| Messy Pond | 78% | 13% |
| Ravenbridge Mansion | 65% | 26% |
| Abyss | 23% | 30% |
| Nessie's Pond | 5% | 28% |
| Volcano Island | 3% | 37% |
| Lighthouse | 2% | 28% |

- A driver trained on one track won none of 2,880 races on the other tracks.
- On Ravenbridge it learned to cut across the grass. Alone on the track it is off the road about 30% of the time.
- A second small network that decides when to fire roughly doubled the share of shots that hit, but it won less: 51% instead of 65%, and 31% when it also waits for a target.

All numbers are in `published_summary.txt`.

## Setup

```bash
pip install -r requirements.txt
```

- The game comes with the `pysupertuxkart2` package and downloads its data on first use.
- Messy Pond is an add-on track and is not in that download. Get it from the game's add-on server and put it in the `data/tracks/messy-pond` folder of the downloaded data, or remove `messy-pond:pond` from `run_all.sh`.
- Trained drivers: download `weights.zip` from the `supertuxkart-v1` release of this repository and unzip it in this folder.

## Rerun the numbers

```bash
bash run_all.sh
```

Results go to `results/`, finished files are skipped. No GPU needed. `PROCS=16 bash run_all.sh` uses more cores.

Races do not repeat exactly on a different computer, so expect a few percent of difference. On my laptop the Ravenbridge run gave 70% instead of 65%.

## Train a driver

```bash
bash train.sh ravenbridge_mansion ravenbridge
```

About 45 minutes alone on the track, then 78 minutes in races. Needs a GPU and about 10 CPU cores. Training is timed and uses parallel actors, so you get a similar driver, not the same one.

## Train the firing model

```bash
python collect.py --worker 0 --hours 3
python collect.py --worker 1 --hours 3
python train_aim.py --out aim.pt
```

`collect.py` records shots by all karts (worker 0 on Messy Pond, worker 1 on Ravenbridge). `train_aim.py` needs a GPU.

## Files

- `env.py`, `env_pro.py`, `karts.py`, `hits.py`: the environment, the reward, and hit detection (the game does not report hits)
- `train.py`: the SAC trainer
- `aim.py`, `aim_env.py`, `collect.py`, `train_aim.py`: the firing model
- `evaluate.py`: races and solo laps over fixed seeds

SuperTuxKart and `pystk2-gymnasium` are GPL-3.0 projects by their own authors. This code only uses them.

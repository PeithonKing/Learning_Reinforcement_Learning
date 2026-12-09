# Line Follower v2

My second line follower. In [part 1](../line_follower_v0) a small car learned to follow a line with DQN and three buttons, and then failed at a sharp 90 degree corner. This time the car gets two continuous wheel speeds, and I try to find out what it needs to get through that corner.

Video: <https://youtu.be/RhOnt0F3FNQ> (part 1: <https://youtu.be/nRHqHjfDdCA>)

![memory curves](experiments/paper/fig/02_memory_curves.png)

## What I found

- Free wheel speeds (DDPG, TD3, SAC) did not fix the corner. A bigger network and longer training did not either.
- A short memory did. I keep a running sum of the sensor readings where older readings count half as much (`new = now + 0.5 * old`). With it, SAC goes from about 55% to 100% of the test drives (5 seeds each).
- I also took sensors away. Two corner sensors are still enough. One sensor in the centre gets 0%. Give it its own wheel speeds as memory and it gets 24%, add a direction flag and it gets 48%.

![learning in steps](experiments/paper/fig/05_staircase.png)

There are four kinds of drive (clockwise or anticlockwise, black or white road), and the car learns them one at a time, so success climbs in steps of 25%.

![sensor ladder](experiments/paper/fig/09_ladder.png)

Fewer and fewer sensors for the actor, from all 15 down to one.

## Folders

- `experiments/` the code, and my write-up (`paper/`)

## Running it

The folder sits next to `gym_envs/` in this repo, which provides the car and sensors, so clone with submodules.

```bash
git clone --recurse-submodules https://github.com/PeithonKing/Learning_Reinforcement_Learning.git
cd Learning_Reinforcement_Learning/line_follower_v2/experiments
pip install -r requirements.txt
python reproduce.py quick        # a couple of minutes, checks that your setup works
python reproduce.py list         # the experiments, and the numbers I got
python reproduce.py memory       # no memory vs fading memory vs stack, 3 seeds
python status.py                 # table of your runs, grouped over seeds
```

`reproduce.py` runs a few seeds at a time, puts the runs in `runs/` as `my_<experiment>_<setup>_s<seed>`, then prints your numbers beside mine. A single run takes from minutes to about an hour on one CPU thread. `--steps` makes it shorter (and the numbers different), `--dry-run` only prints the `train.py` commands.

My runs and trained models are not in the repo, only the code and the write-up, so you get your own by training. `python reproduce.py list` shows what I got for each experiment. To read the code, start with `sim.py` (the world), then `train.py` (one agent, one run).

"Success" means the share of test drives (every start point, both directions, both colours) where the car is still collecting coins after 600 steps. It is a simulation with 1 to 5 seeds per setup, so read the numbers as what I saw, not as a benchmark. One of the five no-memory SAC runs even reaches 96%.

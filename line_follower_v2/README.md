# Line Follower v2

A reinforcement learning experiment, all in simulation (there is no real robot). A small two-wheeled car learns to follow a line using light sensors under it, and I try to find out what it needs to get through a sharp 90 degree corner. The short answer: a bit of memory.

This is my second line follower. In [part 1](../line_follower_v0) the car learned with DQN and three buttons, and then failed at that corner. This time it gets two continuous wheel speeds.

Video: <https://youtu.be/RhOnt0F3FNQ> (part 1: <https://youtu.be/nRHqHjfDdCA>)

![memory curves](experiments/paper/fig/02_memory_curves.png)

*Success on the sharp square, SAC, 5 seeds each (thin lines are single seeds, thick lines the mean). The blue memory is two fading sums, one fading sum (below) also reaches 100%.*

## What I found

- Free wheel speeds did not fix the corner. DDPG, TD3 and SAC (standard methods for continuous control, written in plain PyTorch) got 43 to 55%. A bigger network and longer training did not help either.
- A short memory did. I keep a running sum of the sensor readings where older readings count half as much (`new = now + 0.5 * old`). With it, SAC goes from about 55% to 100% of the test drives (5 seeds each). With longer training the no-memory runs wander between 25% and 60%, as the chart shows.
- I also took sensors away from the car (the critic, which only helps during training, always sees all 15). Two corner sensors still get 95% on the sharp square, but only 60% on the split-colour track. One sensor in the centre gets 0%. Give it its own past wheel speeds as memory and it gets 24%, add a direction flag and it gets 48% (averages over 5 seeds).

![learning in steps](experiments/paper/fig/05_staircase.png)

*Each line is one seed, not an average. That is why the one-sensor lines end at 48% and 74%, while the 24% and 48% above are averages.*

There are four kinds of drive (clockwise or anticlockwise, black or white road), and the car learns them one at a time, so one run climbs in steps of 25%.

![sensor ladder](experiments/paper/fig/09_ladder.png)

*Sensor ladder: what the actor sees, from all 15 sensors down to one. Dots are seeds, the bar is the mean.*

## Words I use

- **Seed:** one training run from scratch. **Step:** one step of the simulation (training steps count all of them, a test drive is 600).
- **Coins:** the car collects coins along the line, in order. That is its reward, one point per coin.
- **Success:** the share of test drives (every start point, both directions, both colours) where the car is still collecting coins after 600 steps.
- **Sharp square:** a square line with 90 degree corners. **Split-colour square:** the same square, half a black line on white and half a white line on black.
- **Stack:** instead of a running sum, give the car the last N sensor readings side by side.

## Folders

- `experiments/` the code, and my write-up in [`paper/`](experiments/paper/LF2%20paper.md)

## Running it

You need Python 3 (I used 3.14), no GPU. The folder sits next to `gym_envs/` in this repo, which provides the car and sensors, so clone with submodules.

```bash
git clone --recurse-submodules https://github.com/PeithonKing/Learning_Reinforcement_Learning.git
cd Learning_Reinforcement_Learning/line_follower_v2/experiments
pip install -r requirements.txt
python reproduce.py quick        # a couple of minutes, checks that your setup works
python reproduce.py list         # the experiments, and the numbers I got
python reproduce.py memory       # no memory vs fading memory vs stack, 3 seeds
python status.py                 # table of your runs, grouped over seeds
```

`reproduce.py` runs a few seeds at a time, puts the runs in `runs/` as `my_<experiment>_<setup>_s<seed>`, then prints your numbers beside mine. A single run takes from minutes to about an hour on one CPU thread. `--steps` makes it shorter (and the numbers different), `--dry-run` only prints the `train.py` commands. I use 5 seeds for my headline numbers, `reproduce.py` defaults to 3 to keep it short, so expect yours to be a bit different.

To watch a trained car drive, run `python render.py runs/<name>/final.pt out.mp4`.

My runs and trained models are not in the repo, only the code and the write-up, so you get your own by training. `python reproduce.py list` shows what I got for each experiment. To read the code, start with `sim.py` (the world), then `train.py` (one agent, one run).

It is a simulation with 1 to 5 seeds per setup, so read the numbers as what I saw, not as a benchmark. One of the five no-memory SAC runs even reaches 96%.

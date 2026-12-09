# Line Follower 2: a line follower that needs memory
This note is the base for the Line Follower 2 video.

## Abstract
In Line Follower 1 (LF1) a car with 12 light sensors learned to follow rounded tracks with DQN and three fixed actions, but it never learned a track with sharp 90 degree corners, and it failed on tracks that are half black and half white. In LF2 we gave the car continuous control of both wheels and trained it with SAC, TD3 and DDPG, written by us in plain PyTorch.

Continuous control alone did **not** fix the sharp corners: without memory the car reached only about 43 to 55% success. What fixed it was **memory**. One extra line, `memory = what I see now + 0.5 x old memory`, took SAC to 100% on 5 of 5 seeds, with exactly as many inputs as before. Memory also solved the split-colour track that LF1 could not do at all.

We then took sensors away. A car that sees only its front row of 5 sensors learns *faster* than one that sees all 15. Two corner sensors are still enough for 95%. One centre sensor fails completely (0%). Giving that one-sensor car a memory of its own wheel speeds lifted it to 24%, and adding a "facing the right way" flag lifted it to 48% (seeds: 74, 49, 45, 47, 24). So the one-pixel car does learn to drive.

The most interesting findings are not the scores themselves:
- Cars without memory jitter and crawl.
- Training succeeds or fails one whole "case" (direction x colour) at a time.
- The one-sensor car invents a zig-zag rule that, by symmetry, solves exactly two mirror-image cases.

---

## 1. Where LF1 left off
- **LF1 car:** 12 sensors in 3 rows of 4, DQN with 3 actions (left, straight, right), coins as reward.
- **What LF1 learned:** the oval, the hexagon and the rounded square, with both directions and both colours.
- **What LF1 failed:** the **sharp square** (90 degree corners) and every **split-colour** track. These were promised for the next video, together with continuous actions.

LF2 answers both promises and then asks a new question: **how few sensors does the car need?**

## 2. Setup

![](media/lf2/01_setup.png)

### 2.1 World
- **Tracks:** images of 800 x 500 px. The line is about 31 px wide. The sharp square's centre line is a 350 px square, so one lap is 1398 px long.
- **Coins:** 100 coins per lap, about 14 px apart, placed on the centre line. The car gets **+1 for each coin, but only in order**. Driving the wrong way round gives nothing after the first few coins.
- **Hitbox:** a coin counts when the car's centre comes within 40 px of it (the green circle in the picture).
- **Split-colour square:** the left half is a black line on white, the right half a white line on black.
- **Random flips every drive:** the start point (one of 99), the direction (A or B) and the colours (normal or inverted). So every car must handle **4 cases**: 2 directions x 2 colours.

### 2.2 Car
- **Drive:** two wheels (differential drive, as explained in LF1). Each wheel speed is a number from -3 to +3 (x100 px/s). One time step is 0.05 s, so full speed is 15 px per step, about 93 steps per lap.
- **Most coins possible:** about 215 coins per 200 steps, at full speed on the centre line. Good cars in this note reach 160 to 190.
- **Sensors:** each sensor reads 1 over black and 0 over white. So on a white-line track, 1 means background, not line (checked in the original env, 2026-12-02).
- **Two cars:**
  - **4 x 3 car (the LF1 car):** 4 sensors across, 3 rows deep. Used in the first half of the experiments.
  - **5 x 3 car:** 5 across, 3 rows deep. Adds a centre column. Used for the uniform sensor ladder (section 4.4 onwards).
  - Both: columns 20 px apart, rows 40 px apart, front row 40 px ahead of the car's centre. Car width = sensors across x 20 px.
- **Network output:** two numbers in -1...+1 (tanh), times 3 = the two wheel speeds.

### 2.3 Training and testing
- **Training:** 16 cars drive at once. Each training drive lasts 200 steps. Hitting the time limit is not treated as a crash (the critic keeps estimating the future).
- **Testing:** every 1/30 of training, a test is run with no randomness in the actions. It covers **all 396 starts**: 99 start points x 2 directions x 2 colours. Each test drive lasts 600 steps.
  - **Success** = share of test drives where the car is still collecting coins at the end (at least 30 coins in the last 100 steps) and has done at least 2 laps (200 coins).
  - **Score** = coins per 200 steps, averaged.
- **Saving:** a model snapshot is saved at every test point, so any moment of training can be replayed or filmed.
- **Simulator:** a NumPy copy of the original gym env that runs many cars at once. `verify.py` compared it with the original env step by step (24,120 steps): identical sensors and rewards.

## 3. Methods

### 3.1 Algorithms (all written by us, plain PyTorch, no Stable-Baselines3)
- **DQN can't be used here.** It picks the action with the highest score by checking every action. With infinitely many wheel-speed pairs that is impossible.
- **Actor-critic:** the **actor** network outputs the wheel speeds directly. The **critic** network estimates how good a (situation, action) pair is. The actor is trained to make the critic happy.
- **DDPG:** one critic, plus noise added to the actions for exploration.
- **TD3:** DDPG with two critics (it uses the more pessimistic one), noise on the target actions (0.2, clipped at 0.5), and an actor update every 2 critic updates.
- **SAC:** the actor outputs a *random* action (a mean and a spread), and is rewarded for staying random as long as that costs little. The amount of randomness is tuned automatically (target entropy -2). Two critics.
- **Shared settings:** networks of 2 layers x 64 neurons (ReLU). Discount 0.99, batch 128, replay buffer of 100k steps. Learning rate 1e-3 for the critic, 3e-4 for the actor. Soft target updates of 0.005. One gradient update per 4 car steps, after 5,000 random warm-up steps.

### 3.2 Memory: what the actor gets to see
- **No memory:** the current sensor readings only.
- **Last k frames ("stack k"):** the current reading plus the k-1 before it, side by side. k times more inputs.
- **Fading sum (decay d):** `m = now + d x m`, one sum per sensor. **The same number of inputs as no memory.** With d = 0.5 and 0/1 sensors, the newest reading counts 1, the one before 1/2, then 1/4, and so on.
- **Two fading sums:** one sum at 0.5 (short memory, about 2 steps) and one at 0.8 (longer, about 5 steps). Twice the inputs.
- **RNN / GRU over a window:** a recurrent layer reads the last 4 or 8 frames, starting blank every step.
- **RNN / GRU with carried state** (`train_rnn.py`): the hidden state is kept for the whole drive, trained on chunks of 48 steps with a 16-step warm-up.

### 3.3 What the critic sees
The critic only matters during training; the car drives with the actor alone. So the critic may see **more** than the actor. In the sensor ladder the critic always sees all 15 sensors (with the same memory), even when the actor sees one. Section 4.6 tests whether this helps.

### 3.4 Extra inputs for the one-sensor car (new on 2026-12-02)
- **Own wheel speeds** (`--act-memory`): the actor's previous outputs, faded with the same rates as the sensors (0.5 and 0.8). That's 4 extra inputs, all 0 at the start of a drive.
- **Direction flag** (`--dir-input`): 1 if the car points the required way along the nearest bit of track, else 0. It is given as is, not faded, so 1 extra input. It works on non-convex tracks too, because it only looks at the nearest stretch. **A real robot can't measure this directly.** It's a hint, like a compass or wheel odometry would give.

### 3.5 Compute
- **Machines:** runs used one CPU thread each, many in parallel: the laptop at first, later the `ss` server (24 cores).
- **One thread per run is fastest** for these tiny networks. Two runs on an idle server: 1244 steps/s each with 1 thread, 901 with 6, 618 with 12.
- **The GPU (RTX 4500 Ada) was slower:** about half the speed of one CPU thread at width 64 and batch 128, measured on a loaded machine. The GPU only wins from about width 256 with batch 1024.
- **Run times:** an 800k-step SAC run took about 12 to 23 minutes on `ss`.

---

## 4. Experiments and results
The number of seeds is given everywhere. Some settings have only 1 to 3 seeds, so small differences mean little. The full table of every run group is in the appendix.

### 4.1 Continuous control alone does not fix the sharp square (4 x 3 car)

![](media/lf2/07_algorithms.png)

- **No memory:** TD3 reached 43% (3 seeds), SAC 55% (5 seeds), DDPG 45 to 50% (1 seed each).
- **Spread:** the SAC seeds ranged from 25% to 96%. Freedom alone gives an unreliable driver.
- **DDPG with the old repo settings** drives one direction at 99% and the other at 0% (more in finding F3).

### 4.2 Memory fixes it (4 x 3 car)

![](media/lf2/06_memory_kinds.png)

- **Sharp square, SAC:** with no memory 55%. With a fading sum (0.5): **100% on all 5 seeds**, with the same 12 inputs.
- **Other memories that also reach 100%:** the last 8 frames, two fading sums, RNN over 8 frames, and carried GRU or RNN.
- **Weaker memories:** the last 4 frames (79%), fading 0.75 (77%), RNN over 4 frames (87%). Each had weak seeds next to perfect ones.
- **Split-colour square** (impossible for LF1): no memory 31%, every memory type 94 to 100%. The gaps between memory types (94 vs 100) are too small to rank them with 3 seeds.

![](media/lf2/08_controls.png)

**Was it really memory, or just more capacity?** A 3 x 128 network without memory reached 69% (SAC) and 50% (TD3). Three times more training without memory reached 76% (TD3, 1 seed). These help, but never reliably, and finding F1 shows these cars still drive badly.

### 4.3 The uniform setup (5 x 3 car)
From here on, everything uses one setup: the 5 x 3 car, SAC, two fading sums (0.5 and 0.8), a critic that sees all 15 sensors, a 2 x 64 network and 800k steps. Only what the actor sees changes.

![](media/lf2/02_memory_curves.png)

- **Read the picture:** thin lines are single seeds, thick lines the mean of 5.
- **With memory (blue):** passes 80% by about 100k steps and stays near 100%.
- **Without memory (orange):** climbs to about 40% by 200k, then wanders between 25% and 60% for the remaining 600k steps. More training does not help.
- **Final:** no memory 43% (4 to 62%), memory 100% (99 to 100%).

### 4.4 Sensor ladder: how few sensors? (5 x 3 car)

![](media/lf2/09_ladder.png)

| Actor sees | Sharp square (5 seeds) | Split colour (3 seeds) |
|---|---|---|
| all 15 | 100% | 88% (one weak seed: 63%) |
| front row, 5 | 100% | 99% |
| front row without centre, 4 | 98% | 96% |
| 2 front corners | 95% | 60% |
| 1 front centre | **0%** | **0%** |

![](media/lf2/10_ladder_curves.png)

**Steps until a seed first reaches 95%** (median): front 5 at 53k, all 15 at 160k, front 4 at 213k, 2 corners at 333k (4 of 5 seeds), no memory 746k (1 of 5).

### 4.5 One sensor: can it learn at all? (5 x 3 car, sharp square)

![](media/lf2/11_one_sensor.png)

- **Sensor only (faded):** 0% on 5 of 5 seeds.
- **+ memory of its own wheel speeds:** 0, 0, 48, 24, 48 -> **24%**.
- **+ direction flag:** 74, 49, 45, 47, 24 -> **48%**. Every seed learned at least one case.
- The small grids show each seed's success per case (rows: direction, columns: line colour). Findings F7 to F9 explain the patterns.

**The goal was to see if a one-sensor car learns at all. It does.** Making it perfect was not the goal.

### 4.6 A critic that sees more (4 x 3 car, actor sees the front row of 4)

![](media/lf2/12_critic.png)

- **Setup:** the same actor, with the critic seeing either the same 4 sensors (orange) or all 12 (blue). 3 seeds, linked by grey lines.
- **Result:** the better-informed critic won in **14 of 15** same-seed pairs.
- **Means (same -> all):** no memory 24 -> 42%, fading 61 -> 92%, two fading 78 -> 99%, last 4 frames 39 -> 99%, last 8 frames 74 -> 100%.

### 4.7 Network size (5 x 3, all sensors, two fading sums, sharp square)

![](media/lf2/13_net_size.png)

- **Width 16 is too small:** 69% and 82%, and some seeds never reach 95%.
- **Width 32 is about enough:** 98 to 99%.
- **Bigger networks** don't drive better; they mostly reach 95% sooner. With 3 seeds, though, the speed differences are rough.

---

### 4.8 Tracks the cars never saw (2026-12-02)
`make_tracks.py` makes new tracks in `tracks/`; `test_tracks.py` runs every trained car on them (same test: 396 starts, 600 steps). Cars trained on the sharp square, mean success over seeds:

| Car | hexagon (60 degree turns) | pentagon (72 degree) | square (90 degree) | triangle (120 degree) | star (144 degree tips) | zigzag | heart | meander |
|---|---|---|---|---|---|---|---|---|
| 5x3 memory | 100% | 97% | 100% | 75% | 3% | 0% | 19% | 54% |
| front row 5 | 100% | 88% | 100% | 81% | 12% | 0% | 9% | 28% |
| 4x3 memory | 100% | 99% | 100% | 34% | 7% | 0% | 4% | 78% |
| 5x3 no memory | 58% | 41% | 43% | 11% | 0% | 0% | 0% | 0% |
| 1 dot + own moves | 18% | 21% | 24% | 22% | 0% | 0% | 0% | 0% |
| LF1 (DQN) | 100% | 23% | 21% | 13% | 0% | 0% | 0% | 0% |

- **Turn angle decides:** up to 90 degree the memory cars are perfect; at 120 degree they start losing; at 144 degree almost all fail.
- **Turns both ways in one lap** (star's inner corners, zigzag, heart's dip) hurt a lot: on the square, one lap only ever turns one way.
- **The one-dot car doesn't care about the angle:** seed 5 solves the same two cases on the triangle as on the square (48% on both). On the triangle, case (A, black) it collects 526 coins, more than the 15-sensor car (415).

---

## 5. Interesting findings (the analysis)

### F1. Without memory the car jitters and crawls
![](media/lf2/03_jitter.png)

- **Left panel:** how often the steering changes side (left <-> right), per 100 steps. Measured on all 396 test drives of each final model.
  - **No memory (orange):** 31 to 69 changes per 100 steps on the 5 x 3 car, and 22 to 74 on the 4 x 3 car.
  - **With memory (blue):** 2 to 16.
- **Right panel:** the average wheel speed (1 = full speed). No-memory cars: mostly 0.1 to 0.65 (one TD3 seed 0.81). Cars with memory: about 0.77 for nearly every seed (range 0.60 to 0.84).

![](media/lf2/20_paths_nomemory_s2.png)
![](media/lf2/21_paths_memory_s1.png)

- **Top picture (no memory, seed 2):** in two cases (panels 1 and 3) the car barely gets past the green start dot in 150 steps: it shakes on the spot instead of driving. In panel 2 it drives a quarter lap, then leaves the line at a corner. Only panel 4 laps.
- **Bottom picture (memory):** smooth laps in all four cases.

**Why (explanation, not separately tested):**
- A memoryless car must decide from one snapshot. Near a corner, the same snapshot can need opposite moves, depending on whether the corner was just entered or just left.
- The car flips between the two answers every step, which is the jitter, and the flipping kills its speed.
- Memory adds "what I saw a moment ago", which tells the two situations apart.

**Bigger networks and longer training don't remove the jitter.** The 3 x 128 no-memory cars still change side 34 times per 100 steps, and the 3x trained one 39 times. They score higher by pushing through some corners, but they still shake.

### F2. Training succeeds or fails one whole case at a time
![](media/lf2/04_whole_cases.png)

- **The data:** every trained car (113 of them) was split into its 4 cases (direction x colour), giving 452 case results.
- **The pattern:** **88% of them are either below 10% or above 90%.** Only 12% are in between.
- **What it means:** a car almost never drives "a bit badly everywhere". It drives one case perfectly and another not at all.

**Consequences:**
1. **Final success sits near 0, 25, 50, 75 or 100%.** For example, no-memory seeds score 49%, 50%, 50% (two cases each), and the one-sensor cars 24%, 48%, 74%.
2. **Learning curves climb in stairs, one case at a time.**

![](media/lf2/05_staircase.png)

- **Blue (4 x 3, fading, sharp):** sits on the 50% step (2 of 4 cases) from about 80k to 190k steps. Then it jumps between 50 and 100% while the third and fourth cases come in, and stays at 100% after about 380k.
- **Orange (split track):** below 50% until about 440k, then 94% at 480k. A sudden jump, not a slow climb.
- **Green (one sensor + wheel speeds):** jumps to 50% at 80k and stays exactly there for 720k steps. Two cases are solved, and the other two never start.
- **Yellow (one sensor + flag):** steps from 50% to 75% at about 480k (a third case comes in), dips once, then holds 74%.

**Why:** within one case the track looks the same from every start point. The first sharp corner is like every other corner. So a skill learned for one case works from all 99 starts of that case at once. A different case (other direction or other colour) needs a different reaction from the same sensor picture, and it has to be learned separately.

### F3. Same algorithm, opposite directions: one way perfect, the other zero
- **DDPG with the old repo settings:** direction A 100% / 99% (both colours), direction B 0% / 0%.
- **TD3, no memory, seed 2:** direction A black 100%, white 0%; direction B black 100%, white 0%. One colour solved in both directions.
- **The general pattern:** among no-memory and weak cars that solved exactly two cases, all three patterns appear: same direction, same colour, or a mirror pair. There's no single rule. Each run settles on whichever two cases it happened to crack first (finding F2).

### F4. Which memory works depends on the algorithm
On the 4 x 3 car, sharp square (figure in 4.1):
- **TD3:** the last 4 frames 91%, a fading sum 53% (no better than no memory, 43%).
- **SAC:** the last 4 frames 79%, a fading sum 100% (5 of 5).

So "fading beats stacking" is **not** a general claim. It is true for SAC on the sharp square only. A likely reason, untested: SAC's built-in randomness keeps exploring all four cases, while TD3 commits early.

### F5. Fewer sensors, faster learning
In the ladder curves (4.4), the **front row alone (red)** is at **94% after 53k steps**. With all 15 sensors (blue) the car is at **63%** at that point, and needs about 160k steps to get near 95%.
- **Every one of the 5 front-row seeds reached 95% by 80k steps.** The all-15 seeds needed 107k to 267k.
- **Possible reasons (not tested):**
  - **Fewer inputs:** 10 instead of 30, so fewer weights to settle.
  - **The front row is the useful part:** it sees the corner first, and the back rows add "noise" the network must first learn to ignore.
- **Taking out the centre sensor (front 4) slows learning a lot:** 213k. So the centre sensor of the front row is useful even though, on its own, it's useless (F7).

### F6. Two corner sensors drive the sharp square, but not the split track
- **The geometry:** the two front-corner sensors are 80 px apart and the line is only 31 px wide. When the car is centred, **both corners see background**.
- **Sharp square: 95%.** The car must keep the line *between* its two sensors, steering away when either one touches it.
- **Split track: 60%** (3 seeds, 53 to 67%). Here both sensors read "background" on both halves, but background is white on one half and black on the other. At the colour border every reading flips at once. With only 2 sensors there's no centre reading to say which colour the line is.
- **The failures look different from F2:** the 2-corner cars lose a few start points in every case (each case 38 to 86% on the split track), instead of losing whole cases.

### F7. One centre sensor alone: full speed, straight off the track
![](media/lf2/22_paths_onecentre_s1.png)

- **What it does:** all 5 seeds drive almost straight (0.7 steering changes per 100 steps) at near full speed (0.73). They collect the first ~15 coins in front of the start and leave the track.
- **Why straight is a trap:** it's the cheapest reliable reward. Steering with one sensor needs a trick (F8), and none of the seeds found it.
- **Why the old run couldn't find the trick (explanation, not tested):** it remembered only what it **saw**, not what it **did**. With one 0/1 reading and no memory of its own turns, it can't tell whether the line is on its left or right.

### F8. Memory of its own actions: the car invents a zig-zag
With its own wheel speeds as input, 3 of 5 seeds learned to drive.

![](media/lf2/23_paths_onesensor_speeds_s5.png)

- **It zig-zags:** the steering changes side 18 to 29 times per 100 steps, against 0.7 for the sensor-only car. It weaves along one **edge** of the line.
- **The rule it learned** is roughly "sensor on -> turn one way, sensor off -> turn the other way". With memory of its last turns it knows which way it is sweeping.
- **It solves exactly two cases:** seeds 3 and 5 both solved (direction A, black line) and (direction B, white line) at 96 to 97%, and failed the other two at 0%.
- **The failure:** in the failing cases it reaches the first corner, **turns around** (the little hook in the right two panels), and laps the track perfectly **backwards**. Coins only count in order, so it earns nothing.

**Why exactly these two cases (a symmetry argument):**
- **Mirror the world left<->right:** direction A becomes direction B. The centre sensor reads the same, but "turn left" becomes "turn right".
- **Swap the colours:** "on" becomes "off".
- **Do both at once:** the edge rule "on -> right, off -> left" turns into "off -> left, on -> right". That's **the same rule**.
- So a car that solves (A, black) with this rule automatically solves (B, white), and the other two cases need the opposite rule. Both two-case seeds solved precisely this predicted pair.
- For the other cars in F3, all three patterns appear equally often, so this is special to the one-sensor zig-zag.

### F9. The direction flag: every seed learns, but no car learns to turn around
![](media/lf2/24_paths_onesensor_flag_s1.png)
![](media/lf2/25_paths_onesensor_flag_s2.png)

- **Every seed learned at least one case.** The average doubled from 24% to 48%. Without the flag, 2 of 5 seeds learned nothing.
- **New: two seeds learned one colour in both directions.** Seeds 2 and 4: white line 89 to 100% in both directions, black line 0%. No seed did this without the flag. On the black line they drive off the line (second picture, panels 1 and 4).
- **Seed 1 solved 3 of 4 cases** (74%). Seed 3 still solved the mirror pair from F8. Seed 5 solved one case.
- **The flag did not teach any car to turn around.** All 396 test drives of each seed were checked. In seeds 1, 3 and 5 most failing drives are still perfect laps **the wrong way** (100 of 101, 161 of 218, 122 of 300). The car is told it's facing the wrong way and keeps going anyway. Example: the first picture, panel 2.

**Why it's still stuck (my reading, not tested):**
- To recover, the car must notice the flag, turn around, *and* switch to the opposite edge rule (F8), then keep that rule.
- One sensor can't tell which colour is the line; it only knows "on" or "off". The only clue is the first reading at the start, which the fading memory forgets within about 10 to 20 steps.
- So each seed keeps the rule it found first, and that rule suits only some cases.
- **Next steps, if wanted:** a "line colour" flag, or a long memory (carried RNN, transformer over the last 32 steps). Not run, on purpose.

### F10. A critic that knows more teaches a half-blind actor better
(Figure in 4.6.) The actor saw only its front row of 4. A critic that saw all 12 sensors won 14 of 15 same-seed pairs, by 18 to 60 points on average. The largest gain was for the last 4 frames: 39% -> 99%.
- **The idea:** the critic only has to *judge* actions during training. A judge that sees the whole situation gives the actor cleaner feedback, even though the actor never sees those sensors.
- **The car itself** still drives with 4 sensors.

### F11. A training failure worth knowing: the stuck actor
- **What happened:** TD3 with an RNN actor (runs `C_td3_rnn*`, not counted) got stuck with both wheels at full speed (output pinned at +1, +1), scoring 5 coins for 200k steps.
- **Diagnosis:** the actor's tanh output was saturated, so its gradient was zero. A training failure, not evidence about memory.
- **Fix:** a small penalty on large pre-tanh outputs (`--actor-reg 0.02`, runs `F_td3_*`, `G_*`). It worked (RNN window 4: 92%), but these cars drive at about half speed (scores 77 to 87).

### F12. Engineering notes
- **Wheelbase bug:** the original car's wheel spacing equals its width (sensors across x 20 px). The simulator first had it fixed at 80 px. That's correct for 4 x 3, wrong for 5 x 3. It was fixed before any 5 x 3 run, so all results here are correct.
- **Speed:** many one-thread runs in parallel beat fewer multi-thread runs. The GPU is not worth it for these network sizes (3.5).

---

## 6. What we must not claim
- **"Fading memory beats stacked frames":** only for SAC on the sharp square (F4).
- **"Continuous beats DQN":** DQN was not run on these settings in LF2.
- **"Memory is the only fix":** bigger nets and longer training sometimes reach high scores, just not reliably.
- **"The one-sensor car works":** it learns, at 24% and 48%. With the flag, it's using a hint a real robot can't measure.
- **The two cars:** the 4 x 3 runs (sections 4.1 to 4.2, 4.6) and the 5 x 3 runs (4.3 to 4.7) are not directly comparable.
- **Seeds:** few per setting, some only 1. Ranges are given everywhere.
- **Training code:** results come from the training code in this folder (16 cars at once, time limit not a crash), not the old training scripts in the RL repo. The simulator matches the original env exactly.

---

## 7. Where everything is (laptop unless noted)

### Code: `experiments/`
- **Physics:** `sim.py`, a batched copy of the original env's physics, sensors and coins. Reads tracks from the original repo.
- **Training:**
  - `train.py`: SAC / TD3 / DDPG with all memory options, `--act-memory`, `--dir-input`.
  - `train_rnn.py`: carried-state RNN / GRU.
- **Running and checking:**
  - `status.py`: summary table.
  - `verify.py`: compares the simulator with the original env.
- **Media scripts:**
  - `plots.py`: old charts in `media/`.
  - `render.py`: clip of one car, drawn by the original env.
- **This note's analysis:** `paper/`
  - `cases.py`: replays every final model on the 396 test drives. Gives success per case, steering changes and speed, in `paper/data/cases.json`.
  - `figures.py`: all charts in `paper/fig/`.
  - `paths.py`: path pictures.
  - `table.py`: the appendix table, in `paper/data/all_groups.md`.
  - A copy of this note: `paper/LF2 paper.md`.
- **Original env and repo:** `~/Documents/temp/Learning_Reinforcement_Learning` (GitHub `PeithonKing/Learning_Reinforcement_Learning`), `gym_envs/line_follower_v0` with tracks.

### Runs: `experiments/runs/<name>/`
- **Files per run:** `config.json` (settings), `log.jsonl` (30 test points: success, score, training reward), `ckpt_*.pt` (a model at every test point), `best.pt`, `final.pt`, `final.json`.
- **Note:** training reward is only logged as the mean of the last 100 drives at each test point, not per drive.

### Pictures
- **Charts and path pictures from this note:** `experiments/paper/fig/`.

---

## Appendix: every run group
"Steps" = training steps. "Final success" is measured at the end of training. "Seeds reaching 95%" counts seeds that hit 95% at any test point. Groups marked "not finished" were stopped and are not used.

| Group | Car | Actor sees | Algo | Memory | Track | Steps | Seeds done | Final success, mean [min-max] | Coins / 200 steps | Seeds reaching 95% |
|---|---|---|---|---|---|---|---|---|---|---|
| B_ddpg_none | 4x3 | all | DDPG | none | sharp | 400k | 1/1 | 45% [45-45] | 89 | 0 |
| B_ddpgv1 | 4x3 | all | DDPG | none | sharp | 402k | 1/1 | 50% [50-50] | 96 | 0 |
| B_sac_fade50 | 4x3 | all | SAC | fading 0.5 | sharp | 400k | 5/5 | 100% [100-100] | 175 | 5 |
| B_sac_fade75 | 4x3 | all | SAC | fading 0.75 | sharp | 400k | 3/3 | 77% [32-100] | 140 | 2 |
| B_sac_none | 4x3 | all | SAC | none | sharp | 400k | 5/5 | 55% [25-96] | 90 | 2 |
| B_sac_stack4 | 4x3 | all | SAC | last 4 frames | sharp | 400k | 3/3 | 79% [53-100] | 143 | 1 |
| B_sac_stack8 | 4x3 | all | SAC | last 8 frames | sharp | 400k | 3/3 | 100% [100-100] | 177 | 3 |
| B_td3_fade50 | 4x3 | all | TD3 | fading 0.5 | sharp | 400k | 3/3 | 53% [35-74] | 103 | 0 |
| B_td3_fade75 | 4x3 | all | TD3 | fading 0.75 | sharp | 400k | 3/3 | 77% [69-90] | 143 | 0 |
| B_td3_none | 4x3 | all | TD3 | none | sharp | 400k | 3/3 | 43% [17-61] | 83 | 0 |
| B_td3_stack2 | 4x3 | all | TD3 | last 2 frames | sharp | 400k | 3/3 | 68% [50-79] | 129 | 0 |
| B_td3_stack4 | 4x3 | all | TD3 | last 4 frames | sharp | 400k | 3/3 | 91% [73-100] | 169 | 2 |
| B_td3_stack8 | 4x3 | all | TD3 | last 8 frames | sharp | 400k | 3/3 | 70% [61-75] | 137 | 0 |
| C_td3_rnn4 | 4x3 | all | TD3 | RNN window 4 | sharp | 400k | 0/3 | not finished |  |  |
| C_td3_rnn8 | 4x3 | all | TD3 | RNN window 8 | sharp | 400k | 0/2 | not finished |  |  |
| D_sacnone_big | 4x3, net 3x128 | all | SAC | none | sharp | 400k | 3/3 | 69% [46-89] | 109 | 0 |
| D_td3none_big | 4x3, net 3x128 | all | TD3 | none | sharp | 400k | 3/3 | 50% [21-79] | 93 | 1 |
| D_td3none_long | 4x3 | all | TD3 | none | sharp | 1200k | 1/1 | 76% [76-76] | 151 | 0 |
| D_td3stack4_long | 4x3 | all | TD3 | last 4 frames | sharp | 1200k | 1/1 | 100% [100-100] | 188 | 1 |
| E_split_sac_fade50 | 4x3 | all | SAC | fading 0.5 | split | 600k | 3/3 | 96% [91-99] | 170 | 3 |
| E_split_sac_multifade | 4x3 | all | SAC | two fading (0.5,0.8) | split | 600k | 3/3 | 97% [93-100] | 171 | 3 |
| E_split_sac_none | 4x3 | all | SAC | none | split | 600k | 3/3 | 31% [8-43] | 62 | 0 |
| E_split_sac_rnn8 | 4x3 | all | SAC | RNN window 8 | split | 600k | 3/3 | 98% [94-100] | 172 | 3 |
| E_split_sac_stack4 | 4x3 | all | SAC | last 4 frames | split | 600k | 3/3 | 100% [99-100] | 176 | 3 |
| E_split_sac_stack8 | 4x3 | all | SAC | last 8 frames | split | 600k | 3/3 | 99% [98-100] | 175 | 3 |
| E_split_td3_fade50 | 4x3 | all | TD3 | fading 0.5 | split | 600k | 2/2 | 60% [47-73] | 126 | 0 |
| E_split_td3_none | 4x3 | all | TD3 | none | split | 600k | 2/2 | 22% [13-32] | 52 | 0 |
| E_split_td3_stack4 | 4x3 | all | TD3 | last 4 frames | split | 600k | 2/2 | 49% [48-49] | 100 | 0 |
| F_sac_rnn4 | 4x3 | all | SAC | RNN window 4 | sharp | 400k | 2/2 | 87% [74-99] | 154 | 1 |
| F_sac_rnn8 | 4x3 | all | SAC | RNN window 8 | sharp | 400k | 2/2 | 100% [100-100] | 176 | 2 |
| F_td3_rnn4 | 4x3 | all | TD3 | RNN window 4 (actor penalty 0.02) | sharp | 400k | 3/3 | 92% [75-100] | 87 | 2 |
| F_td3_rnn8 | 4x3 | all | TD3 | RNN window 8 (actor penalty 0.02) | sharp | 400k | 2/2 | 75% [50-100] | 77 | 1 |
| G_td3reg_none | 4x3 | all | TD3 | none (actor penalty 0.02) | sharp | 400k | 3/3 | 34% [25-42] | 38 | 0 |
| G_td3reg_stack4 | 4x3 | all | TD3 | last 4 frames (actor penalty 0.02) | sharp | 400k | 3/3 | 68% [56-75] | 72 | 0 |
| H_round_sac_fade50 | 4x3 | all | SAC | fading 0.5 | split rounded | 600k | 1/1 | 94% [94-94] | 185 | 1 |
| H_round_sac_none | 4x3 | all | SAC | none | split rounded | 600k | 1/1 | 83% [83-83] | 167 | 0 |
| H_round_sac_stack4 | 4x3 | all | SAC | last 4 frames | split rounded | 600k | 1/1 | 98% [98-98] | 192 | 1 |
| H_split_sac_rnn8 | 4x3 | all | SAC | RNN window 8 | split | 600k | 0/1 | not finished |  |  |
| J_carried_gru | 4x3 | all | SAC | GRU carried state (train_rnn.py) | sharp | 400k | 5/5 | 100% [99-100] | 175 | 5 |
| J_carried_rnn | 4x3 | all | SAC | RNN carried state (train_rnn.py) | sharp | 400k | 5/5 | 100% [100-100] | 175 | 5 |
| J_sac_multifade | 4x3 | all | SAC | two fading (0.5,0.8) | sharp | 400k | 5/5 | 100% [100-100] | 175 | 5 |
| K_split_carried_gru | 4x3 | all | SAC | GRU carried state (train_rnn.py) | split | 600k | 3/3 | 94% [84-99] | 165 | 2 |
| K_split_carried_rnn | 4x3 | all | SAC | RNN carried state (train_rnn.py) | split | 600k | 3/3 | 97% [95-99] | 171 | 3 |
| N_d1 | 5x3, net 1x64 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 100% [100-100] | 166 | 3 |
| N_d3 | 5x3, net 3x64 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 98% [96-99] | 164 | 3 |
| N_w16 | 5x3, net 2x16 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 82% [50-99] | 137 | 2 |
| N_w16d1 | 5x3, net 1x16 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 69% [49-85] | 120 | 2 |
| N_w256 | 5x3, net 2x256 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 100% [100-100] | 168 | 3 |
| N_w32 | 5x3, net 2x32 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 99% [96-100] | 162 | 3 |
| N_w32d1 | 5x3, net 1x32 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 98% [95-100] | 164 | 3 |
| R_row_fade50_actorcritic | 4x3 | front row (critic same) | SAC | fading 0.5 | sharp | 400k | 3/3 | 61% [40-94] | 102 | 1 |
| R_row_fade50_gridcritic | 4x3 | front row | SAC | fading 0.5 | sharp | 400k | 3/3 | 92% [75-100] | 161 | 2 |
| R_row_multifade_actorcritic | 4x3 | front row (critic same) | SAC | two fading (0.5,0.8) | sharp | 400k | 3/3 | 78% [45-97] | 128 | 3 |
| R_row_multifade_gridcritic | 4x3 | front row | SAC | two fading (0.5,0.8) | sharp | 400k | 3/3 | 99% [97-100] | 173 | 3 |
| R_row_none_actorcritic | 4x3 | front row (critic same) | SAC | none | sharp | 400k | 3/3 | 24% [5-50] | 44 | 0 |
| R_row_none_gridcritic | 4x3 | front row | SAC | none | sharp | 400k | 3/3 | 42% [25-50] | 72 | 0 |
| R_row_stack4_actorcritic | 4x3 | front row (critic same) | SAC | last 4 frames | sharp | 400k | 3/3 | 39% [25-66] | 73 | 1 |
| R_row_stack4_gridcritic | 4x3 | front row | SAC | last 4 frames | sharp | 400k | 3/3 | 99% [99-99] | 173 | 3 |
| R_row_stack8_actorcritic | 4x3 | front row (critic same) | SAC | last 8 frames | sharp | 400k | 3/3 | 74% [53-94] | 131 | 1 |
| R_row_stack8_gridcritic | 4x3 | front row | SAC | last 8 frames | sharp | 400k | 3/3 | 100% [99-100] | 175 | 3 |
| S_L1 | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 0% [0-0] | 5 | 0 |
| S_L2 | 5x3 | sensors 0,4 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 95% [91-96] | 159 | 4 |
| S_L4 | 5x3 | sensors 0,1,3,4 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 98% [97-99] | 162 | 5 |
| S_L5 | 5x3 | sensors 0,1,2,3,4 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 100% [100-100] | 166 | 5 |
| S_all15_none | 5x3 | all | SAC | none | sharp | 800k | 5/5 | 43% [4-62] | 74 | 1 |
| S_all15 | 5x3 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 100% [99-100] | 167 | 5 |
| T_L1 | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 0% [0-0] | 5 | 0 |
| T_L2 | 5x3 | sensors 0,4 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 60% [53-67] | 116 | 0 |
| T_L4 | 5x3 | sensors 0,1,3,4 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 96% [96-97] | 158 | 3 |
| T_L5 | 5x3 | sensors 0,1,2,3,4 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 99% [98-100] | 163 | 3 |
| T_all15 | 5x3 | all | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 88% [63-100] | 152 | 3 |
| W_L1act | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) + own wheel speeds | sharp | 800k | 5/5 | 24% [0-48] | 44 | 0 |
| X_L1actdir | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) + own wheel speeds + direction flag | sharp | 800k | 5/5 | 48% [24-74] | 80 | 0 |

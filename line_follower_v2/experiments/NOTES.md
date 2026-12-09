# LF2 experiment notes

Task: sharp square (`square_orig`), continuous wheel speeds.
"success" = share of 396 test starts (every point, both directions, both colours) still
collecting coins at the end of 600 steps with at least 2 laps' worth. "score" = coins per 200 steps.

## 2026-11-28 01:47 (early, mostly 1 seed)
| run | final success | best success | final score |
|---|---|---|---|
| TD3, no memory | 0.17 | 0.51 | 30 |
| TD3, stack 4 | 1.00 | 1.00 | 190 |
| DDPG, no memory | 0.45 | 0.50 | 89 |
| SAC, no memory | 0.54 | 0.61 | 88 |
| DDPG with v1 settings (running) | 0.45 | 0.50 | 78 |

Unfinished: SAC stack4 / fade50 at 0.75, TD3 fade50 at 0.42, TD3 stack8 just started.
Not enough seeds for any conclusion yet.
Queue reordered so TD3 seeds 2-3 for none / stack / fade run first.

## 02:17 sharp square, final success per seed
| run | seeds | mean | range | seeds >= 95% |
|---|---|---|---|---|
| TD3, no memory | 3 | 0.43 | 0.17-0.61 | 0 |
| TD3, stack 4 | 3 | 0.91 | 0.73-1.00 | 2 |
| TD3, stack 8 | 1 | 0.75 | | 0 |
| TD3, fade 0.5 | 1 done | 0.35 | | 0 |
| TD3, stack 2 (unfinished) | 3 | 0.66 | 0.50-0.75 | 0 |
| SAC, none / stack 4 / fade 0.5 | 1 | 0.54 / 0.83 / 1.00 | | |
| DDPG, none | 1 | 0.45 | | |

- Stack 4 fixes the sharp square in TD3 (all 400k steps, same settings as no memory).
- Fading 0.5 is bad with TD3 and perfect with SAC on one seed: needs more seeds before saying anything.
- Condition for RNN met, so queued: TD3 rnn k=4/8 (3 seeds), gru k=4/8 (1 seed).
- Queued controls for "was it only memory?": no memory with 3x training, and with bigger net.
- Queued split-colour `square`: TD3 and SAC, none / stack 4 / fade 0.5.

## 02:55 sharp square, TD3, 400k steps, 3 seeds each (final success, mean [range])
none 0.43 [0.17-0.61] | stack2 0.68 [0.50-0.79] | stack4 0.91 [0.73-1.00] | stack8 0.70 [0.61-0.75]
fade0.5 0.53 [0.35-0.74] | fade0.75 0.77 [0.69-0.90]
DDPG with the repo's v1 settings (1 seed): 0.50.

- TD3 + vanilla RNN runs were broken: actor output pinned at (1, 1), 100% saturated, score 5
  for 200k steps. A training failure, not evidence about RNN memory. Runs stopped
  (logs kept in runs/C_*). Fix: `--actor-reg` (default 0 = old behaviour). In an 80k-step test
  the actor un-stuck (success 0.25 at reg 0.02, one seed).
- Open question: do some TD3 no-memory failures also come from saturation? Queued G runs:
  TD3 with the fix, none vs stack4, 3 seeds. Needed before claiming "memory alone fixed it".
- Also queued: SAC rnn, remaining SAC seeds, split track, longer/bigger no-memory controls.

## 03:17
Saturation check (TD3 with actor penalty 0.02): none 0.34 [0.25-0.42] (3 seeds), stack4 0.72 / 0.56
(2 done). Memory still ahead with the fix. The penalty itself hurts (scores about half: slower
driving), so keep the plain-TD3 numbers as the main comparison.

Failure pattern (final.json, success split by driving direction):
- B_ddpg_none_s1 0.89 / 0.00, B_ddpgv1_s1 0.99 / 0.00: one way round works, the other never.
- B_td3_fade50 s1 0.71 / 0.00, s3 0.00 / 0.98.
- B_td3_stack4 s1, s3: 1.00 / 1.00 (both directions, both colours).
- Not every failure is by direction: B_td3_none_s2 is 0.50 / 0.50 by direction but 1.00 / 0.00
  by colour. So failures come as whole direction/colour cases.

RNN with SAC / fixed TD3 (unfinished): three of four at 0.50 early, one at 0 after 1 min.
Added D_td3stack4_long (3 seeds) as the matched control for D_td3none_long.

## 03:47
- G finished (TD3 + actor penalty, 3 seeds): none 0.34 [0.25-0.42], stack4 0.68 [0.56-0.75].
- Recurrent nets learn the sharp square (1 seed each, only the first finished):
  TD3+penalty rnn4 1.00 (final, but slow: score 95), SAC rnn8 1.00 (score 175, unfinished),
  SAC rnn4 0.74 (unfinished), TD3+penalty rnn8 0.50 (unfinished).
- SAC stack4 seed 2 at 0.00 so far (unfinished); SAC fade50 two seeds 0.75 mean.
- Queue reordered: SAC seeds, split track and RNN seed 2 before the extra variants.

## 04:17 sharp square, 400k steps
| SAC | seeds | mean final success | detail |
|---|---|---|---|
| fade 0.5 (12 inputs) | 3, all done | **1.00** | all three 1.00, score 168-179, same inputs count as no memory |
| stack 4 | 3 (2 done) | 0.79 | 0.53-1.00 |
| none | 3 (2 done) | 0.64 | 0.41-0.96 (unfinished one at the high end) |
| rnn 8 / rnn 4 | 1 | 1.00 / 0.74 | |

- Strongest result so far: SAC + fading sum. TD3 with the same fading sum is only 0.53, so the
  algorithm matters, not memory type alone.
- Split square: first three TD3 runs unfinished (stack4 0.38, none 0.01, fade50 0.00 after 2 min).
- Added SAC none / fade50 seeds 4-5; dropped DDPG-v1 seed 3 (an hour per run).

## 04:47
Sharp square, SAC, 3 seeds all done: fade50 1.00 | stack4 0.79 [0.53-1.00] | none 0.64 [0.41-0.96].
RNN: SAC rnn8 1.00 (1 seed); TD3+penalty rnn4/rnn8 and SAC rnn4 mixed, second seeds unfinished.

Split-colour square (`square`), 600k steps, seed 1:
| | none | stack 4 | fade 0.5 |
|---|---|---|---|
| SAC | 0.41 | 1.00 (unfinished) | 0.86 (unfinished, best 0.97) |
| TD3 | 0.13 | 0.48 | 0.47 |
Memory helps on the split track too; one seed only. LF1 reported this track type as failed.
Added split rounded square (SAC none/fade/stack, 2 seeds) and SAC rnn8 on split square.
Dropped some extra DDPG and SAC stack2/8 seeds to fit the night.

## 05:17
Split square, 600k steps, SAC seed 1 finished: stack4 1.00 | fade50 0.97 | none 0.41.
TD3 two seeds: stack4 0.49 | fade50 0.45 | none 0.20.
RNN on sharp square, 2 seeds: SAC rnn8 1.00 (second unfinished) | SAC rnn4 0.87 |
TD3+penalty rnn4 0.88, rnn8 0.75 (both slow drivers, score ~80 vs ~175 for SAC).
Reordered: split seed 2, SAC seeds 4-5, then no-memory bigger-net controls (added SAC version).

## 05:47
Split square, 2 seeds: TD3 finished: none 0.22 | stack4 0.49 | fade50 0.60.
SAC (seed 2 unfinished): none 0.39 | stack4 0.99 | fade50 0.67 (seed 2 at 0.37 so far).
Sharp square: SAC rnn4 2 seeds 0.87, rnn8 1.00. SAC fade50 seed 4 at 0.75 so far
(seeds 1-3 were 1.00).

## 06:17
- Sharp square, SAC fading 0.5: **5 of 5 seeds at 1.00** (score ~175). SAC no memory: 0.57 mean,
  range 0.25-0.96 (4 done).
- Split square, SAC, 2 seeds done: stack4 1.00 | fade50 0.94 | none 0.25.
- RNN 8 on sharp square: 2 of 2 at 1.00.
- Bigger-net no-memory control (TD3) running: 0.45 so far, same as small net.
- New tools: `plots.py` (charts into media/), `render.py` (video drawn by the original gym env,
  with a fading-memory panel). Test render: SAC fade s1 collected 176 coins in the original env
  over 200 steps, in line with its simulator score.

## 06:47 controls: is it really memory?
Sharp square, no memory:
- TD3 small 0.43 | TD3 bigger net (3x128) 0.50 [0.21-0.79], 3 seeds done
- SAC small 0.55 (5 seeds done) | SAC bigger net 0.52 so far (3 unfinished)
- TD3 with 3x training: 0.07 so far (1 seed, unfinished, best 0.49)
With memory: SAC fade50 1.00 (5 seeds). TD3 stack4 with 3x training 1.00 (1 seed, unfinished).
So far a bigger network does not close the gap; longer training not yet settled.

## 07:17
- Correction to 06:47: no-memory controls improve more than first seen. SAC bigger net 0.69
  (0.71, 0.89 done; third unfinished), TD3 3x training 0.76 (1 seed). Still below memory.
- Split rounded square, SAC seed 1 (unfinished): stack4 1.00, fade50 1.00, none 0.67.
- Watched frame sheets of two
  no-memory failures: dithers at a corner; on split track stuck at the colour border.

## 07:41 queue finished, wrap-up (user asked to wrap up at 07:28)
- Check-in cron deleted. Pending runs dropped; `plan_full.txt` keeps the full list.
- H_split_sac_rnn8_s1 stopped early (not a result).
- Split rounded square, SAC, 1 seed: none 0.83 | stack4 0.98 | fade50 0.94.
- SAC no memory, bigger net, 3 seeds: 0.69 [0.46-0.89].
- TD3+penalty rnn4, 3 seeds: 0.92 (slow driver, score 87).
- RNN note: window of 4/8 frames, hidden state reset every step. Carried-state RNN not tested.

## ss base queue finished (copied back), all SAC
Sharp square: stack8 1.00 (3) | fade75 0.77 (3, 0.32-1.00) | multifade 1.00 (5) |
carried GRU 1.00 (5) | carried RNN 1.00 (5).
Split square (3 seeds each): none 0.31 | stack4 1.00 | stack8 0.99 | rnn8 window 0.98 |
multifade 0.97 | carried RNN 0.97 | fade50 0.96 | carried GRU 0.94.
Mean steps to 95%, sharp: multifade 67k | carried RNN 80k | stack8 93k | carried GRU 160k |
fade50 173k. Single-row (R) queue still pending.

## Single-row queue (R) finished: 30/30
Front row = 4 sensors. 3 seeds, 400k, SAC, square_orig.

| memory (actor sees 1 row) | critic sees full grid | critic sees 1 row |
|---|---|---|
| none | 42% | 24% |
| fading 0.5 | 92% | 61% |
| two fading sums (0.5, 0.8) | 99% | 78% |
| last 4 frames | 99% | 39% |
| last 8 frames | 100% | 74% |

Grid critic beat row critic in 14/15 same-seed pairs (loss: no memory, seed 3).

## GPU benchmark on ss (RTX 4500 Ada), 13:39, machine loaded ~22
SAC updates/s, CPU 1 thread vs GPU (width, batch): 64,128: 145 vs 78 | 256,128: 74 vs 77 |
256,1024: 24 vs 73 | 1024,1024: 2.7 vs 74. Acting (16 states) GPU ~2x slower up to width 256.
GPU numbers likely pessimistic (overloaded host). Benchmark files and GPU venv deleted.
Threads (idle, 2 parallel runs): 1 thread 1244 steps/s per run, 6: 901, 12: 618.

## Sensor ladder (5x3, critic 15, two fading sums, SAC, 800k), all 45 done
```
group            n  final%(min-max)  tail%  best%  score  reach95  steps95k  AUC%  actor_params
N_d1             3  100 (100-100)   100   100    166  3/3      107    95  2244
N_d3             3   98 ( 96- 99)    99   100    164  3/3       80    96  10564
N_w16            3   82 ( 50- 99)    80    85    137  2/3      347    70  836
N_w256           3  100 (100-100)   100   100    168  3/3       80    93  74756
S_L1             5    0 (  0-  0)     0     0      5  0/5      nan     0  4612
S_L2             5   95 ( 91- 96)    94    96    159  4/5      333    88  4740
S_L4             5   98 ( 97- 99)    98    99    162  5/5      213    90  4996
S_L5             5  100 (100-100)    99   100    166  5/5       53    98  5124
S_all15          5  100 ( 99-100)   100   100    167  5/5      160    94  6404
S_all15_none     5   43 (  4- 62)    47    73     74  1/5      746    38  5444
T_L1             3    0 (  0-  0)     0     0      5  0/3      nan     0  4612
T_L2             3   60 ( 53- 67)    60    71    116  0/3      nan    47  4740
T_L4             3   96 ( 96- 97)    94    98    158  3/3      293    83  4996
T_L5             3   99 ( 98-100)   100   100    163  3/3      133    94  5124
T_all15          3   88 ( 63-100)    97   100    152  3/3      107    91  6404
```
Sharp n=5, split n=3. L1: sharp cars drive nearly straight at high speed and leave the track.
Sim bug fixed before these runs: wheelbase = car width (100 for 5 across).
Size sweep: 2x16 worse; 1x64 / 2x256 / 3x64 all solve. Smaller sizes (32x2, 32x1, 16x1) launched 14:44.


# experiments

Run everything from this folder. Most scripts have a docstring at the top with how to call them.

- `reproduce.py` re-runs the experiments from the video, by name (`python reproduce.py list`)
- `sim.py` the world: a fast NumPy copy of the car, sensors and coins (`verify.py` checks it against the original env)
- `train.py` trains one agent (DDPG, TD3 or SAC) with a memory: `none`, `stack`, `fade` or `multifade`
- `train_rnn.py` the same with a recurrent memory (RNN or GRU)
- `status.py`, `plots.py`, `case_curves.py` tables and charts of your runs
- `record.py` saves what a trained car does into an `.npz`; `render.py` and `plot_laps.py` turn that into a video or a plot
- `test_tracks.py` how the cars do on tracks they never saw
- `make_tracks.py` makes the extra tracks (into `../tracks/`), which `test_tracks.py` then uses
- `NOTES.md` my notes while the runs were going
- `paper/` the write-up (`LF2 paper.md`), its figures, and the scripts that draw them from a `runs/` folder (mine are not included, so they redraw your runs)
- `runs/` where your runs go (empty at first)

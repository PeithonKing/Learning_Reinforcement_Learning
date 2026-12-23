"""Fit HitModels to the collected shots and report how well they rank good moments above bad ones.

    python train_aim.py --out aim.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aim import FEATURES, HitModel

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="shots")
parser.add_argument("--drop-track", type=int, help="leave out shots from this collector track (0 was Messy Pond)")
parser.add_argument("--out", default="aim.pt")
parser.add_argument("--models", type=int, default=5)
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--hidden", type=int, default=128)
args = parser.parse_args()

parts = []
for path in sorted(Path(args.data).glob("*.npz")):
    try:
        z = np.load(path)
        part = {k: z[k] for k in z.files}
        if not path.name.startswith("v2_"):  # older files measured swatter swings differently
            part = {k: v[part["x"][:, 3] < 0.5] for k, v in part.items()}
        part.setdefault("back", np.zeros(len(part["y"]), bool))
        if args.drop_track is not None:
            part = {k: v[part["track"] != args.drop_track] for k, v in part.items()}
        parts.append(part)
    except Exception:  # a file still being written
        pass
x, y, seed, ours, back = (np.concatenate([p[k] for p in parts]) for k in ("x", "y", "seed", "ours", "back"))
assert x.shape[1] == FEATURES
swatter = x[:, 3] > 0.5
swats_per_swing = float(y[swatter].mean()) if swatter.any() else 0.0
# a swing can swat several karts: its target is the number swatted (capped at 3) divided by 3
y = np.where(swatter, np.minimum(y, 3) / 3, y).astype(np.float32)
x = np.concatenate([x, ~ours[:, None], back[:, None]], 1).astype(np.float32)  # game AI shot, thrown backwards
held_out = seed % 10 == 0  # whole races kept aside
measured = held_out & ours  # judged on our own shots only, the ones the model will decide about
device = "cuda"
train_x, train_y = torch.from_numpy(x[~held_out]).to(device), torch.from_numpy(y[~held_out]).to(device)
test_x, test_y = torch.from_numpy(x[measured]).to(device), y[measured]
kinds = {"cake": 1, "bowling": 2, "swatter": 3}  # feature columns


def auc(score, label):
    hit = label > 0
    ranks = np.empty(len(score))
    ranks[np.argsort(score)] = np.arange(1, len(score) + 1)
    n, m = hit.sum(), (~hit).sum()
    return (ranks[hit].sum() - n * (n + 1) / 2) / max(n * m, 1)


saved, chances = [], []
for index in range(args.models):
    torch.manual_seed(index)
    model = HitModel(args.hidden).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)
    best_loss, best_state = 1e9, None
    for epoch in range(args.epochs):
        model.train()
        for batch in torch.randperm(len(train_x), device=device).split(512):
            loss = F.binary_cross_entropy_with_logits(model(train_x[batch]), train_y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            test_loss = float(F.binary_cross_entropy_with_logits(model(test_x), torch.from_numpy(test_y).to(device)))
        if test_loss < best_loss:
            best_loss, best_state = test_loss, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        chances.append(torch.sigmoid(model(test_x)).cpu().numpy())
    saved.append(best_state)
torch.save({"models": saved, "hidden": args.hidden, "samples": len(x)}, args.out)
chance = np.mean(chances, 0)
print(f"R samples {len(x)} of them ours {ours.sum()} held out ours {measured.sum()} AUC {auc(chance, test_y):.3f} swats per swing {swats_per_swing:.2f} "
      "(swatter numbers below are expected swats / 3)")
for name, column in kinds.items():
    mask = x[measured][:, column] > 0.5
    if mask.sum() < 50:
        continue
    order = np.argsort(-chance[mask])
    label = test_y[mask][order]
    tops = "  ".join(f"best {int(f * 100)}%: {label[:max(int(f * len(label)), 1)].mean():.2f} (p>={chance[mask][order][max(int(f * len(label)), 1) - 1]:.2f})"
                     for f in (0.5, 0.25, 0.1, 0.05))
    print(f"R {name:8} n {mask.sum():6} AUC {auc(chance[mask], test_y[mask]):.3f} all shots {label.mean():.2f}  {tops}")

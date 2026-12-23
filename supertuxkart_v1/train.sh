#!/bin/bash
# The training recipe: 45 min alone on the track, then 78 min in races against the strongest AI.
#     bash train.sh ravenbridge_mansion ravenbridge
# Training is limited by wall-clock time and uses parallel actors, so a rerun gives a similar driver,
# not an identical one. Needs about 10 CPU cores and a GPU.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY=${PY:-python}
track=$1
name=$2
common="--memory none --kart pidgin --track $track --reward squared --hidden 512 --batch 2048 --buffer 2000000 --actors 8 --steps 500000000"
$PY train.py --name ${name}_solo --task pro_solo --hours 0.75 --eval-every 300 --eval-episodes 16 $common
$PY train.py --name ${name}_race --task pro_race --difficulty 3 --hours 1.3 --eval-every 600 --eval-episodes 32 \
    --resume runs/${name}_solo/learner.pt $common
mkdir -p weights
cp runs/${name}_race/best.pt weights/${name}_driver.pt

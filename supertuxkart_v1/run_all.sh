#!/bin/bash
# Every number quoted in the video, from the released weights. Finished files are skipped.
#     bash run_all.sh          (PROCS=16 bash run_all.sh to use more cores)
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY=${PY:-python}
PROCS=${PROCS:-8}
RB=weights/ravenbridge_driver.pt
# track name in the game : file name of its driver
TRACKS="messy-pond:pond ravenbridge_mansion:ravenbridge abyss:abyss volcano_island:volcano lighthouse:lighthouse scotland:nessie"

run() {                       # run NAME evaluate.py-arguments...
    local out=results/$1.json; shift
    [ -f "$out" ] || $PY evaluate.py "$@" --procs "$PROCS" --out "$out"
}

# E1. Six tracks, 240 races each against the strongest AI: our driver, and the game's AI in our seat
for pair in $TRACKS; do
    track=${pair%:*}; name=${pair#*:}
    run race_${name}_ours race --track $track --driver weights/${name}_driver.pt
    run race_${name}_ai race --track $track --ai
done

# E2. The shooting experiment on Ravenbridge, same 240 races (fires at once = E1)
run race_ravenbridge_model race --track ravenbridge_mansion --driver $RB --aim weights/aim.pt
run race_ravenbridge_wait race --track ravenbridge_mansion --driver $RB --aim weights/aim.pt --wait

# E3. Alone on each track, 20 seeds
for pair in $TRACKS; do
    track=${pair%:*}; name=${pair#*:}
    run solo_${name}_ours solo --track $track --driver weights/${name}_driver.pt
    run solo_${name}_ai solo --track $track --ai
done

# E4. Every driver on every other track, 96 races each
for pair in $TRACKS; do
    track=${pair%:*}; name=${pair#*:}
    for other in $TRACKS; do
        driver=${other#*:}
        [ $driver = $name ] || run cross_${driver}_on_${name} race --track $track --driver weights/${driver}_driver.pt --seeds 70000 70096
    done
done

$PY evaluate.py report results/*.json | tee results/summary.txt

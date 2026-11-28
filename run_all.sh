#!/usr/bin/env bash
# Runs every condition x seed, two jobs at a time (one CPU thread each).
#   ./run_all.sh            -> standard regime (default PyTorch init)
#   ./run_all.sh stress     -> stress regime (DCGAN init)
cd "$(dirname "$0")"
mkdir -p logs
suffix=""; [ "$1" = "stress" ] && suffix="_stress"
jobs=()
for seed in 0 1 2; do for run in ns hinge hinge_r1 ns_r1; do jobs+=("$run$suffix $seed"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P 2 -L 1 bash -c 'python gan.py --run $0 --seed $1 > logs/$0_s$1.log 2>&1'

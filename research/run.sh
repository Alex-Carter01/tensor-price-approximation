#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1
mkdir -p repro
(cd repro && python ../v1/train.py && python ../v1/digits.py) >repro/log
pids=()
for family in pair triple; do
  for rank in 2 4; do
    for tree in 0 1; do
      python experiment.py "$family" "$rank" "$tree" &
      pids+=("$!")
    done
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
python placement.py
python verify.py >results.txt
python bounds.py >>results.txt
python test_local.py >>results.txt
python extension.py >extension.txt
python peel.py >peel.txt
python figures.py

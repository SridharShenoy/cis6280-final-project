#!/bin/zsh
# Run goal-planner configs one after another and log each exact command.
# usage: zsh scripts/queue.sh OUT_DIR SCENES "SEEDS" CONFIG_JSON...
out=$1 scenes=$2 seeds=$3; shift 3
mkdir -p $out
for cfg in "$@"; do
  cmd=(.venv/bin/python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt
       --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz
       --scenes $scenes --sample-seeds ${=seeds} --device mps --workers 4 --battery 30 60 --configs $cfg --out-dir $out)
  print -r -- "$(date '+%F %T') ${(j: :)${(q)cmd}}" >> $out/commands.txt
  $cmd >> $out/log.txt 2>&1 || print "FAILED $cfg" >> $out/log.txt
done

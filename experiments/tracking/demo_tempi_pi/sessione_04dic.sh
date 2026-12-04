#!/usr/bin/env bash
set -uo pipefail
cd ~/Desktop/yoloeval; M=$PWD; PY=$M/.venv/bin/python; D=$M/data/air-detection/all; E=experiments/pruning/maschere_lr
X="model=yolo26 model.width=0.1875 model.depth=D101 strategy=pit_latency target=rpi5_640 logging=local strategy.search.nas.optimizer=SGD strategy.search.nas.lr0=0.01 strategy.search.regularizer.strength=2 strategy.search.pit.latency.estimator=best strategy.search.nas.lrf=0.01 strategy.search.nas.cos_lr=true strategy.search.pit.select=last strategy.search.pit.temperature=0.1 +strategy.search.save_period=1 artifacts_dir=$M/artifacts dataset.local_path=$D pretrain_dataset.local_path=$D target.lut_dir=$M/artifacts/lut/rpi5"
export PYTHONPATH=$HOME/Desktop/yolopit
for s in 1 2; do
  echo "$(date '+%H:%M') potata seed $s"
  flock runs/.pi.lock bash -c "for st in export benchmark; do $PY run.py stage=\$st $X finetune=scratch finetune.seed=$s results_dir=$M/$E/results || exit 1; done" > $E/runs/pi_temp_seed$s.log 2>&1 || echo "  FALLITA seed $s"
done
unset PYTHONPATH
echo "$(date '+%H:%M') demo"
flock runs/.pi.lock experiments/tracking/demo_tempi_pi/rifai.sh > experiments/tracking/demo_tempi_pi/results/rifai.log 2>&1 || echo "  FALLITA demo"
echo "$(date '+%H:%M') fine"

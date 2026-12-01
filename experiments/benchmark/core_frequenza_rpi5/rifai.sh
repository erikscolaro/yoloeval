#!/usr/bin/env bash
# Core e frequenza sul Pi 5: latenza OpenVINO fp16 (3 ripetizioni) di P- a 640x640, S- a 640x640 e S- a 256x256, con
# 1, 2, 4 core (potenze di due) e frequenza low 1,5 GHz (powersave), mid 2,0 GHz (userspace), max 2,4 GHz
# (performance), dai profili di conf/hardware/rpi5.yaml. Senza overclock: c'e' gia' experiments/benchmark/overclock_rpi5.
# Solo latenza: la mAP non dipende da core e frequenza (eval.map_on_target=false).
#   tmux new -d -s pi-misure experiments/misure_pi_01dic.sh
#   tail -f experiments/benchmark/core_frequenza_rpi5/runs/avanzamento.log
set -uo pipefail
cd "$(dirname "$0")/../../.."
M=$PWD; PY=$M/.venv/bin/python; E=experiments/benchmark/core_frequenza_rpi5
D=$M/data/air-detection/all; mkdir -p $E/runs $E/results
O="target=rpi5_640 dataset.local_path=$D pretrain_dataset.local_path=$D results_dir=$M/$E/results logging=local
   retry_failed=true eval.map_on_target=false quantization=fp16 backend=openvino"
for c in "p- 0.125 640" "s- 0.5 640" "s- 0.5 crop256"; do read -r n w dep <<< "$c"; L=$E/runs/${n}_$dep.log
  A="model=yolo26 model.width=$w model.depth=D101 $([[ $dep == 640 ]] || echo deploy=$dep) $O"
  echo "$(date '+%d/%m %H:%M') $c" >> $E/runs/avanzamento.log
  $PY run.py stage=export $A > $L 2>&1 &&
    flock $M/runs/.pi.lock $PY run.py -m stage=benchmark rep=0,1,2 freq_target=low,mid,max \
      compute_target=cpu_1,cpu_2,cpu_4 $A hydra.sweep.dir=$E/runs/multirun/${n}_$dep >> $L 2>&1 ||
    echo "  FALLITA, vedi $L" >> $E/runs/avanzamento.log
done
echo "$(date '+%d/%m %H:%M') fine" >> $E/runs/avanzamento.log

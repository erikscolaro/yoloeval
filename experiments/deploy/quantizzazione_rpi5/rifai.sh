#!/usr/bin/env bash
# Quantizzazione sul Pi 5: P-, N-, S- a 640x640 e S- a 256x256 (crop del tracker), ciascuno in OpenVINO fp32, fp16,
# int8 NNCF e onnxruntime int8 (int8: solo Conv/Gemm/MatMul; int8_full: tutto tranne la coda della testa).
# Latenza: 3 ripetizioni, 4 core, 2,4 GHz performance (target rpi5_640), con gli strumenti C++ (benchmark_app,
# onnxruntime_perf_test). mAP sul val misurata sul Pi solo per fp16 a 640 (dipende da ARM); fp32, int8 e S- a 256 sulla
# workstation con lo stesso artefatto (S- a 256 sul fotogramma intero e' solo indicativa). L'int8 era sul Pi: il
# 01/12 la mAP di Ultralytics di P- int8 OpenVINO ha girato oltre 2 h contro 5 min dell'fp16, fermata e spostata.
# Pesi seed 0 della griglia: P- e7d00a5f, N- 2fb456ee, S- 21d2b4bd. Una cella che fallisce (anche il riavvio del Pi
# con onnxruntime int8 su N-) si annota e si passa alla successiva.
#   tmux new -d -s pi-misure experiments/misure_pi_01dic.sh
#   tail -f experiments/deploy/quantizzazione_rpi5/runs/avanzamento.log
set -uo pipefail
cd "$(dirname "$0")/../../.."
M=$PWD; PY=$M/.venv/bin/python; E=experiments/deploy/quantizzazione_rpi5
D=$M/data/air-detection/all; mkdir -p $E/runs $E/results
O="target=rpi5_640 dataset.local_path=$D pretrain_dataset.local_path=$D results_dir=$M/$E/results logging=local
   retry_failed=true"
MOD=("p- 0.125" "n- 0.25" "s- 0.5")
CELLE=()
for m in "${MOD[@]}"; do for qb in "fp32 openvino" "fp16 openvino" "int8 openvino" "int8 onnxruntime" "int8_full onnxruntime"; do
  CELLE+=("$m 640 $qb"); done; done
for qb in "fp32 openvino" "fp16 openvino" "int8 openvino" "int8 onnxruntime" "int8_full onnxruntime"; do
  CELLE+=("s- 0.5 crop256 $qb"); done
for c in "${CELLE[@]}"; do read -r n w dep q b <<< "$c"; L=$E/runs/${n}_${dep}_${q}_$b.log
  # onnxruntime int8 su N- e S- fa riavviare il Pi a ogni ripetizione (16/11 e 01/12, 3 su 3): saltate
  [[ $b == onnxruntime && $n != p- ]] && { echo "$(date '+%d/%m %H:%M') $c SALTATA (riavvio del Pi)" >> $E/runs/avanzamento.log; continue; }
  sul_pi=false; [[ $q == fp16 && $dep == 640 ]] && sul_pi=true
  A="model=yolo26 model.width=$w model.depth=D101 $([[ $dep == 640 ]] || echo deploy=$dep) quantization=$q backend=$b eval.map_on_target=$sul_pi $O"
  echo "$(date '+%d/%m %H:%M') $c" >> $E/runs/avanzamento.log
  $PY run.py stage=export $A > $L 2>&1 &&
    flock $M/runs/.pi.lock $PY run.py -m stage=benchmark rep=0,1,2 $A \
      hydra.sweep.dir=$E/runs/multirun/${n}_${dep}_${q}_$b >> $L 2>&1 || echo "  FALLITA, vedi $L" >> $E/runs/avanzamento.log
done
echo "$(date '+%d/%m %H:%M') fine" >> $E/runs/avanzamento.log

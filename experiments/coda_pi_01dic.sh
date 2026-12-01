#!/usr/bin/env bash
# Coda sul Pi del 01/12/2026, dopo experiments/misure_pi_01dic.sh e il pre a 640x512 (dopo_misure_01dic.sh):
# 1) caricamento, cambio e memoria con i modelli del deploy (P- a 640, S- a crop 256), per il cap. 10 della tesi;
# 2) dati della scheda per il cap. 3 (RAM, cache, istruzioni, versioni). Gira in tmux.
cd "$(dirname "$0")/.."
LOG=experiments/deploy/quantizzazione_rpi5/runs/avanzamento.log
while pgrep -f "bash experiments/misure_pi_01dic.sh" >/dev/null || pgrep -f "modelli_budget_per_ingresso/dopo_misure_01dic.sh" >/dev/null; do sleep 60; done
echo "$(date '+%d/%m %H:%M') coda: carico e cambio con P- 640 e S- crop 256" >> $LOG
SCAN=yolo26w0.125_D101_e7d00a5f_640_fp16_openvino_aarch64/yolo26w0.125_D101_fp16_openvino_model/best.xml \
TRACK=yolo26w0.5_D101_21d2b4bd_crop256_fp16_openvino_aarch64/yolo26w0.5_D101_fp16_openvino_model/best.xml \
SS=640x640 OUT=results/carico_cambio_p-640_s-crop256.jsonl \
  experiments/latenza/modelli_carico_e_cambio/rifai.sh || echo "  FALLITA carico e cambio" >> $LOG
echo "$(date '+%d/%m %H:%M') coda: dati della scheda" >> $LOG
flock runs/.pi.lock ssh rpi5 'cat /proc/device-tree/model; echo; free -m; lscpu; grep -m1 Features /proc/cpuinfo; uname -a;
  /home/bench/bench/.venv/bin/python -c "import openvino, onnxruntime; print(\"openvino\", openvino.__version__, \"onnxruntime\", onnxruntime.__version__)";
  ls /home/bench/bench/ncnn* -d 2>/dev/null; (cd /home/bench/bench/ncnn* 2>/dev/null && git describe --tags 2>/dev/null)' \
  > experiments/benchmark/scheda_rpi5_01dic.txt 2>&1
echo "$(date '+%d/%m %H:%M') coda finita" >> $LOG

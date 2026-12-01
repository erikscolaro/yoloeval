#!/bin/bash
# Piano notturno della workstation (vincolo del 01/12/2026: dalle 9 alle 17 niente calcolo, la macchina e' del collega).
# Due code in parallelo: S- (0.5 D101) seed 1 poi 2, e la potata con temperatura (ricerca 51f642f1, da zero) seed 1 poi 2.
# Non lo lancia nessuno a mano: lo avvia il timer creato da installa_notte.sh, dentro il servizio notte-seed;
# i timer notte-pausa (9:00) e notte-riprendi (17:00) congelano e scongelano tutto il servizio (cgroup freezer).
set -u
cd ~/Desktop/yoloeval
D=experiments/train/seed_conferma; M=$PWD; PY=$M/.venv/bin/python
mkdir -p $D/runs
L=$D/runs/notte.log
log() { echo "$(date '+%d/%m %H:%M') $*" >> $L; }

s_meno() {
  local f=$D/runs/train_S-_seed$1_$(date +%Y%m%d_%H%M).log
  $PY run.py stage=train model=yolo26 model.width=0.5 model.depth=D101 train=default train.seed=$1 > $f 2>&1 < /dev/null
  log "fine S- seed $1 (exit $?)"
}

potata() {   # stessa catena di experiments/pruning/maschere_lr/rifai_temp.sh: la ricerca 51f642f1 e' in cache
  local f=$D/runs/train_potata51f642f1_seed$1_$(date +%Y%m%d_%H%M).log A=$M/data/air-detection/all
  PYTHONPATH=$HOME/Desktop/yolopit $PY run.py stage=finetune model=yolo26 model.width=0.1875 model.depth=D101 \
    strategy=pit_latency target=rpi5_640 logging=local strategy.search.nas.optimizer=SGD strategy.search.nas.lr0=0.01 \
    strategy.search.regularizer.strength=2 strategy.search.pit.latency.estimator=best strategy.search.nas.lrf=0.01 \
    strategy.search.nas.cos_lr=true strategy.search.pit.select=last strategy.search.pit.temperature=0.1 \
    +strategy.search.save_period=1 artifacts_dir=$M/artifacts dataset.local_path=$A pretrain_dataset.local_path=$A \
    target.lut_dir=$M/artifacts/lut/rpi5 finetune=scratch finetune.seed=$1 > $f 2>&1 < /dev/null
  log "fine potata seed $1 (exit $?)"
}

log "inizio"
( s_meno 1; s_meno 2 ) &
( potata 1; potata 2 ) &
wait
log "fine di tutto: tolgo i timer di pausa e ripresa"
systemctl --user stop notte-pausa.timer notte-riprendi.timer

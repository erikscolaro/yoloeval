#!/bin/bash
# Seed 1 e 2 delle baseline dei confronti finali (masterplan 2e, scelta 8): P- (0.125 D101) e P (yolo26p, D126).
# Ricetta default, 300 epoche; il seed 0 c'è già (e7d00a5f, 59d8534a). Tre training in parallelo, il quarto parte
# appena se ne libera uno. Un log per run in runs/.
set -u
cd ~/Desktop/yoloeval
D=experiments/train/seed_conferma
mkdir -p $D/runs
t() {
  L=$D/runs/train_$1_seed$2_$(date +%Y%m%d_%H%M).log
  if [ "$1" = P ]; then m="model=yolo26p"; else m="model=yolo26 model.width=0.125 model.depth=D101"; fi
  .venv/bin/python run.py stage=train $m train=default train.seed=$2 > $L 2>&1 < /dev/null
  echo "$(date '+%d/%m %H:%M') fine $1 seed $2 (exit $?)"
}
export -f t; export D
echo "$(date '+%d/%m %H:%M') inizio"
printf '%s\n' "P- 1" "P- 2" "P 1" "P 2" | xargs -P 3 -L 1 bash -c 't $0 $1'
echo "$(date '+%d/%m %H:%M') fine"

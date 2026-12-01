#!/usr/bin/env bash
# Misure sul Pi del 01/12/2026, una dopo l'altra: quantizzazione, poi core e frequenza. Gira in tmux, indipendente
# da terminale:  tmux new -d -s pi-misure experiments/misure_pi_01dic.sh ; tmux attach -t pi-misure
cd "$(dirname "$0")/.."
experiments/deploy/quantizzazione_rpi5/rifai.sh
experiments/benchmark/core_frequenza_rpi5/rifai.sh
echo "Misure finite $(date '+%d/%m %H:%M'). Invio per chiudere."; read -r

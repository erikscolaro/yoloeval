#!/bin/bash
# Installa i tre timer di systemd --user per notte.sh (sopravvivono alla chiusura del terminale e al logout, grazie al linger;
# non a un riavvio della macchina). Uso: installa_notte.sh ["2026-12-01 18:00"]
# Stato:   systemctl --user list-timers 'notte-*'; systemctl --user status notte-seed; tail experiments/train/seed_conferma/runs/notte.log
# Fermare: systemctl --user stop notte-seed notte-pausa.timer notte-riprendi.timer notte-seed.timer
set -eu
cd ~/Desktop/yoloeval
S=$PWD/experiments/train/seed_conferma/notte.sh
systemd-run --user --unit=notte-seed --on-calendar="${1:-2026-12-01 18:00}" --timer-property=AccuracySec=1s \
  --working-directory=$PWD -p KillMode=control-group /bin/bash $S
systemd-run --user --unit=notte-pausa --on-calendar="*-*-* 09:00" --timer-property=AccuracySec=1s \
  /usr/bin/systemctl --user freeze notte-seed.service
systemd-run --user --unit=notte-riprendi --on-calendar="*-*-* 17:00" --timer-property=AccuracySec=1s \
  /usr/bin/systemctl --user thaw notte-seed.service
systemctl --user list-timers 'notte-*' --no-pager

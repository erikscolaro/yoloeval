#!/usr/bin/env bash
# Pre e post con 640x512 (01/12/2026): parte quando finisce experiments/misure_pi_01dic.sh, con il Pi riportato a 2,4 GHz.
cd "$(dirname "$0")/../../.."
while pgrep -f "bash experiments/misure_pi_01dic.sh" >/dev/null; do sleep 60; done
ssh rpi5 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo 2400000 | sudo -n tee $p/scaling_max_freq >/dev/null; done; cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq'
experiments/latenza/modelli_budget_per_ingresso/rifai.sh
echo "pre 640x512 finito $(date '+%d/%m %H:%M')" >> experiments/deploy/quantizzazione_rpi5/runs/avanzamento.log

#!/usr/bin/env bash
# Tempo per fotogramma della demo sul Pi 5 (tools/demo_pi.py --meta, preset F1 e F2 con rescan 0 e vote 0,95), un giro
# sui 49 video di val di Svanstrom a 640 (lista: data/tracking/val/V_*). Il campo "ms" di ogni riga e' il passo del
# tracker (CropTracker.step: preprocessing, P- o S-, Kalman), senza la lettura del video. Uscita: results/<modo>.jsonl.
#   flock runs/.pi.lock experiments/tracking/demo_tempi_pi/rifai.sh
set -euo pipefail
MODI=${MODI:-f2 f1}   # preset da misurare; stdin della demo resta aperto con un sleep staccato da ssh
cd "$(dirname "$0")/../../.."
E=experiments/tracking/demo_tempi_pi; R=/home/bench/bench/demo
scripts/demo_pi.sh prepara > $E/results/prepara.log 2>&1
scripts/demo_pi.sh fine || true
L=$(for d in data/tracking/val/V_*/; do v=$(basename "$d"); echo "${v%_s*}.mp4"; done | sort -u | tr '\n' ' ')
ssh rpi5 "rm -rf ~/Videos/demo640_val; mkdir ~/Videos/demo640_val; cd ~/Videos/demo640; for v in $L; do ln -s \$PWD/\$v ../demo640_val/; done; ls ../demo640_val | wc -l"
for m in $MODI; do
  ssh rpi5 "for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo -n tee \$f >/dev/null; done
            cd $R; exec ~/bench/.venv/bin/python demo_pi.py --scan modelli/scan/best.xml --track modelli/track/best.xml \
            --parametri parametri_$m.json --video ~/Videos/demo640_val --meta < <(sleep infinity </dev/null 2>/dev/null)" |
    .venv/bin/python -c '
import json, sys
out, primo, visti, prima = open(sys.argv[1], "w"), None, set(), None
for r in sys.stdin:
    d = json.loads(r)
    primo = primo or d["v"]
    if d["v"] == primo and prima not in (None, primo):
        break                                     # i video girano in cerchio: un giro solo
    visti.add(d["v"]); prima = d["v"]
    out.write(json.dumps({k: d[k] for k in ("v", "f", "m", "ms", "ntr")}) + "\n")
print(len(visti), "video", file=sys.stderr)' $E/results/$m.jsonl || true
  ssh rpi5 'pkill -f "[d]emo_pi.py"; for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo ondemand | sudo -n tee $f >/dev/null; done' || true
done

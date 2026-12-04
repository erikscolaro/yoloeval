"""Riassunto dei tempi per fotogramma della demo sul Pi (rifai.sh): per preset e stato (SCAN, TRACK) mediana, media, p99 e
massimo del passo del tracker, quota di TRACK e fps aggregati (1000 / media del passo). Il primo fotogramma del primo video
(compilazione e riscaldamento) resta fuori.
  .venv/bin/python experiments/tracking/demo_tempi_pi/riassunto.py      # results/riassunto.{json,txt}
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "results"


def stat(x):
    x = np.asarray(x, float)
    return {"n": len(x), "mediana": float(np.median(x)), "media": float(x.mean()), "p99": float(np.percentile(x, 99)),
            "max": float(x.max())}


out, righe = {}, []
for m in ("f2", "f1"):
    f = D / f"{m}.jsonl"
    if not f.exists():
        continue
    r = [json.loads(l) for l in f.read_text().splitlines()][1:]
    ms = {s: [d["ms"] for d in r if d["m"] == s] for s in ("SCAN", "TRACK")}
    tutti = [d["ms"] for d in r]
    out[m] = {s: stat(v) for s, v in ms.items() if v} | {"tutti": stat(tutti), "quota_track": len(ms["TRACK"]) / len(r),
                                                         "fps": 1000 / float(np.mean(tutti)), "video": len({d["v"] for d in r})}
    for s in ("SCAN", "TRACK", "tutti"):
        if s in out[m]:
            q = out[m][s]
            righe.append(f"{m} {s:5s} n {q['n']:5d}  mediana {q['mediana']:5.1f}  media {q['media']:5.1f}  "
                         f"p99 {q['p99']:5.1f}  max {q['max']:6.1f} ms")
    righe.append(f"{m} TRACK {out[m]['quota_track']:.1%}  fps aggregati {out[m]['fps']:.1f}  video {out[m]['video']}")
assert out, "nessun risultato: lanciare rifai.sh"
(D / "riassunto.json").write_text(json.dumps(out, indent=1))
(D / "riassunto.txt").write_text("\n".join(righe) + "\n")
print("\n".join(righe))

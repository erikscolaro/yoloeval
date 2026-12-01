"""Soglia di confidenza di deploy, scelta sul val prima di aprire il test (tesi, cap. 11, sec:ch11-soglia).

Per P- e S-: F1 di ogni classe alla soglia unica (massimo dell'F1 medio) e alla soglia ottima della classe.
Val di Ultralytics con nms=False (testa one-to-one), conf 0.001, come il val del training.
  .venv/bin/python experiments/test_finale/soglia_val.py
"""
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

R = Path(__file__).resolve().parents[2]
MOD = {"P-": "yolo26w0.125_D101_air_detection_all_e300_e7d00a5f", "S-": "yolo26w0.5_D101_air_detection_all_e300_21d2b4bd"}
out = {}
for sigla, d in MOD.items():
    m = YOLO(R / "artifacts/weights" / d / "best.pt").val(data=str(R / "data/air-detection/all/dataset.yaml"), imgsz=640,
                                                         batch=32, split="val", nms=False, conf=0.001, plots=False, verbose=False)
    px, f1 = np.asarray(m.box.px), np.asarray(m.box.f1_curve)  # f1: (classi, 1000) sulle soglie px
    i = int(f1.mean(0).argmax())
    res = {"soglia_unica": float(px[i]), "f1_medio_unica": float(f1.mean(0)[i]), "per_classe": {}}
    for k, c in enumerate(m.box.ap_class_index):
        j = int(f1[k].argmax())
        res["per_classe"][m.names[int(c)]] = {"f1_alla_unica": float(f1[k, i]), "soglia_propria": float(px[j]),
                                              "f1_alla_propria": float(f1[k, j])}
    res["f1_medio_proprie"] = float(np.mean([v["f1_alla_propria"] for v in res["per_classe"].values()]))
    out[sigla] = res
    print(sigla, json.dumps(res))
(R / "experiments/test_finale/results/soglia_val.json").write_text(json.dumps(out, indent=1))

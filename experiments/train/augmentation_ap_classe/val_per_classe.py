"""AP per classe sul val delle 5 varianti di augmentation di P (tesi, cap. 6, tab:ch6-augmentation).

Val di Ultralytics con nms=False (testa one-to-one, come la val del training): la mAP di tutte le classi deve
coincidere con quella di meta.json, che fa da controllo.
  .venv/bin/python experiments/train/augmentation_ap_classe/val_per_classe.py
"""
import json
from pathlib import Path

from ultralytics import YOLO

R = Path(__file__).resolve().parents[3]
VAR = {"a": "8e4573b7", "b": "de935b27", "c": "59d8534a", "d": "18c874ab", "e": "5da39945"}
out = {}
for v, h in VAR.items():
    w = R / f"artifacts/weights/yolo26p_D126_air_detection_all_e300_{h}"
    m = YOLO(w / "best.pt").val(data=str(R / "data/air-detection/all/dataset.yaml"), imgsz=640, batch=32,
                                 split="val", nms=False, plots=False, verbose=False)  # testa one-to-one, come il training
    names = m.names
    res = {"map50": m.box.map50, "map50_95": m.box.map,
           "per_classe": {names[c]: {"ap50": float(m.box.ap50[i]), "ap50_95": float(m.box.ap[i])}
                          for i, c in enumerate(m.box.ap_class_index)}}
    meta = json.loads((w / "meta.json").read_text()).get("metrics", {})
    res["meta_map50_95"] = meta.get("map50_95")
    (w / "ap_per_classe_val.json").write_text(json.dumps(res, indent=1))
    out[f"{v}_{h}"] = res
    print(v, h, round(res["map50_95"], 4), "meta", meta.get("map50_95"), res["per_classe"].get("drone"))
(R / "experiments/train/augmentation_ap_classe/results/ap_per_classe_val.json").write_text(json.dumps(out, indent=1))

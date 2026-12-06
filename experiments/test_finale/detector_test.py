"""Test finale dei detector (tesi, cap. 11, sec:ch11-detector e sec:ch11-raggio). Una volta sola.

P- e S-, tre seed, su val e test, a 640 (immagini 640x512 native):
  - val di Ultralytics con nms=False, conf 0,001: mAP50, mAP50-95, per classe (come il val del training);
  - alla soglia unica scelta sul val (results/soglia_val.json): precision, recall, FP per immagine (IoU 0,5, per classe);
  - AP per fascia di grandezza (lato sqrt(w*h)) con il codice di ../tracking/crop_zoom_map (AP COCO a 101 punti).
Solo seed 0: P- e S- sul crop 256 con la regola del deploy (lato = max(oggetto / 0,6, 128), errore di centratura 10%),
fasce riportate alla grandezza nel fotogramma intero.

    .venv/bin/python experiments/test_finale/detector_test.py        # circa 30-40 min di GPU
Uscita: results/detector_test.json e .txt.
"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
spec = importlib.util.spec_from_file_location("czm", R / "experiments/tracking/crop_zoom_map/run.py")
czm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(czm)
D = R / "data/air-detection/all"
W = R / "artifacts/weights"
MOD = {"P-": ["e7d00a5f", "d4e3f9b4", "a51b0b16"], "S-": ["21d2b4bd", "99647a69", "12af154d"]}
DIR = {"P-": "yolo26w0.125_D101_air_detection_all_e300_", "S-": "yolo26w0.5_D101_air_detection_all_e300_"}
SOGLIA = {k: v["soglia_unica"] for k, v in json.loads((HERE / "results/soglia_val.json").read_text()).items()}
ARGS = dict(conf=0.001, max_det=64, verbose=False)


def gt(split):
    res = {}
    for f in sorted((D / f"labels/{split}").glob("*.txt")):
        c, x, y, w, h = np.loadtxt(f, ndmin=2).reshape(-1, 5).T
        res[f.stem] = (c.astype(int), np.stack([(x - w / 2) * 640, (y - h / 2) * 512, (x + w / 2) * 640,
                                                (y + h / 2) * 512], 1))
    return res


def soglia(G, det, c):
    """TP, FP, GT alla soglia c con IoU 0,5, abbinamento goloso per classe: totale e drone."""
    acc = {"tutte": np.zeros(3), "drone": np.zeros(3)}
    for s, (gc, gb) in G.items():
        d = det[s][det[s][:, 4] >= c]
        for k in range(4):
            g, dk = gb[gc == k], d[d[:, 5] == k]
            dk = dk[np.argsort(-dk[:, 4])]
            M = czm.iou(dk[:, :4], g) if len(g) and len(dk) else np.zeros((len(dk), len(g)))
            used, tp = np.zeros(len(g), bool), 0
            for i in range(len(dk)):
                m = np.where(used, -1, M[i]) if len(g) else np.array([-1])
                if m.max() >= 0.5:
                    used[m.argmax()] = True
                    tp += 1
            v = np.array([tp, len(dk) - tp, len(g)])
            acc["tutte"] += v
            if k == 0:
                acc["drone"] += v
    n = len(G)
    return {k: {"precision": tp / max(tp + fp, 1), "recall": tp / max(ng, 1), "fp_per_immagine": fp / n}
            for k, (tp, fp, ng) in acc.items()}


def per_fascia(G, det):
    out = {}
    for b, (lo, hi) in czm.BANDS.items():
        camp = []
        for s, (gc, gb) in G.items():
            sz = np.sqrt((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))
            camp.append((gc, gb, ~((sz >= lo) & (sz < hi)), det[s], (lo, hi)))
        out[b] = czm.riassunto(czm.valuta(camp)) | {"n": int(sum((~c[2]).sum() for c in camp))}
    return out


def crop_deploy(m, G, split, rng, batch=256):
    ogg = [(s, k) for s, (gc, gb) in G.items() for k in range(len(gc))]
    camp = {b: [] for b in czm.BANDS}
    for i in range(0, len(ogg), batch):
        crops, info = [], []
        for s, k in ogg[i:i + batch]:
            bx = G[s][1][k]
            sz = float(np.sqrt((bx[2] - bx[0]) * (bx[3] - bx[1])))
            side = max(sz / 0.6, 128.0)
            cx = (bx[0] + bx[2]) / 2 + rng.uniform(-1, 1) * 0.1 * side
            cy = (bx[1] + bx[3]) / 2 + rng.uniform(-1, 1) * 0.1 * side
            c, x0, y0, sc = czm.taglia(cv2.imread(str(D / f"images/{split}/{s}.jpg")), cx, cy, side, 256)
            crops.append(c), info.append((s, k, x0, y0, sc, sz))
        for r, (s, k, x0, y0, sc, sz) in zip(m.predict(crops, imgsz=256, **ARGS), info):
            gc, gb = G[s]
            ig = np.ones(len(gc), bool)
            ig[k] = False
            camp[czm.fascia(sz)].append((gc, (gb - [x0, y0, x0, y0]) * sc, ig, r.boxes.data.cpu().numpy(), None))
    return {b: czm.riassunto(czm.valuta(v)) | {"n": len(v)} for b, v in camp.items() if v}


def main():
    out, righe = {}, []
    for split in ("val", "test"):
        G = gt(split)
        stems = list(G)
        for sigla, ids in MOD.items():
            for seed, h in enumerate(ids):
                pt = W / (DIR[sigla] + h) / "best.pt"
                m = YOLO(pt)
                v = m.val(data=str(D / "dataset.yaml"), imgsz=640, batch=32, split=split, nms=False, conf=0.001,
                          plots=False, verbose=False)
                r = {"mAP50": float(v.box.map50), "mAP50-95": float(v.box.map),
                     "per_classe": {v.names[int(c)]: [float(v.box.ap50[i]), float(v.box.ap[i])]
                                    for i, c in enumerate(v.box.ap_class_index)}}
                det = {}
                for i in range(0, len(stems), 128):
                    ims = [str(D / f"images/{split}/{s}.jpg") for s in stems[i:i + 128]]
                    for s, p in zip(stems[i:i + 128], m.predict(ims, imgsz=640, **ARGS)):
                        det[s] = p.boxes.data.cpu().numpy()
                r["soglia"] = SOGLIA[sigla]
                r["alla_soglia"] = soglia(G, det, SOGLIA[sigla])
                r["per_fascia"] = per_fascia(G, det)
                if seed == 0:
                    r["crop256_deploy"] = crop_deploy(m, G, split, np.random.default_rng(0))
                out[f"{split} {sigla} seed{seed} {h}"] = r
                a = r["alla_soglia"]["tutte"]
                righe.append(f"{split:4s} {sigla} seed{seed}  mAP50 {r['mAP50']:.4f}  mAP50-95 {r['mAP50-95']:.4f}  "
                             f"P {a['precision']:.3f}  R {a['recall']:.3f}  FP/img {a['fp_per_immagine']:.3f}  "
                             f"drone AP50-95 {r['per_classe']['drone'][1]:.3f}")
                print(righe[-1], flush=True)
                (HERE / "results/detector_test.json").write_text(json.dumps(out, indent=1))
    (HERE / "results/detector_test.txt").write_text("\n".join(righe) + "\n")


if __name__ == "__main__":
    main()

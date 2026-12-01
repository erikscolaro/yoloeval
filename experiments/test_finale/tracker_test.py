"""Efficacia del tracker sui video di test, con tutto congelato sul val: P- e S- da soli alla soglia con F1 o F2 massimo
sul val, tracker con crop con i preset F1 e F2 di ../tracking/taratura_kalman_crop (R, Q, R di S- dal val) nella
configurazione del Pi (rescan 0, vote 0,95). Metriche sui droni per fotogramma, per fonte e totale.
Servono runs/detection_test.pkl e detection_s_test.pkl (taratura_kalman/detection.py --split test [--modello S-]).

    .venv/bin/python experiments/test_finale/tracker_test.py
Uscita: results/tracker_test.json e .txt.
"""
import dataclasses
import json
import sys
from pathlib import Path

import optuna

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tracking" / "taratura_kalman_crop"))
import optuna_crop as OC  # noqa: E402
from base import FONTI, carica, conta, dati, rq, sintesi  # noqa: E402

CONFS = OC.CONFS


def per_fonte(segs, c):
    acc = {f: sum(conta(d[d[:, 4] >= c], gc, gb) for s in segs if s["fonte"] == f for gc, gb, d in s["frames"])
           for f in FONTI}
    return {f: sintesi(a) for f, a in acc.items()} | {"totale": sintesi(sum(acc.values()))}


def soglia(segs, ob):
    return float(max(CONFS, key=lambda c: per_fonte(segs, c)["totale"][ob]))


def main():
    val = {"P-": dati("val"), "S-": carica("s_val")}
    test = {"P-": dati("test"), "S-": carica("s_test")}
    rs = json.loads((OC.HERE / "results" / "rs_val.json").read_text())["tutte"]
    out, righe = {}, []
    for ob in ("f2", "f1"):
        for nome in ("P-", "S-"):
            c = soglia(val[nome], ob)
            out[f"{ob} {nome} da solo ({c:g})"] = per_fonte(test[nome], c)
        par = json.loads((OC.HERE / "results" / f"kalman_crop_{ob}_val.json").read_text())["migliore"]["parametri"]
        scan, track, crop = OC.proponi(optuna.trial.FixedTrial(par), rq("val")["tutte"], rs)
        scan, crop = dataclasses.replace(scan, vote=0.95), crop | {"rescan": 0}
        out[f"{ob} tracker {ob.upper()}"] = OC.riassunto(*OC.esegui(test["P-"], scan, track, crop))
        print(ob, "fatto", flush=True)
    for k, r in out.items():
        righe.append(f"{k:28s} " + "  ".join(
            f"{f}: P {r[f]['precisione']:.3f} R {r[f]['recall']:.3f} F1 {r[f]['f1']:.3f} F2 {r[f]['f2']:.3f} "
            f"aerei {r[f]['aerei_come_drone']:.4f}" for f in (*FONTI, "totale")))
    (HERE / "results" / "tracker_test.json").write_text(json.dumps(out, indent=1))
    (HERE / "results" / "tracker_test.txt").write_text("\n".join(righe) + "\n")
    print("\n".join(righe))


if __name__ == "__main__":
    main()

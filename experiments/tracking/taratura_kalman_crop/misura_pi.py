"""Misura sul val un preset del tracker con crop (stesso codice e stesse detection di optuna_crop.py) con la configurazione
del Pi: rescan 0 e vote 0,95. Uscita: results/misura_pi_<preset>_<config>_<split>.json, con config = optuna | pi.

    python experiments/tracking/taratura_kalman_crop/misura_pi.py f1|f2 optuna|pi [--split val]
"""
import dataclasses
import json
import sys

import optuna

import optuna_crop as OC
from base import HERE, dati, rq

preset, config = sys.argv[1], sys.argv[2]
split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "val"
assert preset in ("f1", "f2") and config in ("optuna", "pi")
par = json.loads((HERE / "results" / f"kalman_crop_{preset}_{split}.json").read_text())["migliore"]["parametri"]
rs = json.loads((HERE / "results" / f"rs_{split}.json").read_text())["tutte"]
scan, track, crop = OC.proponi(optuna.trial.FixedTrial(par), rq(split)["tutte"], rs)
if config == "pi":
    scan, crop = dataclasses.replace(scan, vote=0.95), crop | {"rescan": 0}
r = OC.riassunto(*OC.esegui(dati(split), scan, track, crop))
(HERE / "results" / f"misura_pi_{preset}_{config}_{split}.json").write_text(json.dumps(r, indent=1))
print(preset, config, {f: {k: round(v, 3) for k, v in m.items() if k in ("f1", "f2", "precisione", "recall", "aerei_come_drone", "quota_track")} for f, m in r.items()})

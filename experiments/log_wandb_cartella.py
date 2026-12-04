"""Carica su wandb yolo-bench una cartella di esperimento: README, results/ e script come artifact, figure PNG come immagini.

    .venv/bin/python experiments/log_wandb_cartella.py experiments/tracking/demo_tempi_pi [job_type] [riassunto.json]
"""
import json
import sys
from pathlib import Path

import wandb

d = Path(sys.argv[1]).resolve()
nome = d.name
run = wandb.init(entity="yolo-bench", project="yolo-bench", job_type=sys.argv[2] if len(sys.argv) > 2 else nome,
                 name=f"{nome}_20261204", tags=[nome, "rpi5"])
if len(sys.argv) > 3:
    s = json.loads((d / "results" / sys.argv[3]).read_text())
    run.summary.update(s if isinstance(s, dict) else {"righe": s})
for png in sorted(d.rglob("*.png")):
    run.log({png.stem: wandb.Image(str(png))})
art = wandb.Artifact(f"{nome}_20261204", type="dataset")
if (d / "results").is_dir():
    art.add_dir(str(d / "results"), name="results")
for f in [*d.glob("*.py"), *d.glob("*.sh"), *d.glob("*.md")]:
    art.add_file(str(f), name=f"scripts/{f.name}")
run.log_artifact(art)
run.finish()
print(run.url)

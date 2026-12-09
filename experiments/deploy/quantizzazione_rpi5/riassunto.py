"""Riassunto delle misure di quantizzazione sul Pi 5 (rifai.sh): CSV, righe LaTeX per la tesi e figura.

Per ogni cella (modello, ingresso, precisione, backend): mediana delle latenze mediane delle 3 ripetizioni, mAP50-95
(uguale nelle ripetizioni). Variazioni rispetto all'fp16 OpenVINO dello stesso modello e ingresso.
  .venv/bin/python experiments/deploy/quantizzazione_rpi5/riassunto.py
Uscite in results/: riassunto.csv, tab_quantizzazione.tex (corpo della tabella), quantizzazione.{png,pdf}.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R))
from tools.plots import PAL, TESI_STYLE, TESI_W, dec, save  # noqa: E402

COL = [PAL[0], PAL[2], PAL[1], PAL[6], PAL[6]]  # fp32, fp16, int8 NNCF, onnxruntime parziale (pieno) e completo (vuoto)

D = Path(__file__).resolve().parent / "results"
SIGLA = {0.125: "P-", 0.25: "N-", 0.5: "S-"}
VARIANTI = [("fp32", "openvino", "OpenVINO fp32"), ("fp16", "openvino", "OpenVINO fp16"),
            ("int8", "openvino", "OpenVINO int8 (NNCF)"), ("int8", "onnxruntime", "onnxruntime int8 parziale"),
            ("int8_full", "onnxruntime", "onnxruntime int8 completo")]


LEGENDA = ["OpenVINO fp32", "OpenVINO fp16", "OpenVINO int8", "onnxruntime parziale", "onnxruntime completo"]  # figura, corte


def num(x, f="{:.1f}"):
    return f.format(x).replace(".", ",")


def carica():
    celle = defaultdict(lambda: {"lat": [], "map": None, "fallita": False})
    for f in D.glob("*.json"):
        d = json.loads(f.read_text())
        a, c = d["axes"], d["config"]
        k = (SIGLA.get(c["model"]["width"], c["model"]["width"]), a["deploy"], a["quantization"], a["backend"])
        if d.get("status") != "ok":
            celle[k]["fallita"] = True
            continue
        celle[k]["lat"].append(d["latency"]["median_ms"])
        m = (d.get("accuracy") or {}).get("map50_95")
        celle[k]["map"] = m if m is not None else celle[k]["map"]
    return celle


def main():
    celle = carica()
    righe, tex = [], []
    for dep in ("640", "crop256"):
        for mod in ("P-", "N-", "S-"):
            ref = celle.get((mod, dep, "fp16", "openvino"))
            if not ref or not ref["lat"]:
                continue
            rl, rm = statistics.median(ref["lat"]), ref["map"]
            for q, b, nome in VARIANTI:
                c = celle.get((mod, dep, q, b))
                if not c or not c["lat"]:
                    stato = "fallita" if c and c["fallita"] else "mancante"
                    righe.append([mod, dep, nome, "", "", "", "", stato])
                    tex.append(f"    {mod} & {nome} & \\multicolumn{{4}}{{c}}{{misura {stato}}} \\\\")
                    continue
                lat, m = statistics.median(c["lat"]), c["map"]
                dl = "rif." if (q, b) == ("fp16", "openvino") else f"${(lat / rl - 1) * 100:+.0f}\\,\\%$"
                dm = ("rif." if (q, b) == ("fp16", "openvino") else
                      ("$0{,}000$" if abs(m - rm) < 5e-4 else f"${num(m - rm, '{:+.3f}').replace(',', '{,}')}$") if m is not None and rm is not None else "--")
                righe.append([mod, dep, nome, round(lat, 2), len(c["lat"]), m, round(lat / rl - 1, 4), "ok"])
                tex.append(f"    {mod} & {nome} & {num(lat)} & {dl} & {num(m, '{:.3f}') if m is not None else '--'} & {dm} \\\\")
            tex.append("    \\midrule")
    if tex and tex[-1].endswith("midrule"):
        tex.pop()
    with open(D / "riassunto.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modello", "ingresso", "variante", "latenza_ms", "ripetizioni", "map50_95", "var_latenza", "stato"])
        w.writerows(righe)
    (D / "tab_quantizzazione.tex").write_text("% generato da riassunto.py\n" + "\n".join(tex) + "\n")
    figura(celle)
    print("\n".join(tex))


def figura(celle):
    """Latenza (a) e mAP50-95 (b) per variante, modelli affiancati, solo 640x640. Pieno = parziale, vuoto = completo."""
    plt.style.use(TESI_STYLE)
    mods = [m for m in ("P-", "N-", "S-") if (m, "640", "fp16", "openvino") in celle]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TESI_W, 2.5))
    w = 0.8 / len(VARIANTI)
    for i, (q, b, nome) in enumerate(VARIANTI):
        lat, mp, xs = [], [], []
        for j, m in enumerate(mods):
            c = celle.get((m, "640", q, b))
            if c and c["lat"]:
                xs.append(j + (i - 2) * w)
                lat.append(statistics.median(c["lat"]))
                mp.append(c["map"] if c["map"] is not None else float("nan"))
        col = COL[i]
        full = q == "int8_full"
        a1.bar(xs, lat, w, label=LEGENDA[i], color="white" if full else col, edgecolor=col, linewidth=1.3 if full else 0.3)
        a2.plot(xs, mp, "D" if full else "o", color=col, mfc="white" if full else col, mew=1.3, ms=5)  # l'asse non parte da 0
        for j, m in enumerate(mods):   # celle senza misura: il Pi si riavviava (onnxruntime su N- e S-)
            c = celle.get((m, "640", q, b))
            if not c or not c["lat"]:
                a1.text(j + (i - 2) * w, 3, "×", ha="center", va="bottom", fontsize=8, color="#666666")
    for ax, lab, tit in ((a1, "Latenza (ms)", "(a) Latenza"), (a2, "mAP50-95", "(b) Accuratezza")):
        ax.set_xticks(range(len(mods)), mods)
        ax.set_ylabel(lab)
        ax.set_title(tit)
        ax.yaxis.set_major_formatter(dec if ax is a1 else (lambda v, _: f"{v:.2f}".replace(".", ",")))
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(mods) - 0.5)
    a1.axhline(30.3, color="#666666", lw=1.0, ls="--")
    a1.text(len(mods) - 0.52, 33, "budget", ha="right", va="bottom", fontsize=7, color="#666666")
    a2.margins(y=0.25)
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=len(h), handlelength=1.2, columnspacing=1.0)
    save(fig, D / "quantizzazione")


if __name__ == "__main__":
    main()

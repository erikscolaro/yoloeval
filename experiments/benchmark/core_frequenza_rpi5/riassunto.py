"""Riassunto dello studio core x frequenza sul Pi 5 (rifai.sh): CSV, righe LaTeX per la tesi e figura.

Per ogni cella (modello, ingresso, core, frequenza): mediana delle latenze mediane delle 3 ripetizioni; scalatura
rispetto a 1 core alla stessa frequenza; budget: 30,3 ms a 640x640 (33,3 meno pre e post), per il crop vale il
budget del TRACK riportato nel cap. 10, qui solo la latenza.
  .venv/bin/python experiments/benchmark/core_frequenza_rpi5/riassunto.py [cartella_results]
Uscite nella cartella dei risultati: riassunto.csv, tab_core_frequenza.tex, core_frequenza.{png,pdf}.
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
from tools.plots import _P, STYLE, WIDTH, save  # noqa: E402

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
SIGLA = {0.125: "P-", 0.5: "S-"}
GHZ = {"low": 1.5, "mid": 2.0, "max": 2.4}
CORE = {"cpu_1": 1, "cpu_2": 2, "cpu_4": 4}
CASI = [("P-", "640", "P- a $640 \\times 640$"), ("S-", "640", "S- a $640 \\times 640$"),
        ("S-", "crop256", "S- a $256 \\times 256$")]
BUDGET = 30.3


def num(x, f="{:.1f}"):
    return f.format(x).replace(".", ",")


def carica():
    lat = defaultdict(list)
    for f in D.glob("*.json"):
        d = json.loads(f.read_text())
        if d.get("status") != "ok":
            continue
        a = d["axes"]
        k = (SIGLA.get(d["config"]["model"]["width"]), a["deploy"], CORE[a["compute_target"]], GHZ[a["freq_target"]])
        lat[k].append(d["latency"]["median_ms"])
    return {k: statistics.median(v) for k, v in lat.items()}


def main():
    L = carica()
    righe, tex = [], []
    for mod, dep, nome in CASI:
        for c in (1, 2, 4):
            vals = [L.get((mod, dep, c, g)) for g in (1.5, 2.0, 2.4)]
            if not any(vals):
                continue
            cel = []
            for g, v in zip((1.5, 2.0, 2.4), vals):
                uno = L.get((mod, dep, 1, g))
                righe.append([mod, dep, c, g, v, round(uno / v, 2) if v and uno else ""])
                if v is None:
                    cel.append("--")
                else:
                    s = num(v)
                    cel.append(f"\\textbf{{{s}}}" if dep == "640" and v <= BUDGET else s)
            sc = L.get((mod, dep, 1, 2.4)) / vals[2] if vals[2] and L.get((mod, dep, 1, 2.4)) else None
            tex.append(f"    {nome if c == 1 else ''} & {c} & " + " & ".join(cel) +
                       f" & {num(sc, '{:.2f}') + '$\\times$' if sc else '--'} \\\\")
        tex.append("    \\midrule")
    if tex and tex[-1].endswith("midrule"):
        tex.pop()
    with open(D / "riassunto.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modello", "ingresso", "core", "ghz", "latenza_ms", "scalatura_su_1_core"])
        w.writerows(righe)
    (D / "tab_core_frequenza.tex").write_text("% generato da riassunto.py; grassetto: entro il budget di 30,3 ms\n"
                                              + "\n".join(tex) + "\n")
    figura(L)
    print("\n".join(tex))


def figura(L):
    """Latenza in funzione dei core, una linea per frequenza, un pannello per caso."""
    plt.style.use(STYLE)
    casi = [c for c in CASI if any(k[:2] == c[:2] for k in L)]
    fig, axs = plt.subplots(1, len(casi), figsize=(WIDTH, 2.4), squeeze=False)
    for ax, (mod, dep, nome) in zip(axs[0], casi):
        for i, g in enumerate((1.5, 2.0, 2.4)):
            xs = [c for c in (1, 2, 4) if (mod, dep, c, g) in L]
            ax.plot(xs, [L[(mod, dep, c, g)] for c in xs], "o-", color=_P[i], ms=3.5, lw=1.2,
                    label=f"{num(g)} GHz")
        if dep == "640":
            ax.axhline(BUDGET, color="0.4", lw=0.8, ls="--", label="budget del modello (30,3 ms)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4], ["1", "2", "4"])
        ax.minorticks_off()
        ax.set_xlabel("Core")
        ax.set_title(nome.replace("$\\times$", "×").replace("$", "").replace("\\times", "×"), fontsize=8)
        ax.yaxis.set_major_formatter(lambda v, _: num(v, "{:g}"))
        ax.set_ylim(0, None)
    axs[0][0].set_ylabel("Latenza (ms)")
    h, lab = axs[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=7)
    save(fig, D / "core_frequenza")


if __name__ == "__main__":
    main()

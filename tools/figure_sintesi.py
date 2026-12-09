"""Figure di sintesi del blocco 1 (masterplan, in docs/archivio_md.tar.gz, sezione 13), una per dispositivo, a piccoli multipli:
righe = precisione (fp16, int8), colonne = profondità (101, 126, 170 conv), in ogni pannello la griglia
discreta larghezza × ingresso: i ritagli quadrati del tracking (128, 256, 512) e la camera 16:9 (480p, 720p,
1080p), in ordine di pixel.

    A. chi sta nel budget         (dopo la griglia di latenza, fase 2a); variante dettagliata con la latenza in ms
                                  dentro ogni casella
    B. dove sta l'ottimo          (dopo il modello di precisione, fase 2c)
    C. candidati alla potatura    (alla decisione 2d, prima del blocco 2)

    python tools/figure_sintesi.py [OUT_DIR]                                 # tutte, dati di esempio (default docs/figures/sintesi)
    python tools/figure_sintesi.py OUT_DIR --risultati results --board rpi5  # A e A dettagliata, latenze misurate
    python tools/figure_sintesi.py OUT_DIR --precisioni fp16                 # solo le righe scelte
    python tools/figure_sintesi.py OUT_DIR --risoluzioni 480p 720p 1080p     # solo gli ingressi scelti

I DATI DI ESEMPIO QUI SOTTO SONO INVENTATI (tranne femto e pico a 640 sul Pi, 18,2 e 27,9 ms): vanno sostituiti da
`lat(w, r, d, q)` misurata (fase 2a) e `mAP(w, r, d, q)` del modello di precisione sul set di val della risoluzione di
deploy `r` (fase 2c).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.figure_griglia import LETTERA  # noqa: E402
from tools.plots import STYLE, TESI_STYLE, TESI_W, WIDTH, save  # noqa: E402

# --- valori ammessi (sezione 4 del masterplan) --------------------------------------------------------------------
WL = np.array([0.0625, 0.09375, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0])
RL = ["crop128", "crop256", "crop512", "640", "480p", "720p", "1080p"]  # in ordine di pixel
RPIX = {"crop128": (128, 128), "crop256": (256, 256), "crop512": (512, 512),  # ritagli quadrati del tracking
        "640": (640, 640),  # scala del training
        "480p": (864, 480), "720p": (1280, 736), "1080p": (1920, 1088)}  # ingresso del modello, multipli di 32
RLAB = {"crop128": "128×128", "crop256": "256×256", "crop512": "512×512", "640": "640×640"}  # etichetta sull'asse, se diversa dal nome
DEPTHS = ["D101", "D126", "D170"]  # profondità = numero di conv (masterplan, sezione 4)
PRECS = ["fp16", "int8"]

# --- parametri delle figure -----------------------------------------------------------------------------------------
BUDGET = 28.0      # ms al modello: 33 ms meno pre/post/trasferimenti (fase 1)
A_PELO = 0.05      # margine "a pelo" attorno al budget
NOISE = 0.01       # 1 punto di mAP50-95: sotto, due modelli sono a pari merito (criterio di scelta, 2c)
MAXCUT = 0.5       # taglio di latenza massimo realistico per la potatura

# --- dati di esempio, INVENTATI -------------------------------------------------------------------------------------
_W = np.array([0.0625, 0.125, 0.25, 0.5, 1.0])
_GMAC640 = np.array([0.245, 0.735, 2.66, 10.0, 37.0])
_MAP640 = np.array([0.40, 0.45, 0.49, 0.51, 0.515])
_DEPTH = {"D101": (0.90, 0.976, -0.005), "D126": (1.0, 1.0, 0.0), "D170": (1.15, 1.23, 0.006)}
_PREC = {"fp16": (1.0, 0.0), "int8": (0.65, -0.010)}


def _area(r):
    return RPIX[r][0] * RPIX[r][1] / 640 ** 2


def lat(w, r, d, q):
    fixed, gm, _ = _DEPTH[d]
    gmac = np.exp(np.interp(np.log2(w), np.log2(_W), np.log(_GMAC640))) * _area(r)
    return 13.35 * fixed + 19.8 * _PREC[q][0] * gm * gmac


def mAP(w, r, d, q):
    # più cielo, più falsi allarmi: poco, e di più per i modelli piccoli
    return (np.interp(np.log2(w), np.log2(_W), _MAP640) - 0.002 * np.log2(_area(r)) * (0.5 / w) ** 0.3
            + _DEPTH[d][2] + _PREC[q][1])


def lat_misurate(results, board):
    """Latenze misurate della griglia (fase 2a): {(larghezza, risoluzione, profondità, precisione): ms}, mediana fra
    le passate `rep` dei record `ok` della board (masterplan, sezione 2: mediana di 3 passate)."""
    import json
    from collections import defaultdict

    acc = defaultdict(list)
    for p in Path(results).rglob("*.json"):
        rec = json.loads(p.read_text())
        ax = rec.get("axes") or {}
        # solo la griglia: le reti potate (strategy pit_latency) hanno la stessa larghezza nominale ma costano meno
        if rec.get("status") != "ok" or ax.get("board") != board or ax.get("strategy", "baseline") != "baseline":
            continue
        m = rec["config"]["model"]
        acc[(float(m["width"]), ax["deploy"], m["depth"], ax["quantization"])].append(rec["latency"]["median_ms"])
    return {k: float(np.median(v)) for k, v in acc.items()}


BOARDS = {"rpi5": "Raspberry Pi 5", "jetson_orin": "Jetson AGX Orin", "rpi5_axelera": "Raspberry Pi 5 + Axelera"}


# --- figure ---------------------------------------------------------------------------------------------------------
INK, MUTED, GRID = "#222222", "#6b6b6b", "#d6d6d6"
OPT, PRUNE = "#d9531e", "#8a5d00"


def _frame():
    """Piccoli multipli a passo uguale in orizzontale e in verticale (aspetto 1:1 della griglia)."""
    if TESI and len(PRECS) == 1:
        return _frame_tesi()
    h = 0.08 + 0.13 * max(len(PRECS) * len(RL), 3) / 3  # 0,13 per riga di pannelli con tre ingressi; minimo per titoli e assi
    fig, axs = plt.subplots(len(PRECS), len(DEPTHS), figsize=(WIDTH, h * WIDTH), sharex=True, sharey=True,
                            squeeze=False)
    for i, q in enumerate(PRECS):
        for j, d in enumerate(DEPTHS):
            ax = axs[i, j]
            ax.grid(False)
            ax.set_xlim(-0.6, len(WL) - 0.4); ax.set_ylim(-0.6, len(RL) - 0.4)
            ax.set_aspect("equal")
            ax.set_xticks(range(len(WL)), [LETTERA[w] for w in WL], fontsize=7)  # sigle delle larghezze (capitolo 4)
            ax.set_yticks(range(len(RL)), [RLAB.get(r, r) for r in RL], fontsize=7)
            ax.tick_params(length=0, colors=MUTED)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(d[1:], fontsize=8)
                if j == 0:   # nome dell'asse una volta, a sinistra, sulla riga dei numeri di conv
                    ax.set_title("Profondità (conv)", loc="left", x=-0.3, fontsize=7, color=INK)
            if j == 0:
                ax.set_ylabel(q.upper(), fontsize=8)
            if i == len(PRECS) - 1 and j == len(DEPTHS) // 2:   # una sola volta, sotto il pannello centrale
                ax.set_xlabel("Larghezza (modello)", fontsize=7)
    return fig, axs


def _frame_tesi():
    """Una precisione: le profondità una sotto l'altra, 9 caselle larghe per riga, così i numeri stanno a 7 pt."""
    fig, axv = plt.subplots(len(DEPTHS), 1, figsize=(TESI_W, 0.5 + len(DEPTHS) * (0.16 + 0.14 * len(RL))), sharex=True)
    for j, (ax, d) in enumerate(zip(axv, DEPTHS)):
        ax.grid(False)
        ax.set_xlim(-0.6, len(WL) - 0.4); ax.set_ylim(-0.6, len(RL) - 0.4)
        ax.set_xticks(range(len(WL)), [LETTERA[w] for w in WL], fontsize=7)
        ax.set_yticks(range(len(RL)), [RLAB.get(r, r) for r in RL], fontsize=7)
        ax.tick_params(length=0, colors=MUTED)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"({'abc'[j]}) {d[1:]} strati", loc="left", fontsize=8)
    axv[-1].set_xlabel("Larghezza (modello)", fontsize=8)
    return fig, np.array([axv])


def _cells():
    for i, q in enumerate(PRECS):
        for j, d in enumerate(DEPTHS):
            for a, r in enumerate(RL):
                for b, w in enumerate(WL):
                    yield i, j, q, d, a, r, b, w


def _optimum():
    """Ottimo entro il budget per ogni risoluzione di deploy (fra tutte le precisioni e profondità): la mAP non
    premia la risoluzione, quindi non c'è un ottimo globale fra risoluzioni."""
    best = {}
    for i, j, q, d, a, r, b, w in _cells():
        if lat(w, r, d, q) <= BUDGET:
            best[r] = max(best.get(r, (-1, 0, 0, 0, 0)), (mAP(w, r, d, q), i, j, b, a))
    return best


TESI = False  # --tesi: virgola decimale e, per la figura A, profondità impilate in verticale (numeri a 7 pt)


def _num(x, f="{:.3f}"):
    s = f.format(x)
    return s.replace(".", ",") if TESI else s  # punto decimale fuori dalla tesi


def _header(fig, handles, labels, title, ncol):
    """Titolo in alto (niente titolo nella tesi: lo dice la didascalia), legenda sotto le figure."""
    if title:
        fig.suptitle(title, fontsize=8.5)
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), fontsize=7,
               handletextpad=0.4, columnspacing=1.5, frameon=False)


def _ms(t):
    """Latenza nella casella: intera da 10 ms in su, un decimale sotto; spazio fine fra le migliaia nella tesi."""
    s = _num(t, "{:.0f}" if t >= 9.95 else "{:.1f}")
    return f"{s[0]}\u2009{s[1:]}" if TESI and len(s) == 4 and s.isdigit() else s


def _box(ax, b, a, fill, edge="none", lw=0.6):
    """Casella della griglia, angoli arrotondati."""
    ax.add_patch(matplotlib.patches.FancyBboxPatch((b - 0.42, a - 0.42), 0.84, 0.84, facecolor=fill, edgecolor=edge,
                                                   linewidth=lw, boxstyle="round,pad=0,rounding_size=0.1"))


def budget_per_ingresso(jsonl):
    """{ingresso: ms al modello} = 1000/30 - pre - post, mediana fra le passate
    (experiments/latenza/modelli_budget_per_ingresso)."""
    import json
    v = {}
    for line in open(jsonl):
        r = json.loads(line)
        v.setdefault(r["deploy"], []).append(r["pre"]["median_ms"] + r["post"]["median_ms"])
    return {k: 1000 / 30 - float(np.median(x)) for k, x in v.items()}


def figura_a(out, device, dettaglio=False, misure=None, titolo=True, budget=None):
    """`misure` da `lat_misurate`: le configurazioni non ancora misurate sono caselle vuote. Senza, dati di esempio.
    `budget` da `budget_per_ingresso`: un budget per ingresso, e la legenda non ha piu' una soglia in ms."""
    # tesi: blu pieno sotto il budget, bianco con bordo e numero in grassetto entro il 5 %, grigio sopra (leggibile in grigio)
    fills = ["#9cc6f5", "white", "#efefef"] if TESI else ["#cfeee0", "#fbe7b8", "#eeeeee"]
    fig, axs = _frame()
    for i, j, q, d, a, r, b, w in _cells():
        t = lat(w, r, d, q) if misure is None else misure.get((w, r, d, q))
        if t is None:
            _box(axs[i, j], b, a, "white", GRID)
            continue
        B = budget[r] if budget else BUDGET
        k = 0 if t <= (1 - A_PELO) * B else 1 if t <= (1 + A_PELO) * B else 2
        _box(axs[i, j], b, a, fills[k], *((INK, 1.0) if TESI and k == 1 else ()))
        if dettaglio:
            axs[i, j].text(b, a, _ms(t), fontsize=7 if TESI else 4.5, color=INK, ha="center", va="center",
                           fontweight="bold" if TESI and k == 1 else "normal")
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=INK if TESI and c == "white" else "none", lw=0.8) for c in fills]
    lo, hi = _num((1 - A_PELO) * BUDGET, "{:.1f}"), _num((1 + A_PELO) * BUDGET, "{:.1f}")
    labels = [f"≤ {lo} ms", f"{_ms(BUDGET)} ms ±{A_PELO:.0%}", f"> {hi} ms"]
    if budget:
        labels = ["Sotto il budget", f"Entro il {A_PELO:.0%} dal budget".replace("%", "\u2009%" if TESI else "%"), "Oltre il budget"]
    if misure is not None and any(misure.get((w, r, d, q)) is None for _, _, q, d, _, r, _, w in _cells()):
        h.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GRID))
        labels.append("Non misurato")
    _header(fig, h, labels, f"{device}: latenza per modello" if titolo else None, len(h))
    return save(fig, Path(out) / ("A_budget_dettaglio" if dettaglio else "A_budget"))


def _points(axs, norm, cmap, rings):
    best = _optimum()
    for i, j, q, d, a, r, b, w in _cells():
        t, m = lat(w, r, d, q), mAP(w, r, d, q)
        if t <= BUDGET:
            axs[i, j].scatter(b, a, s=26, color=cmap(norm(m)), edgecolor="white", linewidth=0.5, zorder=3)
        elif rings and r in best and m > best[r][0] + NOISE and 1 - BUDGET / t <= MAXCUT:
            axs[i, j].scatter(b, a, s=24, facecolor="white", edgecolor=cmap(norm(m)), linewidth=1.5, zorder=3)
        else:
            axs[i, j].scatter(b, a, s=4, color=GRID, zorder=2)


def _stars(axs):
    best = _optimum()
    for m, i, j, b, a in best.values():
        axs[i, j].scatter(b, a, marker="*", s=110, color=OPT, edgecolor=INK, linewidth=0.7, zorder=5)
    return best


def _colorbar(fig, axs, norm, cmap):
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, pad=0.015, shrink=0.85,
                      aspect=15, extend="both")
    cb.set_label("mAP50-95 (predetta)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _num(v, "{:.2f}")))


def figura_b(out, device):
    norm, cmap = matplotlib.colors.Normalize(0.36, 0.48), plt.get_cmap("Blues")
    fig, axs = _frame()
    _points(axs, norm, cmap, rings=False)
    _stars(axs)
    _colorbar(fig, axs, norm, cmap)
    h = [plt.Line2D([], [], marker="o", ls="", mfc=cmap(0.6), mec="white", ms=5),
         plt.Line2D([], [], marker="o", ls="", mfc=GRID, mec=GRID, ms=2.5),
         plt.Line2D([], [], marker="*", ls="", mfc=OPT, mec=INK, ms=10)]
    _header(fig, h, ["Entro il budget", "Oltre il budget", "Ottimo della risoluzione"],
            f"{device}: ottimo entro il budget, per risoluzione di deploy", 3)
    return save(fig, Path(out) / "B_ottimo", pdf=False)


def figura_c(out, device):
    norm, cmap = matplotlib.colors.Normalize(0.36, 0.50), plt.get_cmap("Blues")
    best = _optimum()
    cands = {}  # miglior candidato per risoluzione: più mAP per punto di taglio rispetto all'ottimo della stessa
    for i, j, q, d, a, r, b, w in _cells():
        t, m = lat(w, r, d, q), mAP(w, r, d, q)
        cut = 1 - BUDGET / t
        if r in best and t > BUDGET and m > best[r][0] + NOISE and cut <= MAXCUT:
            cands[r] = max(cands.get(r, (-1,)), ((m - best[r][0]) / cut, i, j, b, a, m, cut))
    fig, axs = _frame()
    _points(axs, norm, cmap, rings=True)
    _stars(axs)
    _colorbar(fig, axs, norm, cmap)
    for _, i, j, b, a, m, cut in cands.values():
        ax = axs[i, j]
        ax.scatter(b, a, marker="D", s=55, facecolor="none", edgecolor=PRUNE, linewidth=1.3, zorder=6)
        # una riga per risoluzione: l'etichetta (taglio di latenza da fare) sta a destra, sulla stessa riga
        ax.text(b + 0.5, a, f"−{cut:.0%}", fontsize=7, color=INK, va="center", zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    h = [plt.Line2D([], [], marker="o", ls="", mfc=cmap(0.6), mec="white", ms=5),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=cmap(0.75), mew=1.5, ms=5),
         plt.Line2D([], [], marker="o", ls="", mfc=GRID, mec=GRID, ms=2.5),
         plt.Line2D([], [], marker="*", ls="", mfc=OPT, mec=INK, ms=10),
         plt.Line2D([], [], marker="D", ls="", mfc="none", mec=PRUNE, mew=1.3, ms=6)]
    _header(fig, h, ["Entro il budget",
                     f"Candidato alla potatura (ΔmAP > {_num(NOISE * 100, '{:.1f}')} punti, riduzione ≤ {MAXCUT:.0%})",
                     "Oltre il budget", "Ottimo della risoluzione", "Candidato selezionato (taglio di latenza)"],
            f"{device}: candidati alla potatura, per risoluzione di deploy", 3)
    return save(fig, Path(out) / "C_potabili", pdf=False)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(Path(__file__).resolve().parents[1] / "docs/figures/sintesi"))
    ap.add_argument("--risultati", help="cartella dei JSON del benchmark: figura A con le latenze misurate")
    ap.add_argument("--board", default="rpi5")
    ap.add_argument("--precisioni", nargs="+", choices=PRECS, default=PRECS, help="righe da disegnare, in ordine")
    ap.add_argument("--risoluzioni", nargs="+", choices=RL, default=RL, help="ingressi da disegnare, dal basso")
    ap.add_argument("--budget", help="jsonl di modelli_budget_per_ingresso: un budget per ingresso invece di BUDGET")
    ap.add_argument("--tesi", action="store_true", help="senza titolo, per la tesi (lo dice la didascalia)")
    args = ap.parse_args()
    PRECS, RL, TESI = args.precisioni, args.risoluzioni, args.tesi
    plt.style.use(TESI_STYLE if TESI else STYLE)
    out = args.out
    if args.risultati:
        misure = lat_misurate(args.risultati, args.board)
        device = BOARDS.get(args.board, args.board)
        for dettaglio in (False, True):
            print(figura_a(out, device, dettaglio, misure, titolo=not args.tesi,
                           budget=budget_per_ingresso(args.budget) if args.budget else None))
        sys.exit()
    device = "Raspberry Pi 5, dati di esempio"
    print(figura_a(out, device, dettaglio=True))
    for f in (figura_a, figura_b, figura_c):
        print(f(out, device))

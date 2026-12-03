"""Optuna sul tracker con crop, obiettivo IDF1 sui droni (Ristani et al. 2016): un numero solo per rilevamento e continuita'
della traccia, al posto di F1 e cambi di ID (--cambi) o della terna di --track di optuna_crop.py.
- Simulazione: OC.esegui di optuna_crop.py, un segmento alla volta; spazio di ricerca di --track (rescan 0, tolleranza
  0-10), con vote fisso a 0,95: sono i valori che scripts/demo_pi.sh impone sul Pi.
- IDF1: nei segmenti con al piu' un oggetto per fotogramma c'e' una traiettoria vera sola, e conta solo l'ID previsto che
  le sta sopra (IoU >= 0,5) per piu' fotogrammi; gli altri ID sono errori. I segmenti con 2+ oggetti restano fuori dall'IDF1
  (le label non hanno l'ID) ma dentro F1, F2 e vincolo.
- Obiettivo: media dell'IDF1 delle due fonti, cosi' i video lunghi di Anti-UAV non coprono i droni piccoli di Svanstrom.
- Vincolo: quello dello studio F1 (aerei ed elicotteri chiamati drone non piu' di P- da solo alla sua soglia F1).
- Prime prove: i preset F1 e F2 come sul Pi e il fronte di Pareto di --cambi. Il migliore non puo' essere peggio di loro
  sul val.
- Ogni prova salva i conti per segmento: a fine studio il rapporto lascia fuori un gruppo di ripresa alla volta, sceglie
  sugli altri e misura su quello. Limite: le prove sono state proposte guardando tutti i gruppi, quindi resta un po'
  ottimistico. Solo val, mai test.

    python experiments/tracking/taratura_kalman_crop/optuna_idf1.py [--trials 1000] [--proc 22] [--entro 08:40]
    python experiments/tracking/taratura_kalman_crop/optuna_idf1.py --prova --trials 4 --proc 2    # giro corto di controllo
Uscita: results/kalman_crop_idf1_val.{json,txt}; prove in runs/kalman_crop_idf1_val.db (si riprende da li').
"""
import argparse
import json
import multiprocessing as mp
import time
from datetime import datetime, timedelta

import numpy as np
import optuna

import optuna_crop as OC
from base import DRONE, FONTI, HERE, ROOT, dati, rq, sintesi
from src.tracking import iou

RES = HERE / "results"
VOTE = 0.95                       # come scripts/demo_pi.sh
# colonne dei conti di un segmento: conta_drone (5), TRACK e fotogrammi, cambi e segmenti, TRACK utile e droni, IDTP IDFN IDFP
ACC, ID = slice(0, 5), slice(11, 14)


class Registra(OC.Taratura):
    """Tiene i track drone mostrati a ogni fotogramma: OC.esegui non restituisce gli ID."""
    uscite = []

    def step(self, frame, dt):
        shown, info = super().step(frame, dt)
        Registra.uscite.append([(t.id, np.array(t.box, float)) for t in shown if t.cls == DRONE])
        return shown, info


OC.Taratura = Registra


def conti_id(frames, uscite):
    """IDTP, IDFN, IDFP dei droni in un segmento con al piu' un oggetto per fotogramma."""
    veri = previsti = 0
    sopra = {}
    for (gc, gb, _), dr in zip(frames, uscite, strict=True):
        g = gb[gc == DRONE]
        veri, previsti = veri + len(g), previsti + len(dr)
        if len(g) and dr:
            for (i, _), m in zip(dr, iou(np.array([b for _, b in dr]), g)[:, 0]):
                sopra[i] = sopra.get(i, 0) + int(m >= 0.5)
    tp = max(sopra.values(), default=0)
    return tp, veri - tp, previsti - tp


def _verifica():
    """4 fotogrammi con un drone: ID 1 giusto per 2, ID 2 per 1, ID 3 fuori posto -> IDTP 2, IDFN 2, IDFP 2."""
    b, via = np.array([0, 0, 10, 10.]), np.array([50, 50, 60, 60.])
    fr = [(np.array([DRONE]), b[None], None)] * 4
    assert conti_id(fr, [[(1, b)], [(1, b)], [(2, b)], [(3, via)]]) == (2, 2, 2)
    assert conti_id([(np.array([], int), np.zeros((0, 4)), None)], [[(1, b)]]) == (0, 0, 1)


def segmenti(prova=False):
    segs = dati("val")
    for s in segs:
        s["gruppo"] = json.loads((ROOT / "data/tracking/val" / s["seq"] / "seq.json").read_text())["gruppo"]
        s["uno"] = all(len(gb) <= 1 for _, gb, _ in s["frames"])
        s["droni"] = sum(int((gc == DRONE).sum()) for gc, _, _ in s["frames"])
    if prova:                                         # i 4 segmenti piu' corti con droni per fonte
        segs = [s for f in FONTI for s in sorted((s for s in segs if s["fonte"] == f and s["droni"]),
                                                 key=lambda s: len(s["frames"]))[:4]]
    return segs


def misura(segs, scan, track, crop):
    """Conti per segmento, (segmenti, 14)."""
    A = []
    for s in segs:
        Registra.uscite, f = [], s["fonte"]
        acc, trk, cam, ut = OC.esegui([s], scan, track, crop)
        A.append([*acc[f], *trk[f], *cam[f], *ut[f], *(conti_id(s["frames"], Registra.uscite) if s["uno"] else (0, 0, 0))])
    return np.array(A, int)


def idf1(S):
    tp, fn, fp = S[ID]
    return float(2 * tp / max(2 * tp + fn + fp, 1))


def metriche(A, fonte):
    r = {}
    for f in (*FONTI, "totale"):
        S = A[(fonte == f) | (f == "totale")].sum(0)
        r[f] = {k: float(v) for k, v in sintesi(S[ACC]).items()} | {
            "idf1": idf1(S), "quota_track": float(S[5] / max(S[6], 1)), "cambi_per_segmento": float(S[7] / max(S[8], 1)),
            "track_utile": float(S[9] / max(S[10], 1))}
    r["idf1_medio"] = float(np.mean([r[f]["idf1"] for f in FONTI]))
    return r


def apri(nome):
    return optuna.create_study(
        study_name=nome, direction="maximize", load_if_exists=True,
        storage=optuna.storages.RDBStorage(f"sqlite:///{HERE / 'runs' / f'kalman_crop_{nome}_val.db'}",
                                           engine_kwargs={"connect_args": {"timeout": 120}}),
        sampler=optuna.samplers.PartialFixedSampler({"vote": VOTE}, optuna.samplers.TPESampler(
            multivariate=True, constant_liar=True, n_startup_trials=50,
            constraints_func=lambda t: [t.user_attrs["eccesso"]])))


def gia_note():
    """Parametri gia' trovati dagli altri studi, portati alla configurazione del deploy (rescan 0, vote 0,95)."""
    out = []
    for ob in ("f1", "f2"):
        b = json.loads((RES / f"kalman_crop_{ob}_val.json").read_text())["migliore"]["parametri"]
        out.append((f"preset {ob.upper()}, Pi", b))
    c = RES / "kalman_crop_f1_cambi_val.json"
    if c.exists():
        p = json.loads(c.read_text())["pareto"]
        out += [(f"cambi, prova {x['prova']}", x["parametri"]) for x in p[::max(1, len(p) // 20)]]
    return [(n, {k: v for k, v in p.items() if k != "rescan"} | {"tolleranza": 0, "vote": VOTE}) for n, p in out]


def cerca(args):
    nome, n, prova, limite, fine = args
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    segs, st = segmenti(prova), apri(nome)
    fonte = np.array([s["fonte"] for s in segs])
    base_rq, rs = rq("val")["tutte"], json.loads((RES / "rs_val.json").read_text())["tutte"]

    def obiettivo(tr):
        t0 = time.perf_counter()
        A = misura(segs, *OC.proponi(tr, base_rq, rs, "track"))
        r = metriche(A, fonte)
        tr.set_user_attr("eccesso", r["totale"]["aerei_come_drone"] - limite)     # <= 0: vincolo rispettato
        tr.set_user_attr("segmenti", A.tolist())
        tr.set_user_attr("secondi", time.perf_counter() - t0)
        return r["idf1_medio"]
    fatte = []
    while len(fatte) < n:                 # due processi possono prendere la stessa prova in coda: il secondo la scarta e continua
        try:
            st.optimize(obiettivo, n_trials=n - len(fatte), timeout=max(fine - time.time(), 1) if fine else None,
                        callbacks=[lambda *_: fatte.append(1)])
            break
        except ValueError as e:
            if "Cannot tell" not in str(e):
                raise


def rapporto(st, segs, limite, nome):
    fonte, gruppo = (np.array([s[k] for s in segs]) for k in ("fonte", "gruppo"))
    prove = [(t, np.array(t.user_attrs["segmenti"])) for t in st.trials if t.state.name == "COMPLETE"]
    ok = [(t, A) for t, A in prove if t.user_attrs["eccesso"] <= 0]
    best, Ab = max(ok, key=lambda p: p[0].value)
    noti = [(t.user_attrs["nome"], A) for t, A in prove if "nome" in t.user_attrs]

    righe = [f"prove complete {len(prove)}, nel vincolo {len(ok)} (aerei chiamati drone <= {100 * limite:.2f}%)", "",
             f"{'configurazione':24s} {'IDF1 medio':>10s} {'Svan':>6s} {'Anti':>6s} {'F1 tot':>7s} {'F2 tot':>7s} "
             f"{'cambi/seg':>9s} {'TRACK utile':>11s} {'aerei':>7s}"]
    for n, A in [*noti, (f"IDF1, prova {best.number}", Ab)]:
        r = metriche(A, fonte)
        t = r["totale"]
        righe.append(f"{n:24s} {r['idf1_medio']:10.3f} {r['svanstrom']['idf1']:6.3f} {r['anti_uav']['idf1']:6.3f} {t['f1']:7.3f} "
                     f"{t['f2']:7.3f} {t['cambi_per_segmento']:9.2f} {t['track_utile']:11.3f} {100 * t['aerei_come_drone']:6.2f}%")

    righe += ["", "Un gruppo di ripresa fuori alla volta: scelta sugli altri gruppi, IDF1 misurato su quello fuori",
              f"{'gruppo':8s} {'fonte':10s} {'droni':>6s} {'scelta sugli altri':>18s} {'preset F1, Pi':>14s} {'migliore su tutto':>18s}"]
    cv, pf = [], next((A for n, A in noti if n == "preset F1, Pi"), None)
    for g in sorted({s["gruppo"] for s in segs if s["droni"] and s["uno"]}):
        dentro, fuori = gruppo != g, gruppo == g

        def voto(p):
            r = metriche(p[1][dentro], fonte[dentro])
            return r["idf1_medio"] if r["totale"]["aerei_come_drone"] <= limite else -1.0
        t, A = max(prove, key=voto)
        x = {"gruppo": g, "fonte": str(fonte[fuori][0]), "droni": sum(s["droni"] for s in segs if s["gruppo"] == g and s["uno"]),
             "prova": t.number, "scelta_sugli_altri": idf1(A[fuori].sum(0)),
             "preset_f1_pi": idf1(pf[fuori].sum(0)) if pf is not None else None, "migliore_su_tutto": idf1(Ab[fuori].sum(0))}
        cv.append(x)
        righe.append(f"{g:8s} {x['fonte']:10s} {x['droni']:6d} {x['scelta_sugli_altri']:18.3f} "
                     f"{x['preset_f1_pi'] if pf is not None else float('nan'):14.3f} {x['migliore_su_tutto']:18.3f}")
    righe += ["", "parametri: " + " ".join(f"{k}={v:.3g}" for k, v in best.params.items())]
    (RES / f"kalman_crop_{nome}_val.txt").write_text("\n".join(righe) + "\n")
    (RES / f"kalman_crop_{nome}_val.json").write_text(json.dumps({
        "split": "val", "prove": len(prove), "prove_nel_vincolo": len(ok), "limite_aerei": limite,
        "migliore": {"prova": best.number, "idf1": best.value, "parametri": best.params | {"rescan": 0},
                     "metriche": metriche(Ab, fonte)},
        "note": {n: metriche(A, fonte) for n, A in noti}, "gruppo_fuori": cv,
        "fissi": {"rq": rq("val")["tutte"], "rs": json.loads((RES / "rs_val.json").read_text())["tutte"], "max_crops": 1}},
        indent=1, default=float))
    print("\n".join(righe))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=1000), ap.add_argument("--proc", type=int, default=22)
    ap.add_argument("--entro", help="HH:MM: dopo quest'ora nessuna prova nuova, poi il rapporto")
    ap.add_argument("--prova", action="store_true", help="8 segmenti corti, studio e file a parte (idf1_prova)")
    a = ap.parse_args()
    _verifica()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    nome, fine = "idf1_prova" if a.prova else "idf1", None
    if a.entro:
        h, m = map(int, a.entro.split(":"))
        d = datetime.now().replace(hour=h, minute=m, second=0)
        fine = (d if d > datetime.now() else d + timedelta(days=1)).timestamp()
    segs = segmenti(a.prova)
    limite = json.loads((RES / "kalman_crop_f1_val.json").read_text())["detector"]["totale"]["aerei_come_drone"]
    st = apri(nome)
    if not st.trials:
        for n, p in gia_note():
            st.enqueue_trial(p, user_attrs={"nome": n})
    resto = max(a.trials - sum(t.state.is_finished() for t in st.trials), 0)
    if resto:
        with mp.get_context("spawn").Pool(a.proc) as pool:
            pool.map(cerca, [(nome, resto // a.proc + (i < resto % a.proc), a.prova, limite, fine) for i in range(a.proc)],
                     chunksize=1)
    rapporto(apri(nome), segs, limite, nome)


if __name__ == "__main__":
    main()

# Test finale (cap. 11 della tesi)

Esame sul test set, una volta sola, alla fine del progetto. Qui per ora solo la parte che si fa sul val.

## Soglia di confidenza (01/12/2026)

**Domanda**: soglia unica (massimo dell'F1 medio sulle 4 classi) o soglia per classe, per P- (`e7d00a5f`) e S- (`21d2b4bd`)?
**Come**: `soglia_val.py`, val di Ultralytics con `nms=False`, conf 0,001, curve F1 per classe (circa 2 min di GPU).

| modello | soglia unica | F1 medio | F1 medio, soglie per classe | soglia drone | F1 drone: unica → propria |
|---|---|---|---|---|---|
| P- | 0,27 | 0,802 | 0,812 | 0,10 | 0,805 → 0,822 |
| S- | 0,26 | 0,850 | 0,859 | 0,04 | 0,853 → 0,869 |

**Scelta**: soglia unica (decisione 10 del masterplan). Il guadagno delle soglie per classe viene quasi tutto da una soglia
drone molto bassa, che accetta le detection deboli che chiamano drone aerei ed elicotteri lontani. Il tracker ha le sue
soglie, tarate con Optuna.

## Detector sul test (06/12/2026, una sola esecuzione)

**Come**: `detector_test.py` (5 min di GPU). P- (`e7d00a5f`, `d4e3f9b4`, `a51b0b16`) e S- (`21d2b4bd`, `99647a69`,
`12af154d`), seed 0, 1, 2, su val e test: val di Ultralytics (`nms=False`, conf 0,001), P, R e FP per immagine alla
soglia unica del val (IoU 0,5), AP per fascia; solo seed 0: S- e P- sul crop 256 con la regola del deploy.
Uscita: `results/detector_test.{json,txt}`, log `runs_detector_test.log`.

| modello | split | mAP50 | mAP50-95 | P | R | FP/img |
|---|---|---|---|---|---|---|
| P- | val | 0,836 ± 0,002 | 0,568 ± 0,002 | 0,847 | 0,778 | 0,180 |
| P- | test | 0,787 ± 0,006 | 0,560 ± 0,004 | 0,775 | 0,752 | 0,269 |
| S- | val | 0,880 ± 0,006 | 0,615 ± 0,002 | 0,891 | 0,846 | 0,132 |
| S- | test | 0,838 ± 0,001 | 0,616 ± 0,004 | 0,825 | 0,825 | 0,215 |

- mAP50-95 stabile (P- -0,008, S- +0,001); mAP50 -0,04/-0,05, quasi tutto dagli uccelli (AP50 -0,15 e -0,14).
- Droni: AP50-95 sale di circa 0,04. Per fascia (test, seed 0) P- a 640 perde i droni sotto 32 px (AP50 0,043 in
  8-16, 0,346 in 16-32; sul val 0,550 e 0,611); S- sul crop li trova (0,889 e 0,872).
- Raggio (tesi, sec:ch11-raggio): p_min con AP50 drone ≥ 0,5: P- 32 px (circa 40 m), S- sul crop 8 px (circa 155 m).

## Tracker sul test (01/12/2026)

`tracker_test.py`: `results/tracker_test_pi.*` (configurazione del Pi, usata nella tesi) e `tracker_test_optuna.*`.
Commento in `docs/risultati_tracker.md` (Efficacia sul test).

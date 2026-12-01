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

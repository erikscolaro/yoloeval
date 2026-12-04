# Core e frequenza sul Raspberry Pi 5

**Scopo**: capire quanto la latenza scala con 1, 2 e 4 core e con 1,5, 2,0 e 2,4 GHz, e quali combinazioni rispettano
il budget, per P- a 640×640 (SCAN), S- a 640×640 e S- a 256×256 (TRACK).

**Stato**: chiuso il 01/12/2026 (27 celle per modello, nessuna fallita).

## Setup

- **Modelli**: pesi seed 0 della griglia, P- `e7d00a5f`, S- `21d2b4bd`; OpenVINO fp16.
- **Misura**: `stage=benchmark`, `benchmark_app`, 3 ripetizioni; `compute_target` cpu_1, cpu_2, cpu_4 e
  `freq_target` low (1,5 GHz, powersave), mid (2,0 GHz, userspace), max (2,4 GHz, performance) da
  `conf/hardware/rpi5.yaml`. Solo latenza (`eval.map_on_target=false`). Senza overclock: c'è già `overclock_rpi5`.

```bash
flock runs/.pi.lock experiments/benchmark/core_frequenza_rpi5/rifai.sh
.venv/bin/python experiments/benchmark/core_frequenza_rpi5/riassunto.py   # results/riassunto.csv, tab_core_frequenza.tex, core_frequenza.{png,pdf}
```

## Risultati

Latenza mediana (ms), mediana delle 3 ripetizioni; scalatura = latenza con 1 core / latenza della riga, a 2,4 GHz.

| modello e ingresso | core | 1,5 GHz | 2,0 GHz | 2,4 GHz | scalatura |
|---|---|---|---|---|---|
| P- 640×640 | 1 | 128,6 | 97,3 | 81,4 | 1,00 |
| | 2 | 68,7 | 52,5 | 44,3 | 1,84 |
| | 4 | 38,3 | **30,2** | **25,9** | 3,14 |
| S- 640×640 | 1 | 682,5 | 518,6 | 436,2 | 1,00 |
| | 2 | 368,9 | 282,4 | 239,1 | 1,82 |
| | 4 | 200,4 | 157,5 | 136,3 | 3,20 |
| S- 256×256 | 1 | 108,6 | 82,4 | 69,2 | 1,00 |
| | 2 | 61,3 | 47,0 | 39,9 | 1,74 |
| | 4 | 35,9 | **28,2** | **24,5** | 2,82 |

In grassetto: nel budget (30,3 ms a 640×640, 32,3 ms per un crop 256×256).

## Commento

- Con 2 core la scalatura è vicina all'ideale (1,74-1,84); con 4 scende a 3,1-3,2 a 640 e a 2,82 per il crop: a
  256×256 ogni strato ha meno lavoro da dividere fra i thread.
- Con 1 core la frequenza agisce in modo quasi lineare (1,57-1,58 volte da 1,5 a 2,4 GHz, rapporto 1,6); con 4 core
  1,47-1,48. Una parte del tempo non segue il clock dei core; probabile la memoria, non misurato.
- Nel budget solo 4 core a 2,4 e 2,0 GHz (P- a 2,0 GHz al limite). Con 2 core servirebbe un modello circa 1,5 volte
  più veloce di P-: conferma la nota del 16/11, le misure principali restano a 4 core e 2,4 GHz.

## Limiti

- 3 core non misurati; overclock solo su P e N D126 (`overclock_rpi5`).
- Una sola scheda, una sessione di misura.

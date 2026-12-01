# Seed di conferma delle baseline

**Scopo.** Allenare con i seed 1 e 2 le baseline che entrano nei confronti finali, per riportarle come
media ± deviazione standard e misurare per la prima volta il rumore fra seed (masterplan 2e, scelta 8).
I 5 run di P già su disco sono ablazioni di augmentation a seed 0, non seed.

**Setup.** Ricetta `conf/train/default.yaml`, 300 epoche, da zero, 640×640. Cambia solo `train.seed`.

| modello | seed 0 (c'è già) | seed 1, 2 |
|---|---|---|
| P- (0.125, D101) | `e7d00a5f` | questo esperimento |
| P (0.125, D126, `yolo26p`) | `59d8534a` | questo esperimento |

**Comando.** `experiments/train/seed_conferma/rifai.sh` (circa 10–12 h: tre training in parallelo, poi il quarto).
I pesi vanno in `artifacts/weights/`, i log in `runs/`.

**Risultati.** Finiti il 28/11, tutti exit 0. mAP50 / mAP50-95 sul val:

| modello | seed 0 | seed 1 | seed 2 | media ± dev. std. |
|---|---|---|---|---|
| P- | 0,8375 / 0,5702 | 0,8346 / 0,5660 | 0,8374 / 0,5686 | 0,8365 ± 0,0017 / 0,5683 ± 0,0021 |
| P | 0,8416 / 0,5726 | 0,8322 / 0,5691 | 0,8397 / 0,5704 | 0,8378 ± 0,0050 / 0,5707 ± 0,0018 |

La differenza fra P e P- (0,001–0,002) sta dentro il rumore fra seed.

**Limiti.** Tre seed sono pochi per stimare la deviazione standard: si riporta come ordine di grandezza.

## Seed 1 e 2 di S- e della potata con temperatura (dal 01/12/2026)

**Comando.** `installa_notte.sh` crea tre timer di systemd `--user`: `notte-seed` (avvio alle 18:00 del 01/12 di
`notte.sh`), `notte-pausa` (9:00, congela il servizio) e `notte-riprendi` (17:00, lo scongela). Dalle 9 alle 17 la
workstation è del collega. `notte.sh` fa due code in parallelo: S- (0.5 D101) seed 1 poi 2, e la potata da zero della
ricerca `51f642f1` seed 1 poi 2. A fine lavoro toglie i timer. Log in `runs/notte.log`. I timer sopravvivono al
logout (linger), non a un riavvio.

**Risultati.** Da riempire.

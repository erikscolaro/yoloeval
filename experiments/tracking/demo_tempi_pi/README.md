# Tempi per fotogramma della demo sul Pi 5

Domanda: nella demo vera (`tools/demo_pi.py`, P- in SCAN, S- sul crop 256 in TRACK) quanto costa ogni fotogramma, e quanti fotogrammi superano il budget di 33,3 ms?

Condizioni: Raspberry Pi 5, OpenVINO fp16, 4 core a 2,4 GHz (governor performance durante la misura, poi ondemand), ventola al massimo. 49 video di val (tutti Svanström, 15 360 fotogrammi), preset F2 e F1. Il tempo è `CropTracker.step` (campo `ms` di `--meta`), senza la lettura del video (0,7 ms). Il primo fotogramma è escluso.

Rifare:

    MODI="f2 f1" experiments/tracking/demo_tempi_pi/rifai.sh     # circa 9 min per preset, lock del Pi
    .venv/bin/python experiments/tracking/demo_tempi_pi/riassunto.py

## Risultati (`results/riassunto.txt`)

| Preset | Stato | n | mediana | p99 | max (ms) |
|---|---|---:|---:|---:|---:|
| F2 | SCAN | 5073 | 32,5 | 33,6 | 39,7 |
| F2 | TRACK | 10286 | 26,7 | 28,3 | 44,6 |
| F1 | SCAN | 4416 | 32,6 | 33,5 | 46,0 |
| F1 | TRACK | 10943 | 27,0 | 28,8 | 45,0 |

Media aggregata 28,7 ms (34,9 fps) per tutti e due i preset; TRACK 67 % (F2) e 71 % (F1).

## Commento

- Oltre 33,3 ms: 151 fotogrammi con F2 (1,0 %), 90 con F1 (0,6 %), quasi tutti in SCAN (143 e 86).
- I massimi sono isolati: in TRACK è la prima inferenza di S- di un video (V_AIRPLANE_008), in SCAN pochi fotogrammi consecutivi (V_DRONE_105, 41,8-46,0 ms).
- Con la lettura del video la media è 29,4 ms (34 fps): coerente con il 28-29 ms della misura precedente.
- Limite: val solo Svanström; su Anti-UAV la quota di TRACK è diversa.

Usato nella tesi: cap. 10, tabella `tab:ch10-distribuzione`.

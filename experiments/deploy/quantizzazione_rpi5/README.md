# Quantizzazione sul Raspberry Pi 5 (modelli attuali)

**Scopo**: rifare il confronto fp32 / fp16 / int8 del 16/11 con i modelli e il dataset attuali, su P-, N-, S- a
640×640 e S- a 256×256 (crop del tracker).

**Stato**: chiuso il 01/12/2026. onnxruntime int8 su N- riavvia il Pi (3 su 3): una sola ripetizione della ricetta
parziale su N-, onnxruntime saltato su N- (completa) e su S-.

## Setup

- **Pesi**: seed 0 della griglia, P- `e7d00a5f`, N- `2fb456ee`, S- `21d2b4bd`.
- **Varianti**: OpenVINO fp32, fp16, int8 NNCF; onnxruntime int8 parziale (`int8`: Conv/Gemm/MatMul) e completo
  (`int8_full`: tutto tranne la coda della testa). Calibrazione su 511 immagini.
- **Latenza**: 3 ripetizioni, 4 core, 2,4 GHz performance, strumenti C++ (`benchmark_app`, `onnxruntime_perf_test`).
- **mAP50-95** sul val: sul Pi per fp16 e per l'int8 di P- e N- (NNCF), sulla workstation per fp32, per onnxruntime
  parziale su N- e per S- (stesso artefatto). La mAP di S- a 256 è sul fotogramma intero ridotto: solo indicativa.

```bash
flock runs/.pi.lock experiments/deploy/quantizzazione_rpi5/rifai.sh
.venv/bin/python experiments/deploy/quantizzazione_rpi5/riassunto.py   # results/riassunto.csv, tab_quantizzazione.tex, quantizzazione.{png,pdf}
```

## Risultati

Latenza mediana delle 3 ripetizioni (ms) e mAP50-95; variazioni rispetto all'fp16 OpenVINO dello stesso modello.

| modello | variante | latenza | Δ | mAP50-95 | Δ |
|---|---|---|---|---|---|
| P- | OpenVINO fp32 | 35,9 | +38% | 0,570 | +0,001 |
| P- | OpenVINO fp16 | 25,9 | rif. | 0,569 | rif. |
| P- | OpenVINO int8 (NNCF) | 37,0 | +43% | 0,574 | +0,005 |
| P- | onnxruntime int8 parziale | 57,9 | +123% | 0,552 | -0,017 |
| P- | onnxruntime int8 completo | 26,4 | +2% | 0,560 | -0,009 |
| N- | OpenVINO fp32 | 83,5 | +57% | 0,594 | 0,000 |
| N- | OpenVINO fp16 | 53,3 | rif. | 0,594 | rif. |
| N- | OpenVINO int8 (NNCF) | 75,9 | +42% | 0,595 | +0,001 |
| N- | onnxruntime int8 parziale (1 ripetizione) | 115,5 | +117% | 0,585 | -0,009 |
| S- | OpenVINO fp32 | 249,2 | +83% | 0,609 | +0,001 |
| S- | OpenVINO fp16 | 136,2 | rif. | 0,608 | rif. |
| S- | OpenVINO int8 (NNCF) | 180,6 | +33% | 0,609 | 0,000 |
| S- 256 | OpenVINO fp32 | 39,5 | +61% | 0,483 | 0,000 |
| S- 256 | OpenVINO fp16 | 24,5 | rif. | 0,484 | rif. |
| S- 256 | OpenVINO int8 (NNCF) | 31,9 | +30% | 0,476 | -0,007 |

## Commento

- Confermato il quadro del 16/11: latenze entro 0,3 ms e mAP entro 0,001. Nessun int8 è più veloce dell'fp16.
- L'fp32 di OpenVINO costa il 38-83% in più a parità di mAP: meno del 2,2× di NCNN.
- Il riavvio del Pi con onnxruntime int8 su N- si ripete: causa non accertata.
- Il deploy resta fp16 OpenVINO, anche per S- sul crop.

## Limiti

- Un seed per modello; la mAP int8 di S- è sulla workstation.

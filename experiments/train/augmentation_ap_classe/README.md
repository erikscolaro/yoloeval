# AP per classe delle varianti di augmentation (01/12/2026)

**Domanda**: AP50 e AP50-95 dei droni delle cinque varianti di augmentation di P (tesi, cap. 6, `tab:ch6-augmentation`),
che erano solo nel testo vecchio.

**Come**: val di Ultralytics di `best.pt` sul val di VEDETTA, imgsz 640, `nms=False` (testa one-to-one, come la val del
training). Varianti: (a) `8e4573b7`, (b) `de935b27`, (c) `59d8534a`, (d) `18c874ab`, (e) `5da39945`.
Rifare: `.venv/bin/python experiments/train/augmentation_ap_classe/val_per_classe.py` (circa 5 min sulla GPU).

**Risultati** (`results/ap_per_classe_val.json`; copia per run in `artifacts/weights/.../ap_per_classe_val.json`):

| variante | mAP50-95 (meta) | mAP50-95 (val) | AP50 droni | AP50-95 droni |
|---|---|---|---|---|
| a | 0,5681 | 0,5680 | 0,844 | 0,587 |
| b | 0,5726 | 0,5720 | 0,836 | 0,552 |
| c | 0,5726 | 0,5722 | 0,875 | 0,583 |
| d | 0,5690 | 0,5688 | 0,859 | 0,575 |
| e | 0,5625 | 0,5628 | 0,843 | 0,565 |

Le AP dei droni coincidono con quelle del vecchio capitolo (4/11). Attenzione: senza `nms=False` Ultralytics applica
l'NMS sopra la testa one-to-one e la mAP sale di 0,005-0,012 in modo diverso per variante, cambiando l'ordine.

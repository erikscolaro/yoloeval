# yolo-bench

Rilevamento e tracciamento di droni in tempo reale su CPU ARM: il codice, le misure e gli esperimenti della tesi
"Rilevamento e tracciamento di droni in tempo reale su CPU ARM" (`~/Desktop/tesi`).

Il caso d'uso è una torretta a terra con camera RGB che guarda il cielo. Le classi sono quattro: drone, aereo,
elicottero e uccello. Il requisito è 30 fps su un Raspberry Pi 5, cioè 33,3 ms dal frame alle box. La repo misura latenza e accuratezza di YOLO26 sulla
scheda e confronta quattro leve dentro quel budget:

1. la scelta della rete in una griglia scalata (8 larghezze × 3 profondità);
2. precisione numerica e backend (fp16, int8, OpenVINO, onnxruntime, NCNN);
3. la potatura guidata dalla latenza, con [yolopit](https://github.com/erikscolaro/yolopit) (PIT di PLiNIO) e uno
   stimatore della latenza del Pi;
4. il modo d'uso del detector: un tracker con filtro di Kalman e crop.

Dataset: **VEDETTA**, un solo dataset per training, potatura e misure, costruito e congelato nella repo
`~/Desktop/vedetta` (sei fonti pubbliche, 640×512, split per gruppi di sessioni; regole e procedura nel suo README).

## Risultati in breve

Tutte le misure sono su Raspberry Pi 5, OpenVINO fp16, 4 core a 2,4 GHz, ventola al massimo. Le scelte sono fatte sul validation set, mentre il test set è stato aperto una volta sola.

| leva | esito |
|---|---|
| griglia di modelli | conta la larghezza, non la profondità: mAP50-95 da 0,531 a 0,624; la profondità maggiore costa il 31-36% di latenza per al più un punto. Nel budget vince **P-** (larghezza 0,125, 101 strati): 25,7 ms, mAP50-95 0,570 |
| int8 | mai più veloce dell'fp16 sul Pi (nessuna istruzione int8 dedicata); la coda della testa one-to-one deve restare in virgola mobile |
| backend e tiling | NCNN vince solo su P (2,3 ms); il tiling dei primi strati guadagna poco e solo sullo strato 0 |
| potatura | stimatore di latenza con errore del 3,0% al p95 (MAC: 26,9%); la rete potata migliore arriva a 0,567, alla pari con P- |
| **tracker** | SCAN con P- sul frame intero, TRACK con S- su un crop 256 attorno al Kalman: F2 sui droni da 0,666 (P- da solo) a **0,718** sul val, aerei ed elicotteri chiamati drone dallo 0,13% invece del 3,2% |
| sistema sul Pi | 28-29 ms per frame in media, due modelli in 218 MB, cambio di modello ≤ 0,3 ms; SCAN al limite, picchi fino a 46 ms nell'1% dei frame |
| test | P- perde 0,008 di mAP50-95, S- invariato; sui video di Svanström il tracker porta l'F1 sui droni da 0,09 a 0,33 (F2) e 0,46 (F1) |

Il dettaglio di ogni numero è nella tesi e negli esperimenti (`experiments/README.md`).

## Installazione

Workstation (Python 3.11-3.13):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements/x86_64.txt       # include yolopit e PLiNIO
sudo apt install pandoc                              # solo per l'HTML del report
```

Board: alias SSH in `~/.ssh/config` (nessuna credenziale nel repo) e `sudo` senza password per i comandi di tuning
(`nvpmodel`, `jetson_clocks`, `cpufreq`). Poi:

```bash
python run.py stage=provision hardware=rpi5          # Pi senza acceleratore
python run.py stage=provision hardware=rpi5_axelera  # Pi con Metis: driver e container SDK
python run.py stage=provision hardware=jetson_orin
```

Board nuova, con solo un utente con sudo (es. `admin`), la prima volta da terminale:

```bash
python run.py stage=provision hardware=rpi5 stage.bootstrap=admin@pi.local
```

crea l'utente `bench` senza password, con sudo senza password e la chiave SSH di questo PC, e aggiunge l'alias `rpi5`
a `~/.ssh/config`. Il dataset viene copiato sulle board da solo al primo uso.

## Uso: `run.py`

Un solo entry point con configurazione [Hydra](https://hydra.cc): ogni asse è un gruppo in `conf/`, ogni campo è
documentato in [`lab/config_doc/`](lab/config_doc/).

### Assi

| gruppo / chiave | valori |
|---|---|
| `model` | `yolo26f`, `yolo26p`, `yolo26n`, `yolo26s`, `yolo26m`; `model.depth=D101\|D126\|D170` (sigle `-`, nessuna, `+`); larghezze intermedie con `model=yolo26 model.width=0.1875` |
| `deploy` | `640` (riferimento), `640x384`, `640x512`, `480p`, `720p`, `1080p`; `crop128`, `crop256`, `crop512` (crop del tracker); `crop256_b2`, `_b4`, `_b8` (2, 4, 8 crop in un batch) |
| `rep` | passata della misura: `rep=0,1,2` per la mediana di 3 passate |
| `strategy` | `baseline`, `pit_latency` (DUCCIO sulla latenza stimata del Pi), `pit_standard`, `pit_duccio`, `pit_auto` |
| `quantization` | `fp32`, `fp16`, `int8` (PTQ di Conv, Gemm e MatMul), `int8_full` (quasi tutti i nodi) |
| `backend` | `onnxruntime`, `onnxruntime_py`, `tensorrt`, `openvino`, `openvino_qdq`, `ncnn`, `axelera` |
| `hardware` | `wks4_rtx6000`, `jetson_orin`, `rpi5`, `rpi5_axelera` |
| `freq_target` | profili della board (`maxn`, `w30`, `w15` sulla Jetson; `max`, `mid`, `low` sul Pi); sempre indicato sulle board |
| `compute_target` | `gpu`, `cpu_1`, `cpu_2`, ..., `axelera` (quelli dichiarati dalla board; vuoto = tutti) |
| `train`, `finetune` | argomenti di training di Ultralytics: `default` è la ricetta unica, `random` salva i pesi casuali senza allenare; `finetune=scratch` allena il potato da zero |
| `target` | profilo di deploy: condizioni di misura, budget e LUT (`rpi5_640`), letto da `select` e `pit_latency` |

Un `freq_target` o `compute_target` che la board non dichiara è un errore immediato.

### Stadi

Si lanciano in quest'ordine; ognuno salta quello che trova già in cache.

| stadio | dove | cosa produce |
|---|---|---|
| `provision` | board | driver, runtime e dataset sulla board |
| `train` | workstation | pesi allenati da zero in `artifacts/weights/` |
| `select` | workstation | modello di partenza per il profilo `target`, in `results/select/` (non misura niente) |
| `search` | workstation | solo strategie pit: modello potato in `artifacts/search/` |
| `finetune` | workstation | solo strategie pit: fine-tuning del potato in `artifacts/finetune/` |
| `probe` / `probe_edge` / `probe_p1` / `layers_b1` | board | N che premia l'hardware, in `results/probe/`; catene di strati |
| `roofline` / `roofline_edge` | board | picco di calcolo e banda, in `results/roofline/` |
| `export` | workstation (ONNX) o board (TensorRT, Axelera) | `artifacts/exports/`, con MAC e byte del modello |
| `benchmark` | board | un JSON per cella in `results/` |

I preset `_edge` usano reti più piccole e meno iterazioni, adatti al Pi e alla CPU della Jetson.

Ogni cella registra latenza (media, mediana, p90/p95/p99, batch 1, con il tool nativo del backend), mAP (una volta
per artefatto), energia dove ci sono sensori, temperatura, throttling, frequenze, versioni, validazione numerica
contro l'fp32, strategia e complessità del modello.

### Esempi

```bash
# latenza con pesi casuali
python run.py -m stage=train train=random model=yolo26f,yolo26p,yolo26n,yolo26s,yolo26m
python run.py -m stage=export train=random model=yolo26n deploy=480p,720p,1080p quantization=fp16 backend=openvino
python run.py -m stage=benchmark rep=0,1,2 train=random model=yolo26n deploy=480p,720p,1080p \
  quantization=fp16 backend=openvino hardware=rpi5 freq_target=max compute_target=cpu_4

# training della griglia
python run.py -m stage=train train=default model=yolo26f,yolo26p,yolo26n,yolo26s,yolo26m model.depth=D101,D126,D170

# baseline contro potati
python run.py -m stage=search   strategy=pit_latency
python run.py -m stage=finetune strategy=pit_latency
python run.py -m stage=export    strategy=baseline,pit_latency quantization=fp16 backend=openvino
python run.py -m stage=benchmark strategy=baseline,pit_latency quantization=fp16 backend=openvino \
  hardware=rpi5 freq_target=max compute_target=cpu_4

# più target di DUCCIO (stessi override per finetune, export e benchmark)
python run.py -m stage=search strategy=pit_duccio strategy.search.regularizer.target.ops=30%,40%,50%
```

`pit_auto` prende N dal probe onnxruntime con stessa board e precisione, per qualunque backend, sul compute target
`strategy.n_source` (default `cpu_1`); se il probe manca, la ricerca lo lancia da sola e poi riparte.

### Strategie

Una strategia (`conf/strategy/`) contiene la configurazione della ricerca PIT: argomenti di Ultralytics più i gruppi
di yolopit.

```yaml
name: pit_duccio
method: pit                  # ultralytics = baseline
search:
  epochs: 30
  lr0: 0.001
  pit:  {n: 16, remainder: true, warmup_epochs: 0, ema: false}    # n: auto -> dal probe
  nas:  {optimizer: AdamW, lr0: 0.01, lrf: 1.0, cos_lr: false}
  regularizer: {mode: duccio, target: {ops: 50%}}                 # oppure
  # regularizer: {mode: standard, lambda: {ops: 1.0, params: 0.0}}
```

- Target DUCCIO sul modello intero, assoluti (`1.2G`, `800M`, o in ms con `pit_latency`) o in % del modello di
  partenza; sotto il minimo raggiungibile la ricerca si ferma con un errore.
- Le MAC della ricerca sono a `deploy.imgsz`: yolopit calcola i costi solo su ingressi quadrati, per 480p/720p/1080p
  va indicato `pit.trace_imgsz`.

### Opzioni

| flag | effetto |
|---|---|
| `+dry_run=true` | mostra cosa verrebbe fatto, senza eseguire |
| `--cfg job --resolve` | stampa la config risolta |
| `+force=true` | rifà benchmark, probe e roofline già fatti |
| `+retry_failed=true` | riprova le celle fallite |
| `+force_retrain=true` / `+force_search=true` / `+force_finetune=true` / `+force_reexport=true` | rifà quello stadio |
| `+allow_reboot=true` | permette il riavvio della board per i cambi di profilo |
| `skip_invalid=false` | ferma lo sweep su una cella non valida invece di saltarla |
| `continue_on_error=false` | ferma lo sweep alla prima cella fallita |

`hydra/launcher=joblib` va bene per training ed export, **mai** per benchmark, probe o roofline: misure in parallelo
sullo stesso hardware non valgono niente.

## Launcher

`lab/launcher` (bash, dalla root, o dall'icona sul desktop) compone righe di comando di `run.py` e degli script senza
modificare nessuno YAML: tutto è un override Hydra.

- **ricette** (`lab/ricette/<nome>.ricetta`): step e override pronti. Prima riga `# descrizione`, poi `step a b c` e
  una riga `set chiave=valore` per override.
- **step, modello, profilo, parametri**: una catena costruita a mano, con l'help di ogni campo da `lab/config_doc/`.
- **predict**: detector, Kalman o tracker con crop dal vivo su video o sequenze (`tools/predict_video.py`). Le ricette
  sono in `lab/ricette/predict/`: deploy F2 e F1 (tracker con maschera), solo Kalman con i preset di Optuna, solo
  detector P- e S-. La voce hardware sceglie workstation o Pi con gli stessi parametri.
- **storico**: i run lanciati, con log, esito, rilancio e stop. I log vanno in `runs/`.
- **strumenti**: `scripts/*.sh`, `tools/*.py` e i `rifai.sh` degli esperimenti.
- **utilità**: stato della macchina e del Pi, test, misure per esito, report, artefatti, split del dataset,
  validazione di un modello, pulizia dei log di Hydra.

Le misure sul Pi (dal launcher o dagli script) prendono il lock `runs/.pi.lock`: una alla volta.

## Tracker

Il sistema finale (`src/tracking.py`, `src/crop_tracker.py`) ha due stati.

- **SCAN**: P- cerca sul frame intero (il video ridotto a 640 di lato lungo con `INTER_AREA`).
- **TRACK**: a oggetto confermato, un filtro di Kalman a velocità costante (stato `[cx, cy, w, h, vx, vy, vw, vh]`,
  rumore di processo white-noise acceleration, rumore di misura proporzionale alla box) predice dove sarà; S- guarda
  solo un crop 256×256 attorno alla predizione, a scala nativa (nessun ingrandimento digitale), con margine dato
  dall'incertezza del filtro. Dopo alcuni frame senza detection si torna in SCAN.

Un crop alla volta: con 2 crop S- costa 44 ms, fuori budget. La classe della traccia è a voto sulla sua storia
(`vote`), così un drone non diventa un uccello per un frame sbagliato.

I parametri (soglie, crop, durata delle tracce, rescan, voto) li ha scelti Optuna sui video del validation set, in due
preset: **F2** (più recall, meno droni persi) e **F1** (meno falsi allarmi), in
`experiments/tracking/taratura_kalman_crop/results/kalman_crop_f{2,1}_val.json`. Il launcher usa questi valori senza
override; gli override si danno a mano.

| stato, sul Pi | ms per frame |
|---|---|
| SCAN (P- a 640 + Kalman) | 33,2 |
| TRACK (S- sul crop + Kalman) | 27,5 |
| demo, media misurata | 28-29 |

Disegnare sul Pi costa: circa 10 ms a schermo intero. Per questo la demo manda le box alla workstation, che disegna.

```bash
python -m tools.predict_video --help         # prova dal vivo sulla workstation (o dal launcher, predict)
scripts/demo_pi.sh avvia f2                  # demo sul Pi, visore sulla workstation (tools/vedi_demo_pi.py)
scripts/demo_pi.sh fine                      # spegne la demo e libera il Pi per i benchmark
```

Limiti noti: valutazione per frame e non di continuità della traccia; un bersaglio alla volta; codice fuori dal
modello in Python (circa 0,9 ms per crop); camera fissa (il Kalman non riceve gli angoli di una torretta).

## Stimatore di latenza

La potatura `pit_latency` punta a un budget in millisecondi grazie a uno stimatore differenziabile della latenza del
Pi (`src/lut/`, costruito con `scripts/build_lut.sh`):

```
latenza_rete = C + Σ_f a_f · Σ_{strati s in f} LUT_f(c_in,s , c_out,s)
```

- **LUT_f**: latenza misurata sul Pi di una convoluzione isolata (con bias e SiLU) per ogni famiglia f (kernel,
  stride, mappa di uscita; 13 famiglie), a passo 2 sui canali: 71.328 punti.
- **a_f**: correzione della famiglia dentro la rete (cache, layout, fusioni), comune a tutte le architetture.
- **C**: quello che non si pota (C2PSA, PSABlock, Detect, nodi non convoluzionali), uno per architettura, tarato sulla
  rete intera.

Validazione leave-one-architecture-out su 750 reti potate a caso di 15 architetture (`experiments/pruning/b4r_composizione`):

| stimatore | mediana | p95 | p99 |
|---|---|---|---|
| C + β·MAC | 7,2% | 26,9% | 31,4% |
| somma LUT + C | 2,9% | 10,2% | 12,9% |
| **C + Σ a_f · LUT** | **0,9%** | **3,0%** | **4,1%** |

L'errore mediano è pari al rumore fra due ripetizioni della stessa rete (1%). Vale per una sola configurazione
(OpenVINO fp16, 4 core, 2,4 GHz, 640×640): per altre servono tabelle nuove.

## Tool e figure

I moduli in `tools/` si usano fuori dallo sweep, su `results/` e `artifacts/` già scritti, dalla root:

```bash
python -m tools.report                              # lab/reports/<data>/ e lab/reports/latest
python -m tools.results riepilogo | falliti         # misure per esito, fallite e perché
python -m tools.aggregate [--csv]                   # lab/reports/data.parquet con tutte le misure
python -m tools.roofline                            # lab/reports/roofline/: efficienza e confronto con la baseline
python -m tools.artifacts ls | show SLUG | prune [--apply]   # cache di pesi ed export
```

Le opzioni sono in `--help`. Gli script delle figure si lanciano come file (`python tools/<nome>.py`, uso nella
docstring) e senza cartella di uscita scrivono in `docs/figures/<nome>/`:

| script | figura |
|---|---|
| `figure_griglia.py` | mAP della griglia larghezza × profondità |
| `figura_pareto.py` | fronte di Pareto mAP-latenza |
| `figure_sintesi.py` | latenza per ingresso contro il budget (con `--risultati results`, altrimenti dati di esempio) |
| `figure_guadagno_latenza.py` | mAP per ms e spazio di potatura per architettura |
| `curva_fbeta.py` | curva F-beta per classe contro la soglia di confidenza |
| `search_channels.py`, `canali_famiglie.py` | canali tenuti da una ricerca PIT, per strato e per famiglia |

Stile comune in `tools/plots.py` (`TESI_STYLE`, `TESI_W`, `PAL`, `dec`) e `tools/tesi.mplstyle`: larghezza del testo
della tesi, font ≥ 7 pt, virgola decimale, palette controllata per il daltonismo, PDF vettoriali.

## Esperimenti

Un esperimento per cartella in `experiments/<area>/<nome>/`, con README (scopo, esito), `rifai.sh` o lo script che lo
rifà e i risultati. Indice in [`experiments/README.md`](experiments/README.md). Le figure e le tabelle della tesi
vengono da lì: ogni figura della tesi ha un commento `% FONTE` con lo script che la produce. I risultati sono anche su
wandb, progetto `yolo-bench`.

## Struttura

```
run.py        entry point Hydra
conf/         un gruppo per asse (stage, model, deploy, train, strategy, finetune, target, dataset,
              quantization, backend, hardware, eval, logging)
src/models.py architetture YOLO26 per larghezza e profondità
src/stages/   train, select, search, finetune, probe, roofline, export, benchmark
src/lut/      LUT di latenza del Pi 5, reti B4-R e fit dello stimatore
src/tracking.py, src/crop_tracker.py   Kalman e tracker con crop
src/probe/, src/backends/, src/remote/, src/measure/, src/validation/
tools/        report, aggregate, roofline, artifacts, figure, predict_video, demo sul Pi
scripts/      provision delle board, requirements, demo sul Pi, catene di run lunghi
lab/          launcher, ricette, riferimento della config (config_doc), template del report
experiments/  un esperimento per cartella; indice in experiments/README.md
docs/figures/ figure prodotte dai tool (non versionate)
```

## Da sapere

- **Testa di YOLO26.** Ovunque one-to-one (`nms=False`); l'export registra la testa usata davvero
  (`val_actual_e2e`). Senza NMS il post-processing ha costo fisso e la latenza non dipende dai pesi.
- **Engine non portabili.** TensorRT e Axelera si compilano sulla board; la workstation produce solo `.pt` e `.onnx`.
- **Axelera.** Quantizza da sé in int8: le celle `axelera + fp32` vengono saltate.
- **Caldo.** Il tool aspetta il raffreddamento prima di ogni misura e registra l'ordine di esecuzione. Sul Pi la
  ventola resta al massimo.
- **onnxruntime int8 sul Pi** riavvia la scheda su N- e S-: quelle misure mancano.

## Test

```bash
pytest
```

Verificano soprattutto gli errori silenziosi: chiavi di cache (training e ricerca non dipendono dall'hardware), parser
sui veri output dei tool, probe, roofline, config documentata.

## Limiti

- Una sola scheda e una sola configurazione di misura per i risultati finali.
- Solo PTQ, niente QAT; nessun backend per la DX-M1.
- Probe e roofline solo con onnxruntime.
- mAP degli export solo a ingresso quadrato: per i set di deploy non quadrati si usa il `.pt`.
- Nessun isolamento dei core (`isolcpus`).

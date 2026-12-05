### SkyScout

**Do Transformers Beat CNNs on Tiny Objects? A Fine-Tuning Benchmark on VisDrone**

Francis Neil Moral, TensorFlow II course project, Fanshawe College

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fnmoral/skyscout-small-object-detection-yolo-vs-dfine-visdrone/blob/main/Demo.ipynb) Try the trained models: click the badge, then **Runtime > Run all**.

#### What is this project about?

- Drone photos are taken from high up, so people, bikes and cars look tiny
- Most detectors are trained on normal photos with big objects, so they miss many of these
- SkyScout fine-tunes three pretrained detectors on 10 road-object classes in drone photos, then compares accuracy and speed

```mermaid
flowchart LR
    A[Drone photo] --> B[Detector]
    B --> C[Boxes around objects]
    C --> D[Count per class<br/>e.g. 42 cars, 17 pedestrians]
```

#### The main question

**Which finds small objects in drone photos better: CNN detectors (YOLO) or a transformer-based detector from the DETR family (D-FINE), and what does each cost in speed and training time?**

Short answer (details in Results):

- Yes, if it is trained long enough: after 46 epochs D-FINE beats both YOLOs on every headline test score (mAP@50-95 18.9 vs 17.5 for YOLO26s, small-object AP 9.8 vs 8.2)
- After 16 epochs it was still between the two YOLOs, so D-FINE needs more training: it kept improving for about 30 epochs after YOLO had levelled off
- With tiled inference (SAHI), YOLO26s is still a little ahead (21.0 vs 20.6), because tiling helps YOLO more
- D-FINE is about 5x slower per image and took about 14x the training time

- CNN side: YOLO11s (baseline) and YOLO26s (newest YOLO)
- Transformer side: D-FINE Small (CNN backbone + transformer encoder-decoder)
- D-FINE is not a pure transformer: like DETR, Deformable DETR and RT-DETR, it uses a CNN backbone for features, then attention and object queries to find objects
- All three start from a CNN backbone, so the comparison is about how objects are found: dense convolutional predictions (YOLO) vs. attention and object queries that output a set of boxes (D-FINE)
- Out of scope:
  - Pure transformer detectors (e.g. YOLOS, ViT only): much less accurate and slower at this size, especially on small objects
  - Vision-language models (e.g. Qwen2.5-VL): hundreds of times bigger and seconds per image, not a fit for real-time drone detection

Smaller questions:

| Part | Question |
|---|---|
| Old vs new YOLO | Does YOLO26s improve on the YOLO11s baseline? |
| D-FINE fine-tuning setups | Freeze the backbone, train everything, or train everything with smaller learning rates for early layers? |
| SAHI tiling | Do tiles help both kinds of model find small objects? |
| Data efficiency | Does the transformer need more training data than the CNNs? |
| Input size | Does 1024 px beat 640 px? Future work: not run (no server access, too long on the local GPU and Colab). Tiling (SAHI) was used as the small-object technique instead |

Short answer (details in [Results](#results)):

- Small objects: D-FINE (46 epochs) is best, AP small 9.8 vs 7.5 (YOLO11s) and 8.2 (YOLO26s)
- Overall: D-FINE is also best, mAP@50-95 18.9 vs 17.5 (YOLO26s) and 16.6 (YOLO11s), but needed 46 epochs (it was at 17.2 after 16)
- Speed and training: the CNNs are about 5x faster and train much quicker
- SAHI helps every model on small objects, the YOLOs more, so YOLO26s + SAHI is the most accurate overall

#### The three detectors

| Model | Detector type | In plain words | Why it is here |
|---|---|---|---|
| YOLO11s | One-stage, anchor-free CNN | Looks at the image once, then removes duplicate boxes (NMS) | Baseline, same as the class example |
| YOLO26s | One-stage, anchor-free CNN | Newer, more accurate YOLO. Run with the same NMS step as YOLO11s | Shows how much newer YOLO helps |
| D-FINE Small | End-to-end, anchor-free transformer detector (DETR family) | CNN backbone + transformer that fills in a list of objects. No NMS | The TensorFlow/Keras part of the project |

- All three are about 10 million parameters, so the comparison is fair
- YOLO26s also has an NMS-free head (one box per object, made for edge devices). Ultralytics only uses it with `nms=False`; this project used the default mode with NMS
- D-FINE is NMS-free by design

```mermaid
flowchart LR
    subgraph YOLO["YOLO11s (CNN)"]
        direction TB
        y1[Image] --> y2[CNN backbone] --> y3[Many candidate boxes] --> y4[NMS removes duplicates] --> y5[Final boxes]
    end
    subgraph Y26["YOLO26s (CNN)"]
        direction TB
        n1[Image] --> n2[Newer CNN backbone] --> n3[Many candidate boxes] --> n4[NMS removes duplicates] --> n5[Final boxes]
    end
    subgraph DF["D-FINE (CNN backbone + transformer)"]
        direction TB
        d1[Image] --> d2[CNN backbone] --> d3[Transformer encoder] --> d4[Decoder with<br/>300 object queries] --> d5[Final boxes]
    end
    %% invisible links keep the order YOLO11s, YOLO26s, D-FINE from left to right
    YOLO ~~~ Y26 ~~~ DF
```

#### One-stage, two-stage and end-to-end detectors

- **Two-stage** (R-CNN family): propose regions that may hold an object, then classify each. Accurate, slower
- **One-stage** (YOLO11s, YOLO26s): predict boxes and classes on a grid in one pass, then NMS. Fast
- **End-to-end** (DETR family, D-FINE): a fixed set of learned object queries, each becomes at most one object. No proposals, no NMS

| Model | Type | Region proposals | Feature extraction | Duplicate removal | Main idea |
|---|---|---|---|---|---|
| R-CNN | Two-stage | Selective search (about 2,000 regions) | CNN on every region | NMS | First detector on CNN features |
| Fast R-CNN | Two-stage | Selective search | CNN once per image, RoI pooling | NMS | Shared feature map |
| Faster R-CNN | Two-stage | Learned region proposal network (RPN) | CNN once per image | NMS | Learned proposals |
| Mask R-CNN | Two-stage | RPN | CNN once per image, RoIAlign | NMS | Adds object masks |
| YOLO11s | One-stage | None, dense predictions on 3 grids | CNN once per image | NMS | One fast pass, anchor-free |
| YOLO26s | One-stage | None, dense predictions on 3 grids | CNN once per image | NMS (as run here, an NMS-free head exists) | Newer blocks, simpler box output |
| D-FINE | End-to-end (DETR family) | None, 300 learned object queries | CNN once, then a transformer | None needed | One box per query, box edges refined step by step |

```mermaid
flowchart LR
    subgraph TS["Two-stage"]
        direction LR
        r1[R-CNN] --> r2[Fast R-CNN] --> r3[Faster R-CNN] --> r4[Mask R-CNN]
    end
    subgraph OS["One-stage"]
        direction LR
        o1[YOLO11s] --> o2[YOLO26s]
    end
    subgraph EE["End-to-end"]
        direction LR
        e1[DETR] --> e2[Deformable DETR] --> e3[RT-DETR] --> e4[D-FINE]
    end
    TS ~~~ OS ~~~ EE
```

#### Inside the models: CNN building blocks

Counted from the layers of the trained models (YOLO in PyTorch, D-FINE in Keras).

| Concept | YOLO11s | YOLO26s | D-FINE (HGNetV2 backbone + hybrid encoder) |
|---|---|---|---|
| Depthwise convolution | Yes: head classification branch and attention block (7 layers) | Yes: same places, two heads (14) | Yes: 5 x 5 in the light blocks, 3 x 3 in the down-sampling layers (14) |
| Pointwise convolution (1 x 1) | Yes (46) | Yes (67) | Yes (59) |
| Depthwise separable convolution | Yes: head classification branch (3 x 3 depthwise, then 1 x 1) | Yes: same | Yes: light blocks (1 x 1, then 5 x 5 depthwise), down-sampling (1 x 1, then 3 x 3 depthwise, stride 2) |
| Residual connections | Yes: bottlenecks in C3k2 add their input back (11) | Yes (13) | Yes: around every attention and feed-forward layer. The backbone mostly concatenates instead |
| Bottleneck blocks | Yes: inside C3k2 (CSP design) | Yes | Partly: CSP layers of RepVGG blocks (3 x 3 and 1 x 1 branches added) |
| Inverted residual blocks | No | No | No |
| Linear bottlenecks | No | No | No |
| Squeeze-and-Excitation | No | No | No: "squeeze" and "excitation" 1 x 1 convs, but no global pooling or gating |
| Compound scaling | Partly: n/s/m/l/x scale depth and width together (s = 0.5 / 0.5), input size set separately | Partly: same | Partly: N/S/M/L/X scale backbone and encoder together |
| Inception modules | No | No | No |
| Factorized convolutions | No: only 3 x 3 and 1 x 1 (depthwise separable is the only factorizing) | No | No: 1 x 1, 2 x 2, 3 x 3 and 5 x 5 kernels |
| Other notable parts | SPPF (multi-size pooling), C2PSA (small attention block) | Same, box output without DFL (reg_max 1) | Learnable affine blocks, deformable attention, fine-grained box refinement (FDR) |

#### Why a CNN backbone + transformer and not a Vision Transformer

- **Patches too big:** a ViT cuts the image into 16 x 16 px patches. Most VisDrone objects are under 32 x 32 px, so many fit in one patch and lose their detail
- **One scale:** a plain ViT gives one feature map. Tiny and large objects need several scales, which the CNN gives (stride 8, 16, 32)
- **Cost:** attention compares every patch with every other, so cost grows with the square of the patch count. A CNN grows linearly with image size
- **Weak at small size:** ViTs need huge pretraining data, and a small pure ViT detector (YOLOS-Tiny) is far less accurate than D-FINE-S
- **The hybrid:** the CNN does the cheap local and multi-scale work; the transformer adds global context on the smallest map and one box per query without NMS. Deformable attention looks at only a few points per query, so it stays fast

#### How a photo or video goes through each model

YOLO11s and YOLO26s (as run here):

```mermaid
flowchart TB
    subgraph PRE["Pre-processing"]
        direction LR
        a[Photo or video frame] --> b[Letterbox: long side to 640,<br/>keep the shape, pad] --> c[Pixels scaled to 0-1, RGB]
    end
    subgraph NET["Model"]
        direction LR
        d[CNN backbone<br/>Conv, C3k2, SPPF, C2PSA] --> e[Neck FPN + PAN<br/>3 scales: stride 8, 16, 32] --> f[Detect head: box + class per<br/>grid cell, about 8,400 candidates]
    end
    subgraph POST["Post-processing"]
        direction LR
        g[Confidence threshold] --> h[NMS removes duplicates] --> i[Up to 300 boxes, scaled<br/>back to the original size]
    end
    PRE --> NET --> POST
```

D-FINE:

```mermaid
flowchart TB
    subgraph PRE["Pre-processing"]
        direction LR
        a[Photo or video frame] --> b[Resize to 640 x 640] --> c[Pixel scaling from the preset]
    end
    subgraph NET["Model"]
        direction LR
        d[HGNetV2 CNN backbone<br/>3 feature maps] --> e[Hybrid encoder: attention on<br/>the smallest map + CNN fusion] --> f[Decoder: 300 object queries,<br/>3 layers, deformable attention,<br/>box edges refined as distributions]
    end
    subgraph POST["Post-processing"]
        direction LR
        g[Sigmoid scores, best<br/>300 query-class pairs] --> h[Confidence threshold] --> i[Boxes scaled back to the<br/>original size, no NMS]
    end
    PRE --> NET --> POST
```

SAHI tiled inference (any model):

```mermaid
flowchart LR
    a[Photo or frame] --> b[Overlapping 640 x 640 tiles<br/>25% overlap + the whole photo] --> c[Model pipeline above<br/>on every tile] --> d[Tile boxes shifted back<br/>to photo coordinates] --> e[Class-wise NMS, IoU 0.6:<br/>one box per object across tiles] --> f[Final boxes]
```

Video (demo):

```mermaid
flowchart LR
    a[Video file] --> b[Read frame by frame] --> c[Each frame through the<br/>chosen pipeline, every model] --> d[Class filter, boxes drawn,<br/>counted per class] --> e[Windows placed side by side,<br/>labels with counts] --> f[H.264 MP4 + counts per frame<br/>+ chart over time]
```

#### The data: VisDrone2019-DET

- About 10,000 drone photos from Chinese cities, mostly about 2000 x 1500 px
- Most objects are under 32 x 32 px, which makes it hard. Counts per split and class: `results/dataset_summary.md`
- Raw annotations: 12 categories, ignored regions (0), pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor, others (11)
- **10 classes used:** pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor
- Dropped: ignored regions (too crowded or unclear to label), others, and boxes marked to be ignored (score 0)
- Pedestrian = person standing or walking; people = person in another pose (sitting, lying, riding)

| | Classes |
|---|---|
| VisDrone raw annotations | 12 categories |
| Used for training and scoring | 10 (ignored regions and others removed) |
| Pretrained models | 80 COCO classes (D-FINE: Objects365 first, then COCO) |
| Fine-tuned models | 10 VisDrone classes, the 80-class output layer replaced by a new 10-class layer |

- COCO already has person, bicycle, car, motorcycle, bus and truck, so the pretrained features help
- VisDrone splits person into pedestrian and people and adds van, tricycle and awning-tricycle, so the output layer is trained again

#### What we test

```mermaid
flowchart LR
    P[Pretrained on COCO] --> F[Fine-tune on VisDrone]
    F --> E1[1. YOLO11s baseline]
    F --> E2[2. YOLO26s]
    F --> E3[3. D-FINE setups<br/>frozen / full / layer-wise lr]
    E3 --> B[Best D-FINE setup]
    B --> E4[4. Input size 640 vs 1024<br/>future work]
    B --> L[Longer D-FINE run<br/>6 + 10 + 30 epochs]
    E1 & E2 & B --> E6[6. Train on 25% / 50% / 100% of data]
    E1 & E2 & L --> E5[5. SAHI tiles]
    E1 & E2 & E3 & E4 & E5 & E6 --> R[Same evaluation for every model]
```

1. **Baseline:** YOLO11s at 640 px
2. **Newest YOLO:** YOLO26s at 640 px
3. **D-FINE setups:** frozen backbone, full fine-tune, full fine-tune with layer-wise learning rate decay. The best is trained longer (10 more epochs, then 30 more, because YOLO had levelled off at 50 epochs but D-FINE was still improving)
4. **Bigger input:** 640 vs 1024 px. Keeps tiny objects bigger, costs more time. Future work: set up in config.yaml (`run_on: [server]`) but not run
5. **SAHI:** detect on overlapping tiles, then join the results, like a magnifying glass on each part of the photo
6. **Data efficiency:** all three models on a quarter or half of the training photos (the same random photos for each), with the same epochs as their full-data run

#### How we score the models

| Score | Meaning |
|---|---|
| mAP@50 | Boxes count as correct at 50% overlap |
| mAP@50-95 | Averaged over 50% to 95% overlap. The main score |
| AP small | mAP@50-95 on objects under 32 x 32 px |
| Precision | Share of drawn boxes that are right |
| Recall | Share of real objects found |
| F1 | Balance of precision and recall |
| Latency | ms per image on one GPU (NMS time separate for YOLO11) |
| Parameters / FLOPs | Model size and math per image |
| Train time | Hours of training, summed over sessions |
| Train cost | Minutes per epoch, training images per second, peak GPU memory |

- Same evaluation code and split for every model
- Per model: `results/<model>/test/report.md`, per-class table, confusion matrix, train and eval time
- All models together: `results/comparison.md` (scores and a computation cost table) and the plots
- D-FINE val mAP is measured after every epoch, like YOLO, so both learning curves can be compared
- Training progress: per-epoch tables in `results/epochs/`, plus val mAP by epoch, training hours (cooldown breaks left out) and estimated training compute (3 x forward FLOPs per training image)
- FLOPs: 2 x the multiply-adds of all conv and linear layers for one 640 x 640 image (Ultralytics for YOLO, a layer count in one forward pass for D-FINE)

#### Results

- All 640 px runs trained on one local GPU: YOLO 50 epochs, D-FINE setups 6 epochs, then 10 and 30 more for the best setup (46 in total)
- Each model was trained until its val accuracy levelled off: YOLO before 50 epochs, D-FINE around epoch 40
- Scores on the 1,610 test-dev images, latency at batch 1, all models re-timed together on the same GPU

| Model | mAP@50 | mAP@50-95 | AP small | Params (M) | GFLOPs | Latency (ms) | Train time (h) |
|---|---|---|---|---|---|---|---|
| YOLO11s (baseline) | 28.9 | 16.6 | 7.5 | 9.4 | 21.7 | 23.8 | 1.3 |
| YOLO26s (newest YOLO) | 30.6 | 17.5 | 8.2 | 10.0 | 22.8 | 20.6 | 1.6 |
| D-FINE (6 + 10 epochs) | 29.3 | 17.2 | 8.8 | 10.3 | 27.1 | 112.3 | 6.9 |
| D-FINE (6 + 10 + 30 epochs) | **32.5** | **18.9** | **9.8** | 10.3 | 27.1 | 111.3 | 21.8 |
| YOLO11s + SAHI | 35.5 | 20.4 | 12.1 | 9.4 | 21.7 | 95.6 | 1.3 |
| YOLO26s + SAHI | **37.0** | **21.0** | **12.9** | 10.0 | 22.8 | 72.7 | 1.6 |
| D-FINE (46 epochs) + SAHI | 35.7 | 20.6 | 12.3 | 10.3 | 27.1 | 307.6 | 21.8 |

- YOLO26s beats the YOLO11s baseline on every score at about the same size and speed
- D-FINE with 46 epochs is best without SAHI on every headline score and on 9 of 10 classes (truck is the exception). It is slower because the KerasHub model runs as a plain TensorFlow graph (no TensorRT or fused kernels)
- Longer D-FINE training: val mAP@50-95 18.9 (6 epochs), 21.0 (16), 23.3 (46), levelled off from about epoch 40. YOLO26s reaches 21.8 on val
- Best D-FINE setup: full fine-tune (val mAP@50-95 18.9, vs. 18.4 layer-wise LR decay, 18.3 frozen)
- SAHI: mAP@50-95 +3.8 / +3.5 / +1.7 and AP small +4.6 / +4.6 / +2.5 (YOLO11s / YOLO26s / D-FINE), at 3 to 4x the latency
- Data efficiency (test mAP@50-95 with 25%, 50%, 100% of the photos): YOLO11s 13.3, 15.5, 16.6; YOLO26s 14.3, 16.3, 17.5; D-FINE 10.4, 12.9, 15.5 (6 epochs each). YOLO keeps about 80% of its score with a quarter of the data, D-FINE about 67%
- Not fully equal training: each model uses its own family's standard recipe (YOLO: SGD, strong augmentation; D-FINE: AdamW, flips only, Objects365 + COCO pretraining), one seed per model

![Main metrics](results/plots/main_metrics.png)

![Computation cost](results/plots/compute_cost.png)

![Zoomed comparison](results/plots/quality_zoom.png)

#### Side-by-side pictures

- `python skyscout.py compare` runs the three main models on 6 busy test images (one per scene) and saves `results/compare/`
- Each model uses its own best-F1 confidence, because D-FINE scores run higher than YOLO scores

| File | What it shows |
|---|---|
| `compare_1.png` ... `compare_6.png` | Ground truth, YOLO11s, YOLO26s, D-FINE: full image on top, zoomed busy area below, with counts |
| `sahi_1.png` ... `sahi_6.png` | Zoomed area per model, full image vs SAHI |
| `compare_grid.png` | All 6 zoomed areas in one picture |

![All six test images](results/compare/compare_grid.png)

![SAHI on a crowded square](results/compare/sahi_1.png)

- Crowded square: both YOLOs hit their 300-box limit, D-FINE finds fewer people, SAHI closes most of the gap (70 to 116 people in the zoomed area)
- Streets with cars and scooters: D-FINE often finds the most objects
- The demo does the same live (see [Demo](#demo))

#### Files

| File | What it is |
|---|---|
| `SkyScout.ipynb` | The project notebook: data, training, evaluation, report, demo. Run top to bottom |
| `skyscout.py` | All the code, grouped in the order it runs: setup, data, YOLO, D-FINE, evaluation, report, pipeline, demo, command line |
| `config.yaml` | Every setting and hyperparameter, in the same order |
| `requirements.txt` | Python packages |
| `Demo.ipynb` | Optional: demo only, for the Colab badge (not needed by the project) |
| `downloads/` | Dataset and pretrained weights, downloaded once |
| `runs/` | Training checkpoints and logs |
| `models/` | Final fine-tuned models |
| `results/` | Metrics, tables, `plots/`, `compare/`, `screenshots/`, `STATUS.md`, `log.txt` |
| `samples/` | 6 test photos (VisDrone2019-DET) and 3 real 10 s clips (VisDrone2019-VID), so the demo works without the dataset |

#### How to run

The code detects where it runs and picks the matching settings in `config.yaml`:

```mermaid
flowchart TD
    S[Start] --> C{Inside Google Colab?}
    C -- yes --> COL[colab profile<br/>project on Google Drive<br/>dataset copied to fast local disk]
    C -- no --> L{Linux?}
    L -- yes --> SRV[server profile<br/>also runs the 1024 jobs]
    L -- no --> LOC[local profile<br/>smaller batches]
```

Recommended: set `SKYSCOUT_PROFILE=colab`, `server` or `local` to override the guess.

**Google Colab**

1. Open `SkyScout.ipynb` in Colab with a GPU runtime
2. Run the cells in order. The first cell mounts Google Drive and clones this repo into `MyDrive/SkyScout` if needed

Recommended: if the repo is private, upload the project folder to Drive as `MyDrive/SkyScout`.

**School server or own PC**

```bash
pip install -r requirements.txt
python skyscout.py status          # what is done and what is next
python skyscout.py all             # run everything this machine is allowed to run
python skyscout.py run yolo11s_1024   # future work: 1024 px runs are set up for the server profile
python skyscout.py time dfine_full_640
python skyscout.py eval yolo26s_640 --split test --sahi
python skyscout.py latency         # time every saved model again on this GPU
python skyscout.py report
python skyscout.py compare         # side-by-side figures of the main models
python skyscout.py videos <zip>    # real demo clips from VisDrone2019-VID
python skyscout.py pack            # zip the demo models to share
python skyscout.py demo
```

- `all` runs each experiment in its own process, so TensorFlow and PyTorch never share GPU memory and one failure does not stop the rest
- Recommended: on a multi-GPU server, pick a free GPU with `CUDA_VISIBLE_DEVICES=1 python skyscout.py all`
- Recommended: start long server jobs with `nohup python skyscout.py all > results/server_run.txt 2>&1 &` so they survive logging out

**Own Windows PC**

- TensorFlow has no GPU on plain Windows, so training runs in WSL2 (Ubuntu), the `local` profile
- Shorter training (YOLO 50 epochs, D-FINE 6 per setup), so everything fits on one consumer GPU in about a day
- Cooling breaks, not counted in training time. Change or remove `cooldown` under `profiles: local:` in `config.yaml`

```mermaid
flowchart LR
    E[Train one epoch] --> S[Save checkpoint]
    S --> C{Trained 60 min<br/>or GPU too hot?}
    C -- no --> E
    C -- yes --> B[Pause until the GPU<br/>is under 60 C, at least 10 min] --> E
```

#### Interruptions and moving between machines

- YOLO saves `last.pt` every epoch and resumes from it, also on another machine
- D-FINE saves weights, optimizer and epoch every epoch and resumes from it
- Evaluation saves its detections every 200 images and resumes
- Each step writes `results/progress/<step>.json` (status, epoch, time so far); finished steps are skipped
- Downloads are never repeated
- `results/STATUS.md` shows what is done and where
- Recommended: when moving machines, copy `runs/`, `models/` and `results/` with the code (and `downloads/` to skip the download)

#### Demo

`python skyscout.py demo` or section 11 of `SkyScout.ipynb` opens a web app for trying the models. Scores come from the evaluation step.

```mermaid
flowchart LR
    S[Settings<br/>1 models, 2 confidence,<br/>3 SAHI, 4 classes] --> I[Photo tab]
    S --> V[Video tab]
    I --> R1[Side-by-side picture<br/>one column per model]
    V --> R2[Side-by-side video<br/>synced with the original]
    R1 & R2 --> T[Table per model: objects,<br/>only this model, SAHI adds, time]
```

- **1 Models:** tick one or more, one click runs them all
- **2 Confidence:** one slider per model, starting at its best value (best F1 on the test set). **Same value for all models** gives one shared slider, ↺ resets. Left = more boxes, more false alarms; right = fewer, surer boxes
- **3 SAHI:** off, on, or **Compare** (every model with and without tiles, second row)
- **4 Classes:** turn classes off to hide them in pictures, counts and comparisons, no re-run needed
- **Tables:** all models (best per column in green) and every score of the selected models
- **Side by side:** one column per model, a label per window ("D-FINE + SAHI: 107 objects | 17 only here | SAHI adds 25"), a table below in the same order with the best per row in green. Fullscreen and download at the top right
- **Saved results:** kept per model, SAHI setting and confidence, so going back shows them at once. **Run selected models** runs only new settings, **Re-run fresh** runs everything again
- **Highlight differences:** magenta = boxes only that model found (no box of another model in the same row overlaps by 50% or more), shared boxes grey
- **Show what SAHI adds:** lime = boxes found with tiles but not on the full image
- **Video:** one side-by-side video, so all windows play together, and the original plays and seeks with it. Chart of objects per frame per model. Counts are per frame (no tracking)
- **Samples:** 6 test photos and 3 real drone videos in `samples/`. VisDrone2019-DET only has still photos, so the clips come from VisDrone2019-VID (`VisDrone2019-VID-val.zip`, 1.5 GB, [VisDrone page](https://github.com/VisDrone/VisDrone-Dataset)); rebuild with `python skyscout.py videos <zip>`
- Recommended: on the school server, open the demo through an SSH tunnel (`ssh -L 7860:localhost:7860 ...`) at `http://localhost:7860`

![Demo: three models with and without SAHI, differences in magenta, SAHI gains in lime](results/screenshots/ui_highlight.png)

![Demo video tab](results/screenshots/ui_video.png)

#### Try the trained models on Google Colab

- `Demo.ipynb` only runs the demo: no dataset, Drive or training needed
- It downloads the trained models (YOLO11s, YOLO26s, D-FINE, about 80 MB) from this repo's [release](https://github.com/fnmoral/skyscout-small-object-detection-yolo-vs-dfine-visdrone/releases/tag/models-v2) and checks the SHA-256 in `config.yaml` before unzipping
- Running it again loads the newest code (the first cell prints the code version)

```mermaid
flowchart LR
    A[Open Demo.ipynb<br/>in Colab] --> B[Runtime > Run all]
    B --> C[Gets code, installs packages,<br/>downloads models]
    C --> D[App under the cell<br/>+ public gradio.live link]
```

**Way 1: Colab in the browser**

1. Click the **Open in Colab** badge at the top (asks for a GPU runtime by itself)
2. **Runtime > Run all**, then **Run anyway** on Colab's warning
3. Wait a few minutes for the install and the model download
4. Use the app under the last cell, or the printed `https://xxxx.gradio.live` link (works on any device while the session runs)

**Way 2: VS Code connected to a Colab runtime**

1. Install the **Google Colab** extension in VS Code and open `Demo.ipynb`
2. **Select Kernel** > **Colab** > **New Colab Server**, pick a **GPU** (T4), sign in
3. **Run All**
4. Open the printed `gradio.live` link. The `127.0.0.1` link points to the Colab machine, not yours

- Stop the app with the cell's stop button. Running the last cell again closes the old app first
- Recommended: without a free GPU the demo still runs on CPU, a few seconds per image for D-FINE
- Own trained models: `python skyscout.py pack` writes `downloads/skyscout_models.zip` and prints its SHA-256 (YOLO checkpoints cleaned, D-FINE without optimizer state). Put it on a release and set `demo.models_url` and `demo.models_sha256`, or upload it to Drive and call `sk.fetch_models('/content/drive/MyDrive/skyscout_models.zip')` in section 11 of `SkyScout.ipynb`

#### Licences and intended use

- Trained models: research and education only
- YOLO11s and YOLO26s weights come from Ultralytics models ([AGPL-3.0](https://www.ultralytics.com/license))
- D-FINE comes from KerasHub (Apache 2.0)
- VisDrone2019 (also the photos and clips in `samples/`): academic, non-commercial use, see the [VisDrone page](https://github.com/VisDrone/VisDrone-Dataset)

#### A note on D-FINE in KerasHub

- The built-in loss treats empty padding slots as real objects and mixes up objects between images in a batch. SkyScout uses a corrected loss (`SkyDFine` in `skyscout.py`)
- Loading the preset with a new class count drops the pretrained weights. SkyScout copies them over, so only the new class layers start from scratch

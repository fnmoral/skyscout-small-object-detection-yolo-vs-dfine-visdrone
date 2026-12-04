### dfine_best_xl_640

Evaluated on the VisDrone-DET **test** split (1610 images) with the shared SkyScout evaluation code and SAHI tiled inference.

| Metric | Score (%) |
|---|---|
| mAP@50 | 35.66 |
| mAP@50-95 | 20.61 |
| AP small (<32 px) | 12.28 |
| Precision | 41.91 |
| Recall | 42.77 |
| F1 Score | 42.33 |
| Parameters | 10.3M |
| FLOPs | 27.1B (at 640 px) |
| Latency | 386.0 ms/img (inference 354.2, post-process 4.4) |

Training took 14.9 h on local GPU (30 epochs). Evaluation took 11.0 min on local GPU.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 40.57 | 17.56 | 13.73 |
| people | 24.51 | 9.09 | 8.29 |
| bicycle | 16.92 | 7.39 | 5.82 |
| car | 75.94 | 48.58 | 35.90 |
| van | 38.30 | 26.90 | 14.69 |
| truck | 32.28 | 21.32 | 5.80 |
| tricycle | 17.33 | 9.44 | 5.18 |
| awning-tricycle | 19.62 | 11.86 | 8.56 |
| bus | 52.51 | 37.47 | 9.88 |
| motor | 38.61 | 16.54 | 14.94 |

![Confusion matrix](confusion_matrix_normalized.png)

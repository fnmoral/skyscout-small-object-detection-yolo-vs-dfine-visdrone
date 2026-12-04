### dfine_best_xl_640

Evaluated on the VisDrone-DET **test** split (1610 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 32.49 |
| mAP@50-95 | 18.88 |
| AP small (<32 px) | 9.77 |
| Precision | 42.32 |
| Recall | 38.52 |
| F1 Score | 40.33 |
| Parameters | 10.3M |
| FLOPs | 27.1B (at 640 px) |
| Latency | 118.4 ms/img (inference 115.5, post-process 0.3) |

Training took 14.9 h on local GPU (30 epochs). Evaluation took 3.3 min on local GPU.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 29.62 | 12.34 | 8.44 |
| people | 19.77 | 7.08 | 6.45 |
| bicycle | 13.55 | 5.94 | 4.77 |
| car | 73.36 | 46.61 | 31.30 |
| van | 33.99 | 22.98 | 10.08 |
| truck | 35.26 | 23.33 | 5.56 |
| tricycle | 16.78 | 9.11 | 5.25 |
| awning-tricycle | 17.14 | 9.98 | 6.47 |
| bus | 54.89 | 38.89 | 9.05 |
| motor | 30.57 | 12.60 | 10.35 |

![Confusion matrix](confusion_matrix_normalized.png)

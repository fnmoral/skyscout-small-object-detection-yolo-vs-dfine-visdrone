### dfine_best_xl_640

Evaluated on the VisDrone-DET **val** split (548 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 38.99 |
| mAP@50-95 | 23.32 |
| AP small (<32 px) | 14.88 |
| Precision | 50.05 |
| Recall | 40.93 |
| F1 Score | 45.03 |
| Parameters | 10.3M |
| FLOPs | 27.1B (at 640 px) |
| Latency | 132.4 ms/img (inference 128.7, post-process 0.3) |

Training took 14.9 h on local GPU (30 epochs). Evaluation took 1.6 min on local GPU.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 44.77 | 21.16 | 17.24 |
| people | 38.66 | 15.73 | 14.52 |
| bicycle | 13.91 | 6.55 | 4.24 |
| car | 80.38 | 56.28 | 37.35 |
| van | 41.47 | 29.47 | 12.96 |
| truck | 31.78 | 21.99 | 9.29 |
| tricycle | 23.95 | 13.65 | 10.17 |
| awning-tricycle | 14.80 | 9.07 | 7.00 |
| bus | 51.75 | 37.08 | 16.49 |
| motor | 48.41 | 22.26 | 19.52 |

![Confusion matrix](confusion_matrix_normalized.png)

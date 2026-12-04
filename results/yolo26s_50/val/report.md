### yolo26s_50

Evaluated on the VisDrone-DET **val** split (548 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 33.93 |
| mAP@50-95 | 19.70 |
| AP small (<32 px) | 10.72 |
| Precision | 52.09 |
| Recall | 37.37 |
| F1 Score | 43.52 |
| Parameters | 10.0M |
| FLOPs | 22.8B (at 640 px) |
| Latency | 23.7 ms/img (inference 11.6, post-process 1.5) |

Training took 1.2 h on Tesla T4 (50 epochs). Evaluation took 17 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 40.63 | 18.45 | 14.64 |
| people | 28.60 | 10.26 | 9.75 |
| bicycle | 9.07 | 3.82 | 1.87 |
| car | 76.37 | 51.53 | 31.54 |
| van | 30.96 | 22.71 | 6.98 |
| truck | 31.90 | 21.47 | 6.62 |
| tricycle | 23.79 | 12.92 | 8.87 |
| awning-tricycle | 9.75 | 6.20 | 4.35 |
| bus | 46.28 | 32.56 | 8.02 |
| motor | 41.98 | 17.09 | 14.55 |

![Confusion matrix](confusion_matrix_normalized.png)

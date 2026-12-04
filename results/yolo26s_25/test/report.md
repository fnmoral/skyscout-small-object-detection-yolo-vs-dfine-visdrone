### yolo26s_25

Evaluated on the VisDrone-DET **test** split (1610 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 25.27 |
| mAP@50-95 | 14.28 |
| AP small (<32 px) | 6.53 |
| Precision | 42.41 |
| Recall | 31.02 |
| F1 Score | 35.83 |
| Parameters | 10.0M |
| FLOPs | 22.8B (at 640 px) |
| Latency | 26.9 ms/img (inference 11.9, post-process 1.5) |

Training took 39.0 min on Tesla T4 (50 epochs). Evaluation took 56 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 26.22 | 10.35 | 7.00 |
| people | 11.27 | 3.77 | 3.30 |
| bicycle | 6.82 | 2.88 | 1.75 |
| car | 68.21 | 41.74 | 26.66 |
| van | 23.34 | 15.83 | 6.09 |
| truck | 28.42 | 17.86 | 2.51 |
| tricycle | 11.50 | 6.15 | 3.77 |
| awning-tricycle | 9.33 | 5.02 | 2.94 |
| bus | 43.21 | 29.85 | 3.91 |
| motor | 24.41 | 9.35 | 7.32 |

![Confusion matrix](confusion_matrix_normalized.png)

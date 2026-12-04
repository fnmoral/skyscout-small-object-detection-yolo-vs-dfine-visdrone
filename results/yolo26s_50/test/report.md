### yolo26s_50

Evaluated on the VisDrone-DET **test** split (1610 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 28.74 |
| mAP@50-95 | 16.34 |
| AP small (<32 px) | 7.52 |
| Precision | 45.96 |
| Recall | 33.69 |
| F1 Score | 38.88 |
| Parameters | 10.0M |
| FLOPs | 22.8B (at 640 px) |
| Latency | 27.6 ms/img (inference 12.3, post-process 1.5) |

Training took 1.2 h on Tesla T4 (50 epochs). Evaluation took 57 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 28.03 | 11.22 | 7.80 |
| people | 12.49 | 4.34 | 3.87 |
| bicycle | 8.55 | 3.51 | 1.95 |
| car | 70.47 | 43.63 | 28.55 |
| van | 25.90 | 17.73 | 6.99 |
| truck | 32.72 | 20.35 | 2.49 |
| tricycle | 17.88 | 9.38 | 4.45 |
| awning-tricycle | 14.23 | 8.05 | 3.64 |
| bus | 49.42 | 34.54 | 6.96 |
| motor | 27.69 | 10.65 | 8.52 |

![Confusion matrix](confusion_matrix_normalized.png)

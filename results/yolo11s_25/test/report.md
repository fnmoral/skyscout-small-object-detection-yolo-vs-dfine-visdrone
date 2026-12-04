### yolo11s_25

Evaluated on the VisDrone-DET **test** split (1610 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 23.65 |
| mAP@50-95 | 13.30 |
| AP small (<32 px) | 5.80 |
| Precision | 42.29 |
| Recall | 28.82 |
| F1 Score | 34.28 |
| Parameters | 9.4M |
| FLOPs | 21.7B (at 640 px) |
| Latency | 25.2 ms/img (inference 10.8, NMS 1.5) |

Training took 33.7 min on Tesla T4 (50 epochs). Evaluation took 54 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 22.42 | 8.64 | 5.59 |
| people | 8.70 | 2.85 | 2.61 |
| bicycle | 4.55 | 1.75 | 1.10 |
| car | 66.51 | 40.20 | 25.09 |
| van | 21.90 | 14.71 | 5.86 |
| truck | 27.29 | 16.79 | 2.92 |
| tricycle | 10.36 | 5.05 | 2.30 |
| awning-tricycle | 8.21 | 4.81 | 2.55 |
| bus | 43.38 | 29.34 | 3.22 |
| motor | 23.18 | 8.87 | 6.78 |

![Confusion matrix](confusion_matrix_normalized.png)

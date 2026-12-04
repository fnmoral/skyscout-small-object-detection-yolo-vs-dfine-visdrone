### yolo11s_25

Evaluated on the VisDrone-DET **val** split (548 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 30.18 |
| mAP@50-95 | 17.34 |
| AP small (<32 px) | 8.81 |
| Precision | 50.70 |
| Recall | 33.05 |
| F1 Score | 40.01 |
| Parameters | 9.4M |
| FLOPs | 21.7B (at 640 px) |
| Latency | 21.7 ms/img (inference 9.8, NMS 1.4) |

Training took 33.7 min on Tesla T4 (50 epochs). Evaluation took 15 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 34.51 | 14.29 | 11.11 |
| people | 22.43 | 7.54 | 7.00 |
| bicycle | 8.96 | 3.66 | 1.89 |
| car | 74.04 | 49.22 | 28.65 |
| van | 30.69 | 22.29 | 6.00 |
| truck | 24.80 | 16.57 | 5.52 |
| tricycle | 16.80 | 9.02 | 5.99 |
| awning-tricycle | 7.82 | 5.53 | 2.78 |
| bus | 45.50 | 30.67 | 7.02 |
| motor | 36.21 | 14.66 | 12.16 |

![Confusion matrix](confusion_matrix_normalized.png)

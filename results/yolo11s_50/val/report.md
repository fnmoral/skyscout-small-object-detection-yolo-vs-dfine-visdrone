### yolo11s_50

Evaluated on the VisDrone-DET **val** split (548 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 32.34 |
| mAP@50-95 | 18.70 |
| AP small (<32 px) | 10.10 |
| Precision | 52.21 |
| Recall | 35.64 |
| F1 Score | 42.36 |
| Parameters | 9.4M |
| FLOPs | 21.7B (at 640 px) |
| Latency | 22.4 ms/img (inference 10.2, NMS 1.4) |

Training took 59.7 min on Tesla T4 (50 epochs). Evaluation took 16 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 39.21 | 17.13 | 13.38 |
| people | 26.30 | 8.96 | 8.31 |
| bicycle | 10.53 | 4.54 | 2.69 |
| car | 75.69 | 50.84 | 30.77 |
| van | 31.33 | 22.70 | 7.02 |
| truck | 29.20 | 19.39 | 6.18 |
| tricycle | 19.91 | 10.74 | 7.34 |
| awning-tricycle | 8.18 | 5.22 | 3.46 |
| bus | 43.35 | 30.92 | 7.70 |
| motor | 39.70 | 16.54 | 14.13 |

![Confusion matrix](confusion_matrix_normalized.png)

### yolo11s_50

Evaluated on the VisDrone-DET **test** split (1610 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 27.19 |
| mAP@50-95 | 15.53 |
| AP small (<32 px) | 7.06 |
| Precision | 43.57 |
| Recall | 32.32 |
| F1 Score | 37.11 |
| Parameters | 9.4M |
| FLOPs | 21.7B (at 640 px) |
| Latency | 25.5 ms/img (inference 11.0, NMS 1.5) |

Training took 59.7 min on Tesla T4 (50 epochs). Evaluation took 55 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 25.57 | 10.07 | 6.75 |
| people | 10.80 | 3.67 | 3.20 |
| bicycle | 7.02 | 2.82 | 1.71 |
| car | 68.29 | 42.09 | 26.49 |
| van | 25.06 | 16.97 | 7.06 |
| truck | 31.39 | 19.40 | 2.51 |
| tricycle | 13.36 | 7.01 | 3.27 |
| awning-tricycle | 13.57 | 7.86 | 3.86 |
| bus | 51.16 | 35.41 | 7.92 |
| motor | 25.67 | 10.02 | 7.86 |

![Confusion matrix](confusion_matrix_normalized.png)

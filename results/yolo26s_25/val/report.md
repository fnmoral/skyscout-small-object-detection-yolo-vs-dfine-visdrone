### yolo26s_25

Evaluated on the VisDrone-DET **val** split (548 images) with the shared SkyScout evaluation code.

| Metric | Score (%) |
|---|---|
| mAP@50 | 30.51 |
| mAP@50-95 | 17.59 |
| AP small (<32 px) | 8.97 |
| Precision | 47.54 |
| Recall | 35.09 |
| F1 Score | 40.38 |
| Parameters | 10.0M |
| FLOPs | 22.8B (at 640 px) |
| Latency | 24.7 ms/img (inference 11.9, post-process 1.5) |

Training took 39.0 min on Tesla T4 (50 epochs). Evaluation took 17 s on Tesla T4.

#### Per-class performance

| Class | mAP@50 | mAP@50-95 | AP small |
|---|---|---|---|
| pedestrian | 38.13 | 16.72 | 13.13 |
| people | 24.78 | 8.36 | 7.91 |
| bicycle | 7.80 | 3.17 | 1.55 |
| car | 74.22 | 49.62 | 29.54 |
| van | 28.36 | 20.69 | 4.97 |
| truck | 27.58 | 18.99 | 5.53 |
| tricycle | 18.77 | 9.86 | 6.37 |
| awning-tricycle | 7.33 | 4.71 | 3.24 |
| bus | 42.10 | 29.43 | 5.06 |
| motor | 36.03 | 14.34 | 12.37 |

![Confusion matrix](confusion_matrix_normalized.png)

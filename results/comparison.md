### SkyScout results

All models scored on the VisDrone-DET **test** split with the same evaluation code. Latency measured with batch 1 on: local GPU. Train time is wall time summed over all sessions, so it depends on the machine each run used. Runs that continue from another run (like the long D-FINE run) show epochs as setup + extra, and their train time includes the setup run.

#### Comparison

| Model | Setup | Input | mAP@50 | mAP@50-95 | APs | Precision | Recall | F1 | Params (M) | GFLOPs | Latency (ms) | NMS/post (ms) | Epochs | Train time (h) | Train GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11s_640 | fine-tune | 640 | 28.88 | 16.60 | 7.54 | 47.46 | 33.31 | 39.14 | 9.4 | 21.7 | 23.8 | 2.4 | 50 | 1.25 | local GPU |
| yolo11s_640 + SAHI | fine-tune | 640 | 35.50 | 20.43 | 12.12 | 44.18 | 42.93 | 43.54 | 9.4 | 21.7 | 95.6 | 16.9 | 50 | 1.25 | local GPU |
| yolo26s_640 | fine-tune | 640 | 30.62 | 17.54 | 8.21 | 48.88 | 35.30 | 40.99 | 10.0 | 22.8 | 20.6 | 1.8 | 50 | 1.60 | local GPU |
| yolo26s_640 + SAHI | fine-tune | 640 | 36.97 | 21.02 | 12.85 | 47.11 | 42.88 | 44.90 | 10.0 | 22.8 | 72.7 | 11.1 | 50 | 1.60 | local GPU |
| dfine_frozen_640 | frozen | 640 | 24.63 | 14.53 | 7.43 | 33.63 | 32.29 | 32.95 | 10.3 | 27.1 | 114.1 | 0.2 | 6 | 1.86 | local GPU |
| dfine_full_640 | full | 640 | 26.43 | 15.52 | 7.90 | 35.09 | 33.99 | 34.53 | 10.3 | 27.1 | 110.9 | 0.2 | 6 | 2.51 | local GPU |
| dfine_llrd_640 | llrd | 640 | 25.68 | 15.12 | 7.69 | 34.61 | 33.06 | 33.82 | 10.3 | 27.1 | 110.9 | 0.2 | 6 | 2.52 | local GPU |
| dfine_best_long_640 | full | 640 | 29.33 | 17.19 | 8.78 | 39.34 | 35.10 | 37.10 | 10.3 | 27.1 | 112.3 | 0.2 | 6+10 | 6.90 | local GPU |
| dfine_best_long_640 + SAHI | full | 640 | 33.31 | 19.44 | 11.51 | 40.00 | 40.35 | 40.17 | 10.3 | 27.1 | 312.7 | 3.4 | 6+10 | 6.90 | local GPU |
| dfine_best_xl_640 | full | 640 | 32.49 | 18.88 | 9.77 | 42.32 | 38.52 | 40.33 | 10.3 | 27.1 | 111.3 | 0.2 | 6+10+30 | 21.75 | local GPU |
| dfine_best_xl_640 + SAHI | full | 640 | 35.66 | 20.61 | 12.28 | 41.91 | 42.77 | 42.33 | 10.3 | 27.1 | 307.6 | 3.4 | 6+10+30 | 21.75 | local GPU |
| dfine_best_25 | full | 640 | 17.80 | 10.36 | 5.37 | 26.05 | 27.22 | 26.62 | 10.3 | 27.1 | 110.4 | 0.2 | 6 | 0.88 | local GPU |
| dfine_best_50 | full | 640 | 22.15 | 12.94 | 6.74 | 29.64 | 31.67 | 30.62 | 10.3 | 27.1 | 113.2 | 0.2 | 6 | 1.55 | local GPU |
| yolo11s_25 | fine-tune | 640 | 23.65 | 13.30 | 5.80 | 42.29 | 28.82 | 34.28 | 9.4 | 21.7 | 17.3 | 1.7 | 50 | 0.56 | Tesla T4 |
| yolo11s_50 | fine-tune | 640 | 27.19 | 15.53 | 7.06 | 43.57 | 32.32 | 37.11 | 9.4 | 21.7 | 23.2 | 2.5 | 50 | 1.00 | Tesla T4 |
| yolo26s_25 | fine-tune | 640 | 25.27 | 14.28 | 6.53 | 42.41 | 31.02 | 35.83 | 10.0 | 22.8 | 22.5 | 2.1 | 50 | 0.65 | Tesla T4 |
| yolo26s_50 | fine-tune | 640 | 28.74 | 16.34 | 7.52 | 45.96 | 33.69 | 38.88 | 10.0 | 22.8 | 19.6 | 1.7 | 50 | 1.16 | Tesla T4 |

#### Computation cost

Weights = parameters x 4 bytes (FP32). FPS = 1000 / latency at batch 1. Epochs and train time include the runs a warm-started run continues from; min per epoch and images/s use only its own epochs. Time per epoch includes validation, cooldown breaks excluded. Images/s = training images x epochs / train time. Peak memory = largest GPU memory allocated while training (newer runs only). Train times from different GPUs are not directly comparable.

| Model | Params (M) | Weights (MB) | GFLOPs | Latency (ms) | FPS | SAHI latency (ms) | Train images | Epochs | Train time (h) | Min per epoch | Train images/s | Train compute (PFLOPs, est.) | Peak train memory (GB) | Train GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo11s_640 | 9.4 | 38 | 21.7 | 23.8 | 42.0 | 95.6 | 6471 | 50 | 1.25 | 1.5 | 71.8 | 21 | - | local GPU |
| yolo26s_640 | 10.0 | 40 | 22.8 | 20.6 | 48.5 | 72.7 | 6471 | 50 | 1.60 | 1.9 | 56.1 | 22 | - | local GPU |
| dfine_frozen_640 | 10.3 | 41 | 27.1 | 114.1 | 8.8 | - | 6471 | 6 | 1.86 | 18.6 | 5.8 | 3 | - | local GPU |
| dfine_full_640 | 10.3 | 41 | 27.1 | 110.9 | 9.0 | - | 6471 | 6 | 2.51 | 25.1 | 4.3 | 3 | - | local GPU |
| dfine_llrd_640 | 10.3 | 41 | 27.1 | 110.9 | 9.0 | - | 6471 | 6 | 2.52 | 25.2 | 4.3 | 3 | - | local GPU |
| dfine_best_long_640 | 10.3 | 41 | 27.1 | 112.3 | 8.9 | 312.7 | 6471 | 6+10 | 6.90 | 26.3 | 4.1 | 8 | - | local GPU |
| dfine_best_xl_640 | 10.3 | 41 | 27.1 | 111.3 | 9.0 | 307.6 | 6471 | 6+10+30 | 21.75 | 29.7 | 3.6 | 24 | 3.08 | local GPU |
| dfine_best_25 | 10.3 | 41 | 27.1 | 110.4 | 9.1 | - | 1618 | 6 | 0.88 | 8.8 | 3.1 | 1 | - | local GPU |
| dfine_best_50 | 10.3 | 41 | 27.1 | 113.2 | 8.8 | - | 3236 | 6 | 1.55 | 15.5 | 3.5 | 2 | - | local GPU |
| yolo11s_25 | 9.4 | 38 | 21.7 | 17.3 | 57.7 | - | 1618 | 50 | 0.56 | 0.7 | 40.0 | 5 | 6.24 | Tesla T4 |
| yolo11s_50 | 9.4 | 38 | 21.7 | 23.2 | 43.1 | - | 3236 | 50 | 1.00 | 1.2 | 45.2 | 11 | 6.24 | Tesla T4 |
| yolo26s_25 | 10.0 | 40 | 22.8 | 22.5 | 44.4 | - | 1618 | 50 | 0.65 | 0.8 | 34.6 | 6 | 7.02 | Tesla T4 |
| yolo26s_50 | 10.0 | 40 | 22.8 | 19.6 | 50.9 | - | 3236 | 50 | 1.16 | 1.4 | 38.7 | 11 | 7.02 | Tesla T4 |

#### Training progress

From the training logs in runs/ (per-epoch tables in results/epochs/). Epochs, hours and compute include the runs a warm-started run continues from. Times exclude cooldown breaks. Train compute = 3 x forward GFLOPs x training images x epochs (forward + backward, validation not counted); effective TFLOPS = that compute per epoch / epoch time, a rough measure of how busy training kept the GPU.

| Run | Epochs logged | First val mAP@50-95 | Best val mAP@50-95 | Gain over last 10 epochs | Min per epoch | Train time (h, no breaks) | Breaks (h) | Train compute (PFLOPs, est.) | Effective TFLOPS | Peak memory (GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| yolo11s_640 | 1-50 | 12.73 | 22.54 (epoch 39) | +0.21 | 1.5 | 1.24 | 0.17 | 21 | 4.76 | - |
| yolo26s_640 | 1-50 | 11.98 | 23.40 (epoch 48) | +0.05 | 1.9 | 1.59 | 0.17 | 22 | 3.84 | - |
| dfine_frozen_640 | 1-6 | - | - | - | 18.5 | 1.85 | 0.17 | 3 | 0.48 | - |
| dfine_full_640 | 1-6 | - | - | - | 25.0 | 2.50 | 0.17 | 3 | 0.35 | - |
| dfine_llrd_640 | 1-6 | - | - | - | 25.1 | 2.51 | 0.17 | 3 | 0.35 | - |
| dfine_best_long_640 | 7-16 | - | - | - | 25.3 | 6.74 | 0.50 | 8 | 0.35 | - |
| dfine_best_xl_640 | 17-46 | 21.17 | 23.36 (epoch 45) | +0.18 | 29.6 | 21.72 | 2.34 | 24 | 0.32 | 3.08 |
| dfine_best_25 | 1-6 | - | - | - | 7.3 | 0.73 | 0.00 | 1 | 0.34 | - |
| dfine_best_50 | 1-6 | - | - | - | 15.4 | 1.54 | 0.17 | 2 | 0.28 | - |
| yolo11s_25 | 1-50 | 9.80 | 18.80 (epoch 47) | +0.25 | 0.7 | 0.56 | 0.00 | 5 | 2.61 | - |
| yolo11s_50 | 1-50 | 11.02 | 20.42 (epoch 48) | +0.55 | 1.2 | 0.99 | 0.00 | 11 | 2.92 | - |
| yolo26s_25 | 1-50 | 7.87 | 19.22 (epoch 49) | +0.12 | 0.8 | 0.64 | 0.00 | 6 | 2.38 | - |
| yolo26s_50 | 1-50 | 9.58 | 21.32 (epoch 48) | +0.27 | 1.4 | 1.16 | 0.00 | 11 | 2.64 | - |

![main_metrics](plots/main_metrics.png)

![compute_cost](plots/compute_cost.png)

![per_class_ap50](plots/per_class_ap50.png)

![map_vs_latency](plots/map_vs_latency.png)

![training_curves](plots/training_curves.png)

![training_progress](plots/training_progress.png)

![dfine_setups](plots/dfine_setups.png)

![sahi](plots/sahi.png)

![data_efficiency](plots/data_efficiency.png)

![quality_zoom](plots/quality_zoom.png)

![sample_predictions](plots/sample_predictions.png)

#### Per-model details

- [yolo11s_640](yolo11s_640/test/report.md)
- [yolo11s_640 + SAHI](yolo11s_640/test_sahi/report.md)
- [yolo26s_640](yolo26s_640/test/report.md)
- [yolo26s_640 + SAHI](yolo26s_640/test_sahi/report.md)
- [dfine_frozen_640](dfine_frozen_640/test/report.md)
- [dfine_full_640](dfine_full_640/test/report.md)
- [dfine_llrd_640](dfine_llrd_640/test/report.md)
- [dfine_best_long_640](dfine_best_long_640/test/report.md)
- [dfine_best_long_640 + SAHI](dfine_best_long_640/test_sahi/report.md)
- [dfine_best_xl_640](dfine_best_xl_640/test/report.md)
- [dfine_best_xl_640 + SAHI](dfine_best_xl_640/test_sahi/report.md)
- [dfine_best_25](dfine_best_25/test/report.md)
- [dfine_best_50](dfine_best_50/test/report.md)
- [yolo11s_25](yolo11s_25/test/report.md)
- [yolo11s_50](yolo11s_50/test/report.md)
- [yolo26s_25](yolo26s_25/test/report.md)
- [yolo26s_50](yolo26s_50/test/report.md)

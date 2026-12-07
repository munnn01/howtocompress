# How2Compress — Independent A100 Reproduction

Independent single-GPU (1x NVIDIA A100-SXM4-40GB, CPU `myh264`/`libx264`) reproduction of **"How2Compress: Scalable and Efficient Edge Video Analytics via Adaptive Granular Video Compression"** (Yuheng Wu, Thanh-Tung Nguyen, Lucas Liebe, Nhat-Quang Tau, Pablo Espinosa Campos, Jinghan Cheng, and Dongman Lee; ACM MM 2025, [arXiv:2510.18409](https://arxiv.org/abs/2510.18409)).

> **Terminology — Provenance of Numbers (Read First)**
> - **`Ours`** = numbers **measured in this reproduction** on 1x NVIDIA A100-40GB (Google Colab) with parallel CPU `myh264`/`libx264` encoding; all raw values live in [`reproduction_results/outputs/*.json`](reproduction_results/outputs/).
> - **`Anchor`** = numbers **reported in the paper** (Wu et al., ACM MM 2025, [arXiv:2510.18409](https://arxiv.org/abs/2510.18409)).
> - **Method naming**: The paper labels its own method "Ours" in several tables. To eliminate ambiguity, every table below calls the method **`How2Compress`**, and reserves **`Ours`** vs **`Anchor`** strictly for **measurement provenance**.
> - Where the paper does not publish a numeric anchor value, the cell explicitly states `n/a (not reported)`. No anchor numbers are estimated or invented.

## Tóm tắt nhanh (Vietnamese Summary)

Kho lưu trữ này tái lập độc lập bài báo **How2Compress** (ACM MM 2025, [arXiv:2510.18409](https://arxiv.org/abs/2510.18409)) trên **1x NVIDIA A100-40GB** (Google Colab) sử dụng encoder CPU `myh264`/`libx264` song song thay cho NVENC (vì A100 không có phần cứng NVENC). Trong mọi bảng kết quả bên dưới, **`Ours`** là số liệu đo được từ lần chạy tái lập của chúng tôi và **`Anchor`** là số liệu gốc công bố trong bài báo:
- **MOT17 (6 chuỗi, Bảng 3 & 4)**: Baseline Uniform QP30 khớp sát bài báo (`Ours 3.925` vs `Anchor 3.927 Mbps`, chênh `-0.003 Mbps`). `How2Compress` đạt trung bình **`2.434 Mbps`** (tiết kiệm **`36.5%`** so với Uniform QP30; `Anchor 2.678 Mbps` / `30.1%`), vượt AccMPEG (`3.057 Mbps`) trên 6/6 chuỗi với độ lệch GT mAP50-95 chỉ `-0.0032` (`<= 2%`) và SSIM trung bình `0.924` (`Anchor 0.919`).
- **VisDrone zero-shot (7 chuỗi, Bảng 3)**: `How2Compress` đạt trung bình **`2.76 Mbps`** (tiết kiệm **`36.0%`**; `Anchor 3.13 Mbps` / `40.2%`) và vượt AccMPEG trên 7/7 chuỗi.
- **Ablations & Downstream (Bảng 5, Hình 6b/8/11, Bảng 6–10)**: Xác nhận vai trò của RER (bỏ RER làm giảm ~10.2 điểm ref mAP50-95 trên MOT17-02), chi phí tính toán 1080p khớp chính xác (`7.26 GFLOPs` / `3.58 GMACs`), và tổng quát hóa tốt sang Pose (Bảng 9) & Tracking (Bảng 10). Toàn bộ số liệu gốc lưu tại [`reproduction_results/outputs/`](reproduction_results/outputs/).

## Reproduction Results (`Ours` vs `Anchor`)

### 1. MOT17 Bitrate & Detection Accuracy (Paper Table 3)

All 6 MOT17 sequences (1920x1080, 25-frame chunks; 4,479 frames total). Note: Paper Table 3 does not print a separate Mean row; `Anchor Mean` is the arithmetic mean of the 6 published per-sequence Anchor entries.

| Seq | Method | Bitrate Ours (Mbps) | Bitrate Anchor (Mbps) | Δ Bitrate (Ours - Anchor) | Saving Ours (%) | Saving Anchor (%) | Δ Saving (pp) | GT mAP50-95 Ours (Δ vs Uni) | GT mAP50 Ours | Anchor mAP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MOT17-02 | Uniform QP30 | 4.075 | 4.076 | -0.001 | 0.0% | 0.0% | 0.0 | 0.6439 (ref) | 0.8048 | n/a (not reported) |
| MOT17-02 | AccMPEG (q=0.35) | 2.645 | 3.354 | -0.709 | 35.08% | 17.7% | +17.38 | 0.6447 (+0.0008) | 0.8044 | n/a (not reported; <=2% drop) |
| MOT17-02 | Codec AQ | 2.390 | 2.914 | -0.524 | 41.34% | 28.5% | +12.84 | 0.6412 (-0.0027) | 0.8041 | n/a (not reported; <=2% drop) |
| MOT17-02 | **How2Compress** | 1.733 | 2.023 | -0.290 | 57.47% | 50.4% | +7.07 | 0.6392 (-0.0047) | 0.7963 | n/a (not reported; <=2% drop) |
| MOT17-04 | Uniform QP30 | 1.646 | 1.646 | 0.000 | 0.0% | 0.0% | 0.0 | 0.6599 (ref) | 0.8372 | n/a (not reported) |
| MOT17-04 | AccMPEG (q=0.35) | 1.357 | 1.569 | -0.212 | 17.53% | 4.7% | +12.83 | 0.6519 (-0.0080) | 0.8271 | n/a (not reported; <=2% drop) |
| MOT17-04 | Codec AQ | 1.210 | 1.362 | -0.152 | 26.48% | 17.3% | +9.18 | 0.6571 (-0.0029) | 0.8370 | n/a (not reported; <=2% drop) |
| MOT17-04 | **How2Compress** | 1.348 | 1.388 | -0.040 | 18.13% | 15.7% | +2.43 | 0.6646 (+0.0046) | 0.8285 | n/a (not reported; <=2% drop) |
| MOT17-09 | Uniform QP30 | 3.978 | 3.986 | -0.008 | 0.0% | 0.0% | 0.0 | 0.6419 (ref) | 0.8062 | n/a (not reported) |
| MOT17-09 | AccMPEG (q=0.45) | 3.447 | 3.622 | -0.175 | 13.36% | 9.1% | +4.26 | 0.6423 (+0.0003) | 0.8066 | n/a (not reported; <=2% drop) |
| MOT17-09 | Codec AQ | 2.302 | 3.258 | -0.956 | 42.13% | 18.3% | +23.83 | 0.6395 (-0.0025) | 0.8062 | n/a (not reported; <=2% drop) |
| MOT17-09 | **How2Compress** | 3.130 | 2.943 | +0.187 | 21.34% | 26.2% | -4.86 | 0.6389 (-0.0030) | 0.8063 | n/a (not reported; <=2% drop) |
| MOT17-10 | Uniform QP30 | 5.023 | 5.027 | -0.004 | 0.0% | 0.0% | 0.0 | 0.5334 (ref) | 0.8191 | n/a (not reported) |
| MOT17-10 | AccMPEG (q=0.45) | 3.926 | 4.518 | -0.592 | 21.84% | 10.1% | +11.74 | 0.5336 (+0.0002) | 0.8292 | n/a (not reported; <=2% drop) |
| MOT17-10 | Codec AQ | 2.879 | 3.878 | -0.999 | 42.69% | 22.9% | +19.79 | 0.5268 (-0.0066) | 0.8186 | n/a (not reported; <=2% drop) |
| MOT17-10 | **How2Compress** | 2.995 | 3.469 | -0.474 | 40.38% | 31.0% | +9.38 | 0.5307 (-0.0027) | 0.8205 | n/a (not reported; <=2% drop) |
| MOT17-11 | Uniform QP30 | 5.093 | 5.117 | -0.024 | 0.0% | 0.0% | 0.0 | 0.7201 (ref) | 0.8734 | n/a (not reported) |
| MOT17-11 | AccMPEG (q=0.45) | 3.913 | 4.469 | -0.556 | 23.17% | 12.7% | +10.47 | 0.7188 (-0.0013) | 0.8736 | n/a (not reported; <=2% drop) |
| MOT17-11 | Codec AQ | 3.152 | 4.101 | -0.949 | 38.11% | 19.9% | +18.21 | 0.7159 (-0.0042) | 0.8731 | n/a (not reported; <=2% drop) |
| MOT17-11 | **How2Compress** | 3.700 | 3.488 | +0.212 | 27.36% | 31.8% | -4.44 | 0.7151 (-0.0050) | 0.8737 | n/a (not reported; <=2% drop) |
| MOT17-13 | Uniform QP30 | 3.732 | 3.711 | +0.021 | 0.0% | 0.0% | 0.0 | 0.6539 (ref) | 0.8823 | n/a (not reported) |
| MOT17-13 | AccMPEG (q=0.45) | 3.053 | 3.300 | -0.247 | 18.19% | 11.1% | +7.09 | 0.6543 (+0.0004) | 0.8821 | n/a (not reported; <=2% drop) |
| MOT17-13 | Codec AQ | 2.441 | 3.144 | -0.703 | 34.58% | 15.3% | +19.28 | 0.6473 (-0.0067) | 0.8820 | n/a (not reported; <=2% drop) |
| MOT17-13 | **How2Compress** | 1.700 | 2.759 | -1.059 | 54.46% | 25.7% | +28.76 | 0.6456 (-0.0084) | 0.8732 | n/a (not reported; <=2% drop) |
| **6-Seq Mean** | Uniform QP30 | **3.925** | **3.927** | **-0.003** | **0.0%** | **0.0%** | **0.0** | 0.6422 (ref) | 0.8372 | n/a (not reported) |
| **6-Seq Mean** | AccMPEG | **3.057** | **3.472** | **-0.415** | **21.5%** | **10.9%** | **+10.6** | 0.6409 (-0.0013) | 0.8372 | n/a (not reported; <=2% drop) |
| **6-Seq Mean** | Codec AQ | **2.396** | **3.110** | **-0.714** | **37.6%** | **20.4%** | **+17.2** | 0.6379 (-0.0043) | 0.8369 | n/a (not reported; <=2% drop) |
| **6-Seq Mean** | **How2Compress** | **2.434** | **2.678** | **-0.244** | **36.5%** | **30.1%** | **+6.4** | 0.6390 (-0.0032) | 0.8331 | n/a (not reported; <=2% drop) |

**MOT17 `How2Compress` Saving Ratio Comparison (Paper Table 3 bottom row):**

| Seq | How2Compress Ours (Mbps / %) | How2Compress Anchor (Mbps / %) | Δ Bitrate | Ours δ vs 2nd-Best (incl. CRF AQ) | Ours Saving Ratio vs AccMPEG | Anchor δ vs 2nd-Best | Ref mAP50-95 Ours (vs QP25) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02 | 1.733 (57.47%) | 2.023 (50.4%) | -0.290 | 1.39x | 1.64x | 1.77x | 0.9008 |
| MOT17-04 | 1.348 (18.13%) | 1.388 (15.7%) | -0.040 | 0.68x | 1.03x | 0.91x | 0.9535 |
| MOT17-09 | 3.130 (21.34%) | 2.943 (26.2%) | +0.187 | 0.51x | 1.60x | 1.43x | 0.9631 |
| MOT17-10 | 2.995 (40.38%) | 3.469 (31.0%) | -0.474 | 0.95x | 1.85x | 1.35x | 0.9298 |
| MOT17-11 | 3.700 (27.36%) | 3.488 (31.8%) | +0.212 | 0.72x | 1.18x | 1.60x | 0.9476 |
| MOT17-13 | 1.700 (54.46%) | 2.759 (25.7%) | -1.059 | 1.57x | 2.99x | 1.68x | 0.8954 |
| **6-Seq Mean** | **2.434 (36.5%)** | **2.678 (30.1%)** | **-0.244** | 0.97x | **1.72x** | 1.46x | **0.9317** (AQ: 0.9233) |

> *Note on Codec AQ*: Because upstream `libx264` disables AQ under `-qp 30`, our Codec AQ baseline uses `-crf 30 -x264-params aq-mode=1` (see [Deviations from the Paper](#deviations-from-the-paper)), which compresses more aggressively than the paper's Codec AQ (`Ours` mean `2.396 Mbps` / `-37.6%` vs `Anchor` `3.110 Mbps` / `-20.4%`) at the cost of lower reference detection fidelity (`Ours` `How2Compress` ref mAP50-95 `0.9317` > `Codec AQ` `0.9233`).

### 2. MOT17 Post-Compression SSIM (Paper Table 4)

Lower SSIM with preserved detection accuracy indicates more aggressive compression of task-irrelevant background macroblocks. Reproduced SSIM reproduces the exact paper hierarchy (`Codec AQ > AccMPEG > How2Compress`).

| Seq | Codec AQ Ours | Codec AQ Anchor | Δ AQ | AccMPEG Ours | AccMPEG Anchor | Δ AccMPEG | **How2Compress Ours** | **How2Compress Anchor** | **Δ How2Compress** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02 | 0.968 | 0.981 | -0.013 | 0.925 | 0.945 | -0.020 | **0.881** | **0.907** | **-0.026** |
| MOT17-04 | 0.965 | 0.983 | -0.018 | 0.949 | 0.949 | 0.000 | **0.951** | **0.948** | **+0.003** |
| MOT17-09 | 0.948 | 0.971 | -0.023 | 0.909 | 0.900 | +0.009 | **0.897** | **0.871** | **+0.026** |
| MOT17-10 | 0.964 | 0.984 | -0.020 | 0.953 | 0.948 | +0.005 | **0.948** | **0.939** | **+0.009** |
| MOT17-11 | 0.957 | 0.982 | -0.025 | 0.940 | 0.930 | +0.010 | **0.946** | **0.919** | **+0.027** |
| MOT17-13 | 0.965 | 0.985 | -0.020 | 0.940 | 0.930 | +0.010 | **0.921** | **0.928** | **-0.007** |
| **6-Seq Mean** | **0.961** | **0.981** | **-0.020** | **0.936** | **0.934** | **+0.002** | **0.924** | **0.919** | **+0.005** |

### 3. VisDrone2019-VID-val Zero-Shot Transfer (Paper Table 3)

Zero-shot evaluation across all 7 VisDrone validation sequences (resized to 1920x1080, 2,846 frames total) using the `MOT17-04`-trained `How2Compress` and `AccMPEG` EA checkpoints (zero retraining) with `yolo11x.pt` (`classes=[0, 2]`, person/car) against QP25 reference detections.

| Seq | Uni Ours (Mbps) | Uni Anchor (Mbps) | AccMPEG Ours (Mbps / %) | AccMPEG Anchor (Mbps / %) | Codec AQ Ours (Mbps / %) | Codec AQ Anchor (Mbps / %) | **How2Compress Ours (Mbps / %)** | **How2Compress Anchor (Mbps / %)** | Δ H2C Bitrate | H2C mAP50 Ours (Uni) | Anchor mAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `uav0000086_00000_v` (086) | 3.73 | 4.27 | 3.19 (14.4%) | 3.61 (15.5%) | 2.14 (42.5%) | 2.91 (31.9%) | **2.53 (32.0%)** | **2.53 (40.7%)** | 0.00 | 0.949 (0.969) | n/a (not reported) |
| `uav0000117_02622_v` (117) | 2.98 | 3.59 | 2.56 (14.2%) | 3.02 (15.9%) | 1.86 (37.6%) | 2.92 (18.7%) | **2.13 (28.5%)** | **2.30 (35.9%)** | -0.17 | 0.721 (0.850) | n/a (not reported) |
| `uav0000137_00458_v` (137) | 4.81 | 5.53 | 4.24 (11.8%) | 4.66 (15.7%) | 2.56 (46.8%) | 3.72 (32.7%) | **3.57 (25.9%)** | **3.39 (38.7%)** | +0.18 | 0.830 (0.911) | n/a (not reported) |
| `uav0000182_00000_v` (182) | 7.39 | 8.52 | 6.42 (13.1%) | 7.13 (16.3%) | 3.69 (50.1%) | 5.88 (31.0%) | **4.60 (37.8%)** | **4.38 (48.6%)** | +0.22 | 0.800 (0.871) | n/a (not reported) |
| `uav0000268_05773_v` (268) | 8.31 | 9.08 | 6.29 (24.4%) | 7.21 (20.6%) | 2.97 (64.3%) | 4.64 (48.9%) | **2.62 (68.5%)** | **5.47 (39.8%)** | -2.85 | 0.824 (0.850) | n/a (not reported) |
| `uav0000305_00000_v` (305) | 3.55 | 3.81 | 3.05 (13.9%) | 3.31 (13.1%) | 2.27 (36.0%) | 3.09 (18.9%) | **2.41 (32.1%)** | **2.25 (40.9%)** | +0.16 | 0.764 (0.817) | n/a (not reported) |
| `uav0000339_00001_v` (339) | 2.01 | 2.52 | 1.76 (12.3%) | 2.14 (15.1%) | 1.32 (34.2%) | 2.06 (18.3%) | **1.46 (27.4%)** | **1.60 (36.5%)** | -0.14 | 0.801 (0.886) | n/a (not reported) |
| **7-Seq Mean** | **4.68** | **5.33** | 3.93 (14.9%) | 4.44 (16.0%) | 2.40 (44.5%) | 3.60 (28.6%) | **2.76 (36.0%)** | **3.13 (40.2%)** | **-0.37** | 0.813 (0.879) | n/a (not reported) |

### 4. Region-aware Emphasis Routing (RER) Ablation (Paper Table 5)

Evaluated on `MOT17-02` (`Uniform QP30 = 4.075 Mbps`, `GT mAP50-95 = 0.6439`). Paper Table 5 normalizes post-compression bitrate (`Comp`) to `How2Compress (w/ RER, decay=0.1) = 1.00x` and flags accuracy deviation `>= 10%` in gray. In our reproduction, we normalize `Ours Comp` to `Ours w/ RER decay=0.1 (last) = 1.895 Mbps (1.00x)`.

| Setting | Decay | Bitrate Ours `last` / `best` (Mbps) | Comp Norm Ours (`last`) | Comp Norm Anchor | Anchor Time | GT mAP50-95 Ours (`last`) | Ref mAP50-95 Ours (`last`) | Anchor Accuracy Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| How2Compress (w/ RER) | 0.1 | 1.895 / 1.685 | 1.00x | 1.00x (1x) | 1x | 0.6434 | 0.9145 | < 2% |
| How2Compress (w/ RER) | 0.15 | n/a (not run) | n/a (not run) | 0.98x | 1x | n/a (not run) | n/a (not run) | < 2% |
| How2Compress (w/ RER) | 0.2 | 2.005 / 1.770 | 1.06x | 0.99x | 1.3x | 0.6406 | 0.9123 | < 2% |
| How2Compress (w/ RER) | 0.25 | n/a (not run) | n/a (not run) | 0.96x | 1.6x | n/a (not run) | n/a (not run) | < 2% |
| How2Compress (w/ RER) | 0.3 | 1.751 / 1.751 | 0.92x | 0.97x | 1.6x | 0.6391 | 0.9049 | < 2% |
| How2Compress (w/o RER) | 0.1 | 0.956 / 1.315 | 0.50x | 0.83x | 2x | 0.6120 | 0.8068 | >= 10% drop |
| How2Compress (w/o RER) | 0.15 | n/a (not run) | n/a (not run) | 0.87x | 2x | n/a (not run) | n/a (not run) | >= 10% drop |
| How2Compress (w/o RER) | 0.2 | 1.092 / 1.091 | 0.58x | 0.81x | 2x | 0.6126 | 0.8126 | >= 10% drop |
| How2Compress (w/o RER) | 0.25 | n/a (not run) | n/a (not run) | 0.83x | 2x | n/a (not run) | n/a (not run) | >= 10% drop |
| How2Compress (w/o RER) | 0.3 | 1.125 / 1.384 | 0.59x | 0.88x | 2x | 0.6096 | 0.8069 | >= 10% drop |

> **Key verification**: Removing RER collapses reference mAP50-95 from `0.9106` to `0.8088` (**`-10.18` pp drop**, matching Anchor's `>= 10%` accuracy drop) and drops GT mAP50-95 from `0.6410` to `0.6114` (`-2.96` pp) across all tested decays (`0.1, 0.2, 0.3`).

### 5. Backbone, Detector Backend, and Execution Interval Ablations (Paper Fig. 8a/b/c)

#### Fig. 8a — EA Model Backbone Ablation (`MOT17-02`)

| Backbone | Bitrate Ours (Mbps) | Saving Ours (%) | Saving Anchor (Fig. 8a) | Δ Saving (pp) | GT mAP50-95 Ours | Ref mAP50-95 Ours | 1080p Latency Ours (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileViTv2 (default) | 1.733 | 57.47% | 50.4% | +7.07 | 0.6392 | 0.9008 | 11.48 |
| SegFormer (MiT-B0) | 0.968 | 76.24% | 49.9% | +26.34 | 0.6248 | 0.8411 | 9.66 |
| DeepLabV3-ViT | n/a (not run) | n/a (not run) | 49.7% | n/a | n/a | n/a | n/a |

#### Fig. 8b — Backend-Agnostic Transfer Without Retraining (`MOT17-02`, 200 frames)

| Detector | Method | mAP50-95 Ours (Ref QP25) | Accuracy Dev. Ours (mAP50-95) | Accuracy Dev. Ours (mAP50) | Accuracy Dev. Anchor (Fig. 8b) |
|---|---|---:|---:|---:|---:|
| DETR-ResNet-50 | How2Compress | 0.1696 (0.1777) | -0.0081 | -0.0180 | +0.021 |
| DETR-ResNet-50 | AccMPEG | 0.1762 (0.1777) | -0.0015 | -0.0023 | -0.018 |
| YOLOv5x | How2Compress | n/a (not run) | n/a (not run) | n/a (not run) | -0.032 |
| YOLOv5x | AccMPEG | n/a (not run) | n/a (not run) | n/a (not run) | -0.045 |

#### Fig. 8c — Adaptive Temporal Execution Skip Intervals (`MOT17-02`, 600 frames)

Paper Fig. 8c plots normalized accuracy as a line chart across skip intervals `0, 1, 5, 10, 30` without printed per-point numeric labels (§6.3 states that intervals `<= 5` do not significantly degrade accuracy).

| Skip Interval `k` | Stride (`k+1`) | Bitrate Ours (Mbps) | GT mAP50-95 Ours | Accuracy Ratio Ours (vs `k=0`, mAP50-95) | Accuracy Ratio Ours (vs `k=0`, mAP50) | Anchor (Fig. 8c) |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 1 | 1.733 | 0.6392 | 1.0000x | 1.0000x | 1.0x (reference) |
| 1 | 2 | 1.731 | 0.6395 | 1.0004x | 1.0002x | n/a (not reported numerically; curve in Fig. 8c) |
| 5 | 6 | 1.726 | 0.6386 | 0.9990x | 0.9996x | n/a (not reported numerically; curve in Fig. 8c) |
| 10 | 11 | 1.715 | 0.6374 | 0.9972x | 0.9998x | n/a (not reported numerically; curve in Fig. 8c) |
| 30 | 31 | 1.693 | 0.6365 | 0.9958x | 0.9996x | n/a (not reported numerically; curve in Fig. 8c) |

### 6. Computational Overhead (Paper Fig. 6b / Fig. 11 & Tables 6–8)

#### Fig. 6b / Fig. 11 — EA Model FLOPs, MACs, VRAM & A100 Latency

Note: At 1080p (`272x480` EA input with `resize_factor=4`), `How2Compress` (`Ours`: `7.26 GFLOPs`, `3.58 GMACs`, `1727.7 MACs/px`) matches the paper's `Anchor` `7.26 GFLOPs` and `3.58 GMACs` verbatim (`1726 MACs/px`, well below the `2000 MACs/px` mobile budget). At `<1080p`, our benchmark uses uniform `resize_factor=4` (`120x160`, `180x320`, `228x400`), whereas Fig. 11 used smaller inputs for lower resolutions.

| Model | Resolution | GFLOPs Ours | GFLOPs Anchor (Fig. 11) | GMACs Ours | GMACs Anchor (Fig. 11) | MACs/px Ours | MACs/px Anchor (§6.2.2) | Params (M) Ours | Peak VRAM Ours (MB) | Latency Ours (A100, ms) | Anchor Latency / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| How2Compress (MobileViTv2) | 480p | 1.08 | 0.87 | 0.53 | 0.43 | 1740.4 | n/a (not reported) | 4.39 | 23.5 | 9.93 ± 0.10 | n/a (not reported) |
| How2Compress (MobileViTv2) | 720p | 3.31 | 1.93 | 1.64 | 0.95 | 1774.1 | n/a (not reported) | 4.39 | 36.8 | 10.70 ± 0.95 | n/a (not reported) |
| How2Compress (MobileViTv2) | 900p | 5.16 | 3.02 | 2.55 | 1.49 | 1768.9 | n/a (not reported) | 4.39 | 50.2 | 11.29 ± 0.83 | n/a (not reported) |
| How2Compress (MobileViTv2) | 1080p | 7.26 | 7.26 | 3.58 | 3.58 | 1727.7 | 1726 | 4.39 | 62.2 | 11.48 ± 0.19 | < 6 ms avg interleaved (§6.2.2); VRAM n/a |
| AccMPEG (MobileNetV2) | 480p | 0.25 | n/a (not reported) | 0.12 | n/a (not reported) | 398.1 | n/a (not reported) | 5.30 | 57.6 | 9.28 ± 0.13 | n/a (not reported) |
| AccMPEG (MobileNetV2) | 720p | 0.75 | n/a (not reported) | 0.37 | n/a (not reported) | 399.0 | n/a (not reported) | 11.45 | 90.2 | 10.46 ± 0.38 | n/a (not reported) |
| AccMPEG (MobileNetV2) | 900p | 1.21 | n/a (not reported) | 0.59 | n/a (not reported) | 412.4 | n/a (not reported) | 16.83 | 118.1 | 11.11 ± 0.36 | n/a (not reported) |
| AccMPEG (MobileNetV2) | 1080p | 1.66 | n/a (not reported) | 0.81 | n/a (not reported) | 391.7 | n/a (not reported) | 23.13 | 151.3 | 11.88 ± 0.52 | n/a (not reported) |
| SegFormer (MiT-B0) | 480p | 0.33 | n/a (not reported) | 0.16 | n/a (not reported) | 536.6 | n/a (not reported) | 3.32 | 47.1 | 8.48 ± 0.41 | n/a (not reported) |
| SegFormer (MiT-B0) | 720p | 1.01 | n/a (not reported) | 0.50 | n/a (not reported) | 540.4 | n/a (not reported) | 3.32 | 52.0 | 8.66 ± 0.10 | n/a (not reported) |
| SegFormer (MiT-B0) | 900p | 1.62 | n/a (not reported) | 0.80 | n/a (not reported) | 555.9 | n/a (not reported) | 3.32 | 56.2 | 9.19 ± 0.11 | n/a (not reported) |
| SegFormer (MiT-B0) | 1080p | 2.22 | n/a (not reported) | 1.10 | n/a (not reported) | 529.6 | n/a (not reported) | 3.32 | 61.1 | 9.66 ± 0.13 | n/a (not reported) |

#### Tables 6–8 — Quantile Categorization Latency Benchmark (`Ours` A100 vs `Anchor` RTX 3090)

Paper Tables 6–8 benchmark quantile categorization overhead on RTX 3090 (plus Jetson Orin Nano, Xavier NX, and AGX Xavier); below we compare our A100-40GB measurements against the paper's RTX 3090 anchor.

| Resolution | NumPy Ours (ms / norm) | NumPy Anchor RTX 3090 (ms / norm) | Numba Ours (ms / norm) | Numba Anchor RTX 3090 (ms / norm) | PyTorch CUDA Ours (ms / norm) | PyTorch CUDA Anchor RTX 3090 (ms / norm) |
|---|---:|---:|---:|---:|---:|---:|
| 480x640 | 17.16 ± 0.22 (10.2x) | 18.06 ± 4.42 (5.2x) | 9.45 ± 0.13 (5.6x) | 24.72 ± 8.98 (7.1x) | 1.68 ± 0.02 (1.0x) | 3.47 ± 1.23 (1.0x) |
| 720x1280 | 51.15 ± 0.38 (18.1x) | 54.76 ± 1.92 (6.2x) | 27.63 ± 0.06 (9.8x) | 55.61 ± 5.59 (6.3x) | 2.82 ± 0.02 (1.0x) | 8.81 ± 1.38 (1.0x) |
| 900x1600 | 80.23 ± 0.49 (20.5x) | 89.05 ± 1.20 (13.0x) | 42.80 ± 0.77 (10.9x) | 59.77 ± 6.18 (8.8x) | 3.91 ± 0.02 (1.0x) | 6.83 ± 2.14 (1.0x) |
| 1080x1920 | 111.93 ± 0.75 (20.6x) | 129.45 ± 2.94 (18.2x) | 57.41 ± 0.69 (10.6x) | 73.55 ± 3.91 (10.3x) | 5.44 ± 0.05 (1.0x) | 7.13 ± 0.54 (1.0x) |

### 7. Downstream Task Generalization (Paper Tables 9 & 10)

#### Table 9 — Pose Estimation (`yolo11m-pose.pt`, OKS / PCK@0.2 / PCK@0.5 vs QP25 Reference)

Paper Table 9 reports `Codec AQ`, `AccMPEG`, and `How2Compress` (it does not report `Uniform QP30`). Note: `Anchor Mean` is computed as the arithmetic mean of the 6 published per-sequence Anchor entries.

| Seq | Method | OKS / PCK@0.2 / PCK@0.5 (`Ours`) | OKS / PCK@0.2 / PCK@0.5 (`Anchor`) | Δ OKS (Ours - Anchor) |
|---|---|---:|---:|---:|
| MOT17-02 | **How2Compress** | 0.958 / 0.802 / 0.923 | 0.947 / 0.839 / 0.924 | +0.011 |
| MOT17-02 | AccMPEG | 0.932 / 0.772 / 0.907 | 0.954 / 0.854 / 0.936 | -0.022 |
| MOT17-02 | Codec AQ | 0.930 / 0.741 / 0.897 | 0.956 / 0.862 / 0.940 | -0.026 |
| MOT17-02 | Uniform QP30 | 0.934 / 0.775 / 0.915 | n/a (not reported) | n/a |
| MOT17-04 | **How2Compress** | 0.946 / 0.841 / 0.947 | 0.939 / 0.880 / 0.943 | +0.007 |
| MOT17-04 | AccMPEG | 0.954 / 0.860 / 0.950 | 0.948 / 0.894 / 0.951 | +0.006 |
| MOT17-04 | Codec AQ | 0.950 / 0.856 / 0.946 | 0.968 / 0.921 / 0.966 | -0.018 |
| MOT17-04 | Uniform QP30 | 0.960 / 0.883 / 0.958 | n/a (not reported) | n/a |
| MOT17-09 | **How2Compress** | 0.968 / 0.866 / 0.940 | 0.954 / 0.886 / 0.937 | +0.014 |
| MOT17-09 | AccMPEG | 0.970 / 0.864 / 0.943 | 0.964 / 0.892 / 0.944 | +0.006 |
| MOT17-09 | Codec AQ | 0.961 / 0.830 / 0.928 | 0.970 / 0.900 / 0.948 | -0.009 |
| MOT17-09 | Uniform QP30 | 0.972 / 0.873 / 0.947 | n/a (not reported) | n/a |
| MOT17-10 | **How2Compress** | 0.933 / 0.847 / 0.916 | 0.919 / 0.886 / 0.934 | +0.014 |
| MOT17-10 | AccMPEG | 0.931 / 0.857 / 0.921 | 0.926 / 0.895 / 0.932 | +0.005 |
| MOT17-10 | Codec AQ | 0.928 / 0.847 / 0.923 | 0.927 / 0.898 / 0.929 | +0.001 |
| MOT17-10 | Uniform QP30 | 0.941 / 0.881 / 0.936 | n/a (not reported) | n/a |
| MOT17-11 | **How2Compress** | 0.972 / 0.925 / 0.963 | 0.976 / 0.952 / 0.973 | -0.004 |
| MOT17-11 | AccMPEG | 0.970 / 0.918 / 0.961 | 0.975 / 0.948 / 0.966 | -0.005 |
| MOT17-11 | Codec AQ | 0.968 / 0.909 / 0.959 | 0.975 / 0.948 / 0.965 | -0.007 |
| MOT17-11 | Uniform QP30 | 0.973 / 0.930 / 0.966 | n/a (not reported) | n/a |
| MOT17-13 | **How2Compress** | 0.938 / 0.826 / 0.914 | 0.935 / 0.875 / 0.941 | +0.003 |
| MOT17-13 | AccMPEG | 0.960 / 0.850 / 0.934 | 0.933 / 0.870 / 0.934 | +0.027 |
| MOT17-13 | Codec AQ | 0.951 / 0.829 / 0.922 | 0.950 / 0.893 / 0.946 | +0.001 |
| MOT17-13 | Uniform QP30 | 0.961 / 0.857 / 0.933 | n/a (not reported) | n/a |
| **6-Seq Mean** | **How2Compress** | **0.9526 / 0.8511 / 0.9339** | **0.9450 / 0.8863 / 0.9420** | **+0.0076** |
| **6-Seq Mean** | AccMPEG | **0.9528 / 0.8534 / 0.9359** | **0.9500 / 0.8922 / 0.9438** | **+0.0028** |
| **6-Seq Mean** | Codec AQ | **0.9480 / 0.8350 / 0.9293** | **0.9577 / 0.9037 / 0.9490** | **-0.0096** |
| **6-Seq Mean** | Uniform QP30 | **0.9570 / 0.8667 / 0.9425** | n/a (not reported) | n/a |

#### Table 10 — Multi-Object Tracking (ByteTrack, MOTA / MOTP / IDF1 vs QP25 Reference)

Evaluated with two independent persistent ByteTrack trackers (`mot17-m.pt` / `best_MOT_1920.pt`, `persist=True`) and global Hungarian IDF1 matching. Paper Table 10 reports `Codec AQ`, `AccMPEG`, and `How2Compress` (it does not report `Uniform QP30` or `IDSW`).

| Seq | Method | MOTA / MOTP / IDF1 (`Ours`) | MOTA / MOTP / IDF1 (`Anchor`) | Δ MOTA (Ours - Anchor) | IDSW (`Ours` / `Anchor`) |
|---|---|---:|---:|---:|---:|
| MOT17-02 | **How2Compress** | 0.919 / 0.953 / 0.786 | 0.891 / 0.941 / 0.927 | +0.028 | 182 / n/a |
| MOT17-02 | AccMPEG | 0.932 / 0.962 / 0.750 | 0.882 / 0.949 / 0.934 | +0.050 | 159 / n/a |
| MOT17-02 | Codec AQ | 0.924 / 0.949 / 0.777 | 0.910 / 0.949 / 0.938 | +0.014 | 179 / n/a |
| MOT17-02 | Uniform QP30 | 0.935 / 0.964 / 0.715 | n/a (not reported) | n/a | 146 / n/a |
| MOT17-04 | **How2Compress** | 0.979 / 0.970 / 0.964 | 0.982 / 0.961 / 0.982 | -0.003 | 66 / n/a |
| MOT17-04 | AccMPEG | 0.975 / 0.965 / 0.964 | 0.983 / 0.962 / 0.985 | -0.008 | 65 / n/a |
| MOT17-04 | Codec AQ | 0.981 / 0.971 / 0.975 | 0.982 / 0.971 / 0.989 | -0.001 | 52 / n/a |
| MOT17-04 | Uniform QP30 | 0.984 / 0.977 / 0.974 | n/a (not reported) | n/a | 58 / n/a |
| MOT17-09 | **How2Compress** | 0.957 / 0.977 / 0.790 | 0.972 / 0.967 / 0.964 | -0.015 | 20 / n/a |
| MOT17-09 | AccMPEG | 0.958 / 0.977 / 0.845 | 0.974 / 0.971 / 0.976 | -0.016 | 21 / n/a |
| MOT17-09 | Codec AQ | 0.948 / 0.971 / 0.807 | 0.978 / 0.977 / 0.982 | -0.030 | 31 / n/a |
| MOT17-09 | Uniform QP30 | 0.945 / 0.978 / 0.865 | n/a (not reported) | n/a | 28 / n/a |
| MOT17-10 | **How2Compress** | 0.925 / 0.960 / 0.862 | 0.909 / 0.944 / 0.935 | +0.016 | 117 / n/a |
| MOT17-10 | AccMPEG | 0.932 / 0.963 / 0.815 | 0.909 / 0.951 / 0.942 | +0.023 | 138 / n/a |
| MOT17-10 | Codec AQ | 0.911 / 0.951 / 0.793 | 0.930 / 0.955 / 0.950 | -0.019 | 137 / n/a |
| MOT17-10 | Uniform QP30 | 0.934 / 0.964 / 0.780 | n/a (not reported) | n/a | 129 / n/a |
| MOT17-11 | **How2Compress** | 0.962 / 0.976 / 0.883 | 0.965 / 0.963 / 0.945 | -0.003 | 22 / n/a |
| MOT17-11 | AccMPEG | 0.968 / 0.976 / 0.870 | 0.960 / 0.965 / 0.961 | +0.008 | 15 / n/a |
| MOT17-11 | Codec AQ | 0.962 / 0.972 / 0.953 | 0.970 / 0.973 / 0.972 | -0.008 | 14 / n/a |
| MOT17-11 | Uniform QP30 | 0.975 / 0.980 / 0.922 | n/a (not reported) | n/a | 14 / n/a |
| MOT17-13 | **How2Compress** | 0.939 / 0.955 / 0.855 | 0.919 / 0.949 / 0.911 | +0.020 | 88 / n/a |
| MOT17-13 | AccMPEG | 0.960 / 0.961 / 0.901 | 0.923 / 0.943 / 0.932 | +0.037 | 63 / n/a |
| MOT17-13 | Codec AQ | 0.944 / 0.946 / 0.853 | 0.928 / 0.950 / 0.941 | +0.016 | 90 / n/a |
| MOT17-13 | Uniform QP30 | 0.962 / 0.962 / 0.902 | n/a (not reported) | n/a | 60 / n/a |
| **6-Seq Mean / Total IDSW** | **How2Compress** | **0.9468 / 0.9650 / 0.8566** | **0.9397 / 0.9542 / 0.9440** | **+0.0071** | **495** / n/a |
| **6-Seq Mean / Total IDSW** | AccMPEG | **0.9540 / 0.9674 / 0.8576** | **0.9385 / 0.9568 / 0.9550** | **+0.0155** | **461** / n/a |
| **6-Seq Mean / Total IDSW** | Codec AQ | **0.9452 / 0.9601 / 0.8594** | **0.9497 / 0.9625 / 0.9620** | **-0.0045** | **503** / n/a |
| **6-Seq Mean / Total IDSW** | Uniform QP30 | **0.9557 / 0.9708 / 0.8597** | n/a (not reported) | n/a | **435** / n/a |

### 8. Proxy Emphasis Thresholds (PET, Algorithm 1)

| Seq | `τ_roi` (p90) Ours (`myh264`) | `τ_roi` Paper YAML (NVENC) | `τ_bg` (p50) Ours (`myh264`) | `τ_bg` Paper YAML (NVENC) |
|---|---:|---:|---:|---:|
| MOT17-02 | 0.9875 | 0.988 | 0.8745 | 0.921 |
| MOT17-04 | 0.9952 | 0.993 | 0.9613 | 0.965 |
| MOT17-09 | 0.9799 | 0.982 | 0.8954 | 0.931 |
| MOT17-10 | 0.9921 | 0.993 | 0.9511 | 0.971 |
| MOT17-11 | 0.9903 | 0.991 | 0.9445 | 0.947 |
| MOT17-13 | 0.9899 | 0.991 | 0.9218 | 0.952 |

## Deviations from the Paper

Every methodological or systems difference between this A100 reproduction and the original RTX 3090 + NVENC setup in Wu et al. (ACM MM 2025) is documented explicitly below:

1. **CPU `myh264`/`libx264` replaces NVIDIA NVENC during training**: The NVIDIA A100-SXM4-40GB lacks NVENC hardware engines (`libnvidia-encode.so` is absent). We patched `myh264` (`FFmpeg 4.4.git` + `x264` `X264_BUILD 163`) to accept per-process `MYH264_QP_FILE` / `MYH264_OP_FILE` environment variables so 12 CPU workers encode macroblock-QP frames lock-free in `/dev/shm` using the paper's 5-level QP mapping `{0: 45, 1: 43, 2: 37, 3: 34, 4: 30}` (see [`third_party/myh264/BUILD.md`](third_party/myh264/BUILD.md)).
2. **Three codec & reference alignment fixes**: During initial runs on MOT17-04/09/10, three codec discrepancies caused background macroblocks to collapse to level 4 (QP30); fixing all three eliminated collapse and matched Paper Table 3 Uniform QP30 within `0.0–0.2%` across all 6 sequences:
   - *Deblocking preservation (`placeholder_qp=30`)*: Passing `-qp 10` as a placeholder to `myh264` triggered x264's `qp <= 15` in-loop deblocking bypass. Raising `placeholder_qp` to `30` restores deblocking and makes all-QP30 `myh264` pixel-identical (`SSIM = 1.0000`) to `libx264 -qp 30 -x264-params aq-mode=0:ipratio=1.0`.
   - *Exact QP30/QP45 references (`ipratio=1.0`) & `reference_dir` loading*: Single-frame `MOT17DetH264/{30,45}` files are encoded with `aq-mode=0:ipratio=1.0` (avoiding x264's default `ipratio=1.4`, which encodes I-frames at QP27/QP42), and `MOTDataset`/`VisDroneDataset` load `<reference_dir>/<seq>/30/*.h264` as the SSIM reference during training (consistent with `eval_mbssim.py` and `PandaDataset`).
   - *Flat-QP30 Uniform baseline (`ipratio=1.0:pbratio=1.0`)*: `UNI30CHUNK/uni-*.mp4` (and VisDrone `uni-*.mp4`) use `-qp 30 -x264-params aq-mode=0:ipratio=1.0:pbratio=1.0` so Uniform QP30 uses the exact same flat per-frame QP semantics as `myh264` mode 20 and Paper Table 3.
3. **Codec AQ uses CRF mode (`-crf 30 -x264-params aq-mode=1`)**: In upstream `libx264` (`x264_validate_parameters`), Constant Quantizer mode (`-qp 30`) unconditionally forces `aq-mode=0`, making `-qp 30 -x264-params aq-mode=1` a byte-identical no-op. We use `-crf 30 -x264-params aq-mode=1` so variance-based macroblock AQ is genuinely active (which yields lower bitrates than the paper's Codec AQ baseline while slightly lowering reference detection mAP relative to `How2Compress`).
4. **CPU-`myh264` PET re-profiling & `--raw-logits` training**: PET thresholds `(τ_roi, τ_bg)` were re-profiled on CPU `myh264` (`--use-profiled-pet`, Algorithm 1) rather than reusing NVENC YAML thresholds, and EA models were trained with `--raw-logits` (passing raw logits directly to `CrossEntropyLoss` instead of double-softmax) for 4 epochs per MOT17 sequence using Paper Eq. (1) checkpoint selection (lowest validation bytes subject to `ΔmAP50-95 >= -0.02`).
5. **Fine-tuned MOT17 YOLOv8m detector**: Because the paper's fine-tuned detector checkpoints are not publicly distributed, we fine-tuned `yolov8m.pt` for 12 epochs on QP25 MOT17Det frames (`80/20` temporal split, `imgsz=1920`, `rect=True`, 1 class `pedestrian`; held-out val `mAP50=0.8815`, `mAP50-95=0.6470`). See [Artifacts Not Included](#artifacts-not-included) below for the exact regeneration command.
6. **Per-sequence AccMPEG quantiles**: AccMPEG models are trained with `--force-accgrad` on the `ipratio=1.0` QP30/QP45 frames using the per-sequence quantiles `0.35` (`MOT17-02`, `MOT17-04`) and `0.45` (`MOT17-09`, `MOT17-10`, `MOT17-11`, `MOT17-13`).
7. **Updated software stack**: Executed on Ubuntu 24.04 with Python `3.13`, PyTorch `2.14.1+cu130`, `transformers 5.24.0`, `ultralytics 8.4.228`, `supervision 0.32.3`, `lap 0.5.14`, `pytorch-msssim 1.0.0`, `calflops 0.3.2`, and system `ffmpeg 6.1.1` (with compatibility updates for `supervision 0.32.3` metrics API, vectorized RER, BGR->RGB tensor handling, and single-GPU execution).
8. **NVIDIA AI City Challenge 2021 omitted**: The AI City Challenge 2021 dataset requires gated challenge registration and is not reproduced here; MOT17 (all 6 sequences) and VisDrone2019-VID-val (all 7 sequences) are reproduced in full.

## Environment & How to Reproduce

### 1. Hardware & Software Tested
- **GPU**: 1x NVIDIA A100-SXM4-40GB (Google Colab), 12 vCPUs, 83 GB RAM
- **OS / Python**: Ubuntu 24.04, Python 3.13, CUDA 13.0 (`torch 2.14.1+cu130`)
- **Key packages**: `transformers 5.24.0`, `ultralytics 8.4.228`, `supervision 0.32.3`, `lap 0.5.14`, `pytorch-msssim 1.0.0`, `calflops 0.3.2`, `numba`, `easydict`, `filelock`, `pyyaml`, `scipy`, `tqdm`
- **Codecs**: System `ffmpeg 6.1.1` (`libx264`) + custom patched `myh264` installed at `/myh264`

### 2. Build Custom `myh264` Codec
Follow [`third_party/myh264/BUILD.md`](third_party/myh264/BUILD.md) and apply [`third_party/myh264/myh264.patch`](third_party/myh264/myh264.patch) to build `/myh264/bin/ffmpeg` with `MYH264_QP_FILE` / `MYH264_OP_FILE` support.

### 3. Environment Variables & Datasets
Download [MOT17Det](https://motchallenge.net/data/MOT17Det/) into `$HOW2COMPRESS_DATA/MOT17Det/` and [VisDrone2019-VID-val](https://github.com/VisDrone/VisDrone-Dataset) into `$HOW2COMPRESS_DATA/VisDrone2019-VID-val/`, then export:

```bash
export HOW2COMPRESS_ROOT=/content/how2compress
export HOW2COMPRESS_DATA=/content/dataset
export MYH264_DIR=/myh264
export PRETRAINED_DIR=/content/pretrained
export OUTPUT_DIR=/content/how2compress/outputs
export HOW2COMPRESS_ENCODER=myh264
export HOW2COMPRESS_WORKERS=12
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
```

### 4. Run Unit Tests & End-to-End Reproduction Pipeline
All stages are orchestrated via [`reproduce_a100.py`](reproduce_a100.py) (use `--seqs MOT17-02` for a fast single-sequence smoke test):

```bash
# 0. Verify RER equivalence, codec RC args, and metric sanitization
python tests/test_rer_equivalence.py

# 1. Prepare MOT17 YUVs, exact QP30/QP45 single-frame H.264 (ipratio=1.0), QP25 ref, flat-QP30 Uni, and CRF30 Codec AQ chunks
python reproduce_a100.py prepare-mot17 --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13

# 2. Fine-tune YOLOv8m detector on QP25 MOT17 frames (12 epochs, imgsz=1920, 80/20 temporal split)
python reproduce_a100.py train-detector --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13 --base-model yolov8m.pt --epochs 12 --imgsz 1920 --batch 8 --frame-stride 1

# 3. Profile CPU-myh264 Proxy Emphasis Thresholds (Algorithm 1)
python reproduce_a100.py profile-pet --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13

# 4. Train How2Compress EA models (4 epochs/seq, --raw-logits, CPU-profiled PET)
python reproduce_a100.py train-h2c --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13 --epochs 4 --raw-logits --use-profiled-pet

# 5. Train AccMPEG baselines (auto paper quantiles: 0.35 on MOT17-02/04, 0.45 on MOT17-09/10/11/13)
python reproduce_a100.py train-accmpeg --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13 --force-accgrad

# 6. Evaluate MOT17 Table 3 (bitrate & mAP) and Table 4 (SSIM)
python reproduce_a100.py eval-mot17 --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13

# 7. Evaluate VisDrone zero-shot transfer (Table 3, MOT17-04 checkpoints + yolo11x.pt)
python reproduce_a100.py eval-visdrone --detector yolo11x.pt

# 8. Run Table 5 (RER) and Fig. 8a/b/c (backbone, DETR backend, skip intervals) ablations on MOT17-02
python reproduce_a100.py eval-ablations --seq MOT17-02 --which all --raw-logits --use-profiled-pet

# 9. Evaluate downstream Pose (Table 9) and Tracking (Table 10) across all 6 MOT17 sequences
python reproduce_a100.py eval-tracking-pose --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13

# 10. Benchmark EA model FLOPs/VRAM/latency (Fig. 6b/11) and quantile latency (Tables 6-8)
python reproduce_a100.py eval-overhead

# 11. Aggregate outputs into reproduction_report.md (and regenerate this README)
python reproduce_a100.py summary
python tools/generate_readme.py
```

## Raw Provenance & Included Artifacts

Every `Ours` number in this README is generated directly by [`tools/generate_readme.py`](tools/generate_readme.py) from the raw JSON artifacts under [`reproduction_results/outputs/`](reproduction_results/outputs/):

- [`reproduction_results/outputs/eval_mot17.json`](reproduction_results/outputs/eval_mot17.json) — MOT17 Table 3 bitrates/savings, GT & ref mAP, Table 4 SSIM
- [`reproduction_results/outputs/eval_visdrone.json`](reproduction_results/outputs/eval_visdrone.json) — VisDrone zero-shot Table 3 bitrates/savings & detection mAP
- [`reproduction_results/outputs/eval_ablations.json`](reproduction_results/outputs/eval_ablations.json) — Table 5 RER, Fig. 8a SegFormer, Fig. 8b DETR, Fig. 8c skip intervals
- [`reproduction_results/outputs/eval_tracking_pose.json`](reproduction_results/outputs/eval_tracking_pose.json) — Table 9 Pose (OKS/PCK) & Table 10 Tracking (MOTA/MOTP/IDF1/IDSW)
- [`reproduction_results/outputs/eval_overhead.json`](reproduction_results/outputs/eval_overhead.json) & [`overhead_flops.json`](reproduction_results/outputs/overhead_flops.json) — Fig. 6b/11 & Tables 6–8 benchmarks
- [`reproduction_results/outputs/pet_thresholds.json`](reproduction_results/outputs/pet_thresholds.json) — CPU `myh264` profiled PET thresholds vs YAML values
- [`reproduction_results/outputs/h2c_checkpoints.json`](reproduction_results/outputs/h2c_checkpoints.json) & [`accmpeg_checkpoints.json`](reproduction_results/outputs/accmpeg_checkpoints.json) — Training checkpoint provenance
- [`reproduction_results/outputs/reproduction_report.md`](reproduction_results/outputs/reproduction_report.md) — Raw auto-generated summary from Colab
- [`third_party/myh264/`](third_party/myh264/) — `myh264.patch` and `BUILD.md` for building the custom macroblock-QP H.264 encoder

### Included Checkpoints (`reproduction_results/checkpoints/`)

| Path | Size |
|---|---:|
| [`reproduction_results/checkpoints/h2c/MOT17-02/best.pth`](reproduction_results/checkpoints/h2c/MOT17-02/best.pth) | 16.91 MiB |
| [`reproduction_results/checkpoints/h2c/MOT17-04/best.pth`](reproduction_results/checkpoints/h2c/MOT17-04/best.pth) | 16.91 MiB |
| [`reproduction_results/checkpoints/h2c/MOT17-09/best.pth`](reproduction_results/checkpoints/h2c/MOT17-09/best.pth) | 16.91 MiB |
| [`reproduction_results/checkpoints/h2c/MOT17-10/best.pth`](reproduction_results/checkpoints/h2c/MOT17-10/best.pth) | 16.91 MiB |
| [`reproduction_results/checkpoints/h2c/MOT17-11/best.pth`](reproduction_results/checkpoints/h2c/MOT17-11/best.pth) | 16.91 MiB |
| [`reproduction_results/checkpoints/h2c/MOT17-13/best.pth`](reproduction_results/checkpoints/h2c/MOT17-13/best.pth) | 16.91 MiB |

### Artifacts Not Included

1. **Fine-tuned YOLOv8m MOT17 detector (`best_MOT_1920.pt`) and AccMPEG checkpoints**: These weights resided on the ephemeral Google Colab VM and were lost when the VM expired after idle timeout (all 6 `How2Compress` `best.pth` weights, `third_party/myh264/`, and all 10 raw JSON/MD outputs were preserved locally and are included in this repository).
2. **Exact commands to regenerate them**:
   - MOT17 detector (`yolov8m.pt`, `imgsz=1920`, 12 epochs on QP25 MOT17 frames, 80/20 temporal split):
     ```bash
     python reproduce_a100.py train-detector --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13 --base-model yolov8m.pt --epochs 12 --imgsz 1920 --batch 8 --frame-stride 1
     ```
   - AccMPEG baseline checkpoints (auto paper quantiles `0.35` on `MOT17-02/04`, `0.45` on `MOT17-09/10/11/13`):
     ```bash
     python reproduce_a100.py train-accmpeg --seqs MOT17-02 MOT17-04 MOT17-09 MOT17-10 MOT17-11 MOT17-13 --force-accgrad
     ```
3. **Stochasticity note**: Freshly retrained detector and AccMPEG weights will differ slightly from the exact checkpoints behind [`reproduction_results/outputs/eval_mot17.json`](reproduction_results/outputs/eval_mot17.json).

## Paper Citation (Source of `Anchor` Numbers)

This repository is an independent reproduction and adaptation; all credit for the How2Compress method and `Anchor` results belongs to the original authors:

```bibtex
@inproceedings{wu2025how2compress,
  title={How2Compress: Scalable and Efficient Edge Video Analytics via Adaptive Granular Video Compression},
  author={Wu, Yuheng and Nguyen, Thanh-Tung and Liebe, Lucas and Tau, Nhat-Quang and Espinosa Campos, Pablo and Cheng, Jinghan and Lee, Dongman},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia (ACM MM '25)},
  year={2025},
  eprint={2510.18409},
  archivePrefix={arXiv}
}
```

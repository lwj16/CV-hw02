# Computer Vision — HW2 Experiment Report

> Github Repo: [CV-HW2](https://github.com/lwj16/CV-hw02)
>
> Model Weights: [Google Drive Link](https://drive.google.com/drive/folders/1Mn6MHoAkYj5e7arx8-btBI0z-4j2f0n-?usp=sharing)

---

## Introduction

This project covers three core computer vision tasks on real-world datasets: **image classification** on Oxford-IIIT Pet, **object detection & tracking** on VisDrone aerial footage, and **semantic segmentation** on Oxford-IIIT Pet with trimap annotations. Each experiment compares multiple design choices — architectures, loss functions, training strategies — and analyzes failure modes in depth.

The three experiments are:

1. **ASGN01 — Oxford-IIIT Pet Classification**: Fine-tune ResNet34 with a hyperparameter sweep over learning rates and epochs; compare pretrained vs. from-scratch initialization and CNN vs. Transformer behavior.
2. **ASGN02 — VisDrone Detection & Tracking**: Train YOLOv8n on 10-class drone imagery, then apply ByteTrack for multi-object tracking with cross-line counting; analyze a dense-occlusion segment to diagnose a track fragmentation case.
3. **ASGN03 — Oxford-IIIT Pet Segmentation**: Train a U-Net from scratch with three loss functions (Cross-Entropy, Dice, CE+Dice) and analyze their convergence characteristics and final mIoU.

---

## Experiment 1: Image Classification (ASGN01)

### 1. Dataset and Model Setup

**Dataset**: Oxford-IIIT Pet Dataset — 7,349 images across 37 cat and dog breeds. Images are split using the official `trainval.txt` / `test.txt` lists, with 10% of trainval held out via stratified sampling for validation. This yields roughly 3,310 training, 368 validation, and 3,671 test images.

**Data augmentation** follows standard ImageNet-style pipelines:

- Training: `RandomResizedCrop(224)` + `RandomHorizontalFlip`
- Evaluation: `Resize(256)` + `CenterCrop(224)`
- Normalization: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$

**Models**: Two architectures are compared:

- **ResNet34**: Standard ResNet-34 backbone with the final fc layer replaced by `Linear(512, 37)`. New classification head weights are initialized from $\mathcal{N}(0, 0.01)$ with zero bias. Optionally loads ImageNet-1K pretrained weights.
- **ViT-Tiny**: `vit_tiny_patch16_224` from the `timm` library, with $16 \times 16$ patches and the classification head replaced for 37-class output.

### 2. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Head LR (searched) | $5 \times 10^{-4}$, $1 \times 10^{-3}$, $2 \times 10^{-3}$ |
| Backbone LR (searched) | $5 \times 10^{-5}$, $1 \times 10^{-4}$, $2 \times 10^{-4}$ |
| LR Schedule | CosineAnnealingLR ($T_{\max} = \text{epochs}$) |
| Weight Decay | $1 \times 10^{-4}$ |
| Batch Size | 32 |
| Epochs (searched) | 10, 12, 14 |
| Loss | CrossEntropyLoss |
| Metric | Accuracy |
| Seed | 42 |

The full hyperparameter sweep covers $3 \times 3 \times 3 = 27$ configurations over epochs $\times$ head LR $\times$ backbone LR.

### 3. Results and Analysis

#### 3.1 Hyperparameter Search — Best Configuration

The best model across all 27 runs is **resnet34_e10_head0p0005_backbone5e-05**, achieving 93.77% validation accuracy and 90.35% test accuracy at epoch 4.

| Metric | Value |
|---|---|
| Best Epoch | 4 |
| Best Val Accuracy | 93.77% |
| Test Accuracy | 90.35% |
| Test Loss | 0.3130 |

A notable observation is that the best validation accuracy occurs at epoch 4, after which validation accuracy fluctuates between 90.8% and 91.6%. The CosineAnnealing scheduler progressively reduces the learning rate toward zero over the remaining epochs, which prevents severe overfitting — the test accuracy remains competitive despite the validation accuracy plateau.

#### 3.2 Hyperparameter Leaderboard (Top 5)

| Rank | Config | Val Acc | Test Acc |
|---|---|---|---|
| 1 | e10, head_lr=$5 \times 10^{-4}$, bb_lr=$5 \times 10^{-5}$ | 93.77% | 90.35% |
| 2 | e12, head_lr=$5 \times 10^{-4}$, bb_lr=$5 \times 10^{-5}$ | 93.50% | 90.19% |
| 3 | e14, head_lr=$5 \times 10^{-4}$, bb_lr=$5 \times 10^{-5}$ | 93.22% | 91.93% |
| 4 | e10, head_lr=$1 \times 10^{-3}$, bb_lr=$1 \times 10^{-4}$ | 92.68% | 91.36% |
| 5 | e14, head_lr=$1 \times 10^{-3}$, bb_lr=$5 \times 10^{-5}$ | 92.68% | 91.31% |

The top three configurations all share the same head and backbone learning rates ($5 \times 10^{-4}$ and $5 \times 10^{-5}$) and differ only in training epochs. The rank-3 model (e14) achieves the highest test accuracy at 91.93%, suggesting that longer training with a small backbone learning rate improves generalization even when validation accuracy plateaus early.

#### 3.3 Pretrained vs. From-Scratch

| Setting | Best Val Acc | Test Acc |
|---|---|---|
| ResNet34 (ImageNet pretrained) | 93.77% | 90.49% |
| ResNet34 (random init) | 30.08% | 22.10% |

The gap is drastic: pretrained weights lift validation accuracy from ~30% to ~94%. With only ~3,300 training images spread across 37 fine-grained classes, the randomly initialized model cannot learn generalizable features in 10 epochs. The ImageNet-pretrained backbone already encodes generic visual primitives (edges, textures, part shapes), so the model only needs to adapt these to the pet domain.

**Figure 1: Pretrained vs. From-Scratch Training Curves**

![Pretrained vs Scratch](report_figures/asgn01_pretrained_vs_scratch.png)

The pretrained model reaches 85% validation accuracy after just one epoch, while the scratch model starts from near 0% accuracy and grows slowly throughout training. The pretrained validation loss decreases smoothly and monotonically, whereas the scratch validation loss stays high — a clear signature of insufficient data for the model capacity.

#### 3.4 CNN vs. Transformer

| Architecture | Best Val Acc | Test Acc |
|---|---|---|
| ResNet34 (pretrained) | 94.31% | 90.13% |
| ViT-Tiny (pretrained) | 92.14% | 90.95% |

**Figure 2: ResNet34 vs. ViT-Tiny Validation Curves**

![CNN vs Transformer](report_figures/asgn01_resnet_vs_vit.png)

Both architectures achieve comparable test accuracy (~90–91%), but their learning dynamics differ:

- **Convergence speed**: ResNet34 reaches its peak validation accuracy by epoch 4 and plateaus thereafter. ViT-Tiny improves more gradually, with validation accuracy still trending upward at epoch 10. This is consistent with the known behavior of Vision Transformers — they lack the inductive bias of convolutions (translation equivariance, locality) and require more iterations to learn spatial structures from data.
- **Parameter efficiency**: ViT-Tiny (~5.5M parameters) achieves test accuracy comparable to ResNet34 (~21M parameters) with roughly 4× fewer parameters, demonstrating the representational efficiency of self-attention when sufficient pretraining data is available.
- **Validation stability**: ViT-Tiny's validation loss curve is smoother with fewer spikes, while ResNet34 shows more epoch-to-epoch fluctuation. This may reflect the global receptive field of self-attention providing more stable gradient signals across the full image.

---

## Experiment 2: Object Detection & Tracking (ASGN02)

### 1. Dataset and Model Setup

**Dataset**: VisDrone2019-DET — UAV-captured aerial images with 10 object classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor. The data is converted to YOLO format via `prepare_visdrone.py`. Aerial imagery poses unique challenges: objects are small (often under $30 \times 30$ pixels), densely packed, and subject to motion blur and viewpoint variation.

**Detection model**: YOLOv8n (nano, ~3.2M parameters), initialized from the official `yolov8n.pt` COCO pretrained weights. YOLOv8 is a single-stage anchor-free detector with a CSPDarknet backbone, FPN+PAN neck, and a decoupled head that outputs classification scores and bounding box regression separately.

**Tracking**: ByteTrack, which uses Kalman-filter-based motion prediction and IoU-based data association. Unlike DeepSORT, ByteTrack does not use appearance features — it relies purely on motion and spatial overlap, making it faster but more sensitive to detection quality in dense scenes.

### 2. Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Input Size | $960 \times 960$ |
| Batch Size | 16 |
| Epochs | 20 |
| Workers | 8 |
| Optimizer | SGD (ultralytics default) |
| LR Schedule | Cosine (ultralytics default) |
| Patience | 10 (early stopping) |
| Loss | Box Loss + Cls Loss + DFL Loss |
| Metrics | mAP@50, mAP@50-95, Precision, Recall |
| Tracker | ByteTrack |
| Counting Line | $x = 640$ (vertical center) |

### 3. Detection Performance

| Metric | Final (Epoch 20) |
|---|---|
| mAP@50 | 0.3585 |
| mAP@50-95 | 0.2111 |
| Precision | 0.4632 |
| Recall | 0.3797 |

The relatively modest mAP values are typical for VisDrone — the dataset is widely regarded as challenging due to extremely small objects and high crowd density. The gap between mAP@50 (0.36) and mAP@50-95 (0.21) indicates that the model struggles with precise localization: at the stricter IoU thresholds of mAP@50-95, even small box misalignments on tiny objects are penalized heavily.

**Figure 4: YOLOv8n Training Curves**

![YOLOv8 Training](report_figures/asgn02_yolo_curves.png)

Training dynamics from the curves:

- Box Loss and Cls Loss both decrease steadily across all 20 epochs. The validation losses track the training losses closely without diverging, indicating that the model is not overfitting despite training on only ~6,000 aerial images.
- mAP@50 roughly doubles from ~0.18 to ~0.36 over the course of training, and mAP@50-95 grows from ~0.10 to ~0.21. Both curves are still trending upward at epoch 20, suggesting that further training with a larger model or higher input resolution could yield additional gains.
- Precision and Recall rise in tandem through epoch ~12, after which gains become marginal. The simultaneous improvement in both metrics (rather than one improving at the expense of the other) indicates a well-balanced training dynamic.

### 4. Video Tracking and Cross-Line Counting

| Statistic | Value |
|---|---|
| Video Frames | 914 |
| FPS | 30 |
| Resolution | $1280 \times 720$ |
| Unique Track IDs | 280 |
| Total Crossings | 49 |
| car crossings | 46 |
| van crossings | 2 |
| bus crossings | 1 |

The counting line ($x = 640$, vertical center) captures vehicles crossing the frame's midline. Cars dominate the crossing statistics (94% of crossings), which is consistent with both the class distribution in VisDrone and typical urban traffic composition. Vans and buses are present but far less frequent.

### 5. Occlusion and ID Duplication Analysis

#### 5.1 Segment Selection

The `analyze_occlusion.py` script scans all 914 frames, scoring each contiguous 4-frame window by target density and detection-box IoU overlap. The window with the highest density and overlap was selected for detailed analysis.

#### 5.2 Visualization

**Figure 5: Occlusion/Dense Interaction Segment**

![Occlusion Analysis](ASGN02/outputs/occlusion_analysis/occlusion_window.jpg)

The 4-frame panel shows detection boxes, class labels (car/van), track IDs, and confidence scores. The yellow vertical line at $x = 640$ marks the counting boundary.

#### 5.3 Key Trajectory Anomaly

The most prominent tracking anomaly in this window is the high-overlap coexistence of **ID 72 (car)** and **ID 492 (van)**:

| Frame | ID 72 (car) | ID 492 (van) | Center Distance (px) | Box IoU |
|---|---|---|---|---|
| 238 | conf=0.39, box=(503,418,626,468) | conf=0.60, box=(508,415,644,470) | ~11 | ~0.81 |
| 239 | conf=0.41, box=(506,417,634,468) | conf=0.57, box=(509,414,646,469) | ~7 | ~0.82 |
| 240 | conf=0.31, box=(493,417,627,469) | conf=0.40, box=(503,416,640,469) | ~11 | ~0.86 |
| 241 | conf=0.44, box=(483,417,615,467) | conf=0.37, box=(486,414,624,468) | ~6 | ~0.85 |

Across all four frames, the two detection boxes are nearly identical (mean IoU $\approx 0.83$, peak at 0.86) with center distances of only 6–11 pixels. This is a clear case of ID Duplication — two distinct track identities simultaneously tracking the same physical object.

#### 5.4 Full Trajectory Lifecycle

Tracing the complete history of both IDs reveals the evolution of this anomaly:

- **ID 72**: A stable, long-lived trajectory spanning from frame 32 through the entire video. This is the "true" track of the vehicle.
- **ID 492**: First appears at frame 218, coexists with ID 72 through frame 243 (with intermittent gaps at frames 219–221, 223–225, 228–233), then permanently disappears. Total visible duration: only 14 non-consecutive frames.

Critically, the class label oscillates for both IDs across frames:

- ID 72 fluctuates between `car` and `van` during frames 210–218.
- ID 492 alternates: frame 218 (`car`) → 222 (`van`) → 226 (`car`) → 234–242 (`van`) → 243 (`car`).

This class instability — switching between `car` and `van` for the same physical object — is the root cause of the duplication. At the distance and resolution of drone footage, the visual distinction between cars and vans blurs, and the detector's class confidence vacillates near the decision boundary.

#### 5.5 Failure Analysis

The observed anomaly results from a specific interaction between the detector and the tracker:

**(1) Detector side — Class-specific NMS limitation**

YOLOv8 applies class-specific Non-Maximum Suppression: two detection boxes are only compared for suppression if they share the same predicted class and their IoU exceeds the NMS threshold (here, 0.45). If two highly overlapping boxes are predicted as *different* classes, both survive NMS and are passed to the tracker.

In frame 238, the detector produces two boxes for the same vehicle: one predicted as `car` (conf=0.39), the other as `van` (conf=0.60). Their IoU $\approx 0.81 \gg 0.45$, but because classes differ, neither box is suppressed. Both detections enter ByteTrack's association stage.

**(2) Tracker side — ByteTrack's three-stage association**

ByteTrack operates in three sequential matching stages:

1. **First association**: Kalman filter predicts existing track positions. High-confidence detections (score $\geq 0.5$) are matched to existing tracks via IoU-based Hungarian matching.
2. **Second association**: Unmatched tracks attempt to pair with low-confidence detections (score $< 0.5$) for recovery from brief occlusions.
3. **Third association**: Remaining unmatched high-confidence detections initialize new track hypotheses.

The birth and maintenance of ID 492 follows this mechanism:

- Frame 218: ID 72 already exists stably. The detector outputs an additional `car` detection (conf=0.33, LOW box). In the first association, this detection cannot match ID 72 (different class, and ByteTrack's IoU matching penalizes class-agnostic spatial overlap). In the second association, the low-confidence box may match a tentative trajectory, or in the third association it initializes ID 492 as a new track.
- Frames 222–243: ID 492 intermittently receives matching detections. Its Kalman filter propagates the state through unmatched frames, keeping the track alive.
- After frame 243: The detector stops producing class-ambiguous detections for this vehicle. ID 492, now unmatched for consecutive frames, is terminated by ByteTrack's track management (default `track_buffer` = 30 frames; the exact deletion condition depends on whether the track had been confirmed).

**(3) Why this is ID Duplication, not ID Switch**

A classic ID Switch has a specific temporal signature: Track A disappears (due to occlusion), then Track B appears at the same location. The two tracks are *sequential*, not simultaneous.

Here, ID 72 and ID 492 are **spatiotemporally concurrent** — both track the same object in the same frames. This is why `analyze_occlusion.py`'s jump detection (which searches for disappearance-followed-by-appearance patterns) triggered no events. The anomaly is a tracker-level duplication caused by detector-level class confusion, not a failure of occlusion recovery.

**(4) Connection to course theory**

This case illustrates several principles from the multi-object tracking curriculum:

- **Motion model**: ByteTrack's Kalman filter assumes constant velocity. When two tracks have nearly identical center positions (6–11 px apart), their predicted positions are nearly identical, so the IoU-based association cannot disambiguate them.
- **Data association**: ByteTrack uses only IoU for matching, without appearance features (unlike DeepSORT). This makes the tracker fully dependent on detection quality — if the detector produces a duplicate, the tracker has no mechanism to recognize it as such.
- **Track management**: ByteTrack's birth/death logic is count-based (consecutive matches required for confirmation; consecutive misses trigger deletion). ID 492's intermittent detections place it in a precarious state — it may never accumulate enough consecutive matches to be confirmed, or it may be confirmed only to be rapidly deleted when detections cease.

#### 5.6 Summary

This segment demonstrates that detection quality is the upper bound of tracking quality. A detector-side class confusion (car vs. van) bypasses class-specific NMS, producing duplicate boxes that ByteTrack faithfully tracks as two separate identities. The resulting ID Duplication persists for ~26 frames before the tracker's deletion logic naturally eliminates the weaker track.

---

## Experiment 3: Semantic Segmentation (ASGN03)

### 1. Dataset and Model Setup

**Dataset**: Oxford-IIIT Pet Dataset with trimap annotations. Labels $\{1, 2, 3\}$ are mapped to class indices $\{0, 1, 2\}$, corresponding to background, boundary, and foreground (pet). Training uses all images from `trainval.txt` (~3,680), and evaluation uses `test.txt` (~3,671). All images are resized to $256 \times 256$.

**Data augmentation**: Random horizontal and vertical flips, each applied with 50% probability.

**Model**: A handwritten U-Net with symmetric encoder-decoder architecture:

```
Encoder: DoubleConv(3→32) → DownBlock(32→64) → DownBlock(64→128)
       → DownBlock(128→256) → Bottleneck(256→512)

Decoder: UpBlock(512, 256→256) → UpBlock(256, 128→128)
       → UpBlock(128, 64→64) → UpBlock(64, 32→32) → Conv2d(32→3)
```

Each `DoubleConv` consists of two $3 \times 3$ convolutions with BatchNorm and ReLU. `DownBlock` applies $2 \times 2$ MaxPooling followed by `DoubleConv`. `UpBlock` uses a $2 \times 2$ transposed convolution, concatenates the skip connection from the corresponding encoder layer, and applies `DoubleConv`. The model is trained **from scratch** (no pretrained encoder) with `base_channels=32`, totaling ~1.9M parameters.

### 2. Training Configuration

| Parameter | Value |
|---|---|
| Model | U-Net (base_channels=32) |
| Initialization | Random (from scratch) |
| Input Size | $256 \times 256$ |
| Batch Size | 16 |
| Epochs | 30 |
| Optimizer | Adam ($lr = 1 \times 10^{-3}$) |
| Weight Decay | 0 |
| Workers | 4 |
| Loss Functions | CE, Dice, CE + Dice (compared) |
| Metrics | mIoU, Pixel Accuracy |
| Seed | 42 |

### 3. Loss Function Comparison

Three loss functions are evaluated:

- **Cross-Entropy (CE)**: Optimizes per-pixel classification accuracy. Treats each pixel independently, which can underweight small foreground regions in class-imbalanced segmentation tasks.
- **Dice Loss**: Directly optimizes the Dice coefficient (F1-score over pixels), which measures region overlap. It is inherently robust to class imbalance because it normalizes by region size.
- **CE + Dice (Combo)**: A weighted sum of both losses, aiming to combine CE's per-pixel supervision with Dice's region-level overlap optimization.

#### 3.1 Quantitative Results

| Loss | Best Epoch | Best Val mIoU | Best Val Pixel Acc |
|---|---|---|---|
| Cross-Entropy (CE) | 30 | 0.7383 | 89.85% |
| Dice Loss | 29 | 0.7485 | 89.85% |
| **CE + Dice (Combo)** | **30** | **0.7602** | **89.99%** |

The Combo loss achieves the highest mIoU (76.02%), outperforming pure CE by 2.2 percentage points and pure Dice by 1.2 percentage points. Pixel accuracy is nearly identical across all three losses (~89.85–89.99%), which suggests that the additional gains from Dice and Combo losses come primarily from better boundary and small-region segmentation rather than from overall pixel-level correctness.

The advantage of combining CE and Dice lies in their complementary optimization objectives:

- CE provides dense per-pixel gradients that ensure stable convergence across all spatial positions, including easy-to-classify background regions.
- Dice directly maximizes region overlap, which penalizes false positives and false negatives in the foreground more heavily — particularly important for the pet boundary class (class 1), which occupies a thin strip of pixels and is underrepresented relative to background.
- Together, CE prevents Dice from converging to degenerate solutions (e.g., all-background predictions that trivially achieve low Dice loss on background but zero Dice on foreground), while Dice prevents CE from ignoring small but semantically important regions.

#### 3.2 Training Curves

**Figure 6: Validation Metrics Across Loss Functions**

![Loss Comparison](report_figures/asgn03_loss_comparison.png)

Several patterns emerge from the validation curves:

- **Dice Loss converges faster early**: At epoch 1, Dice achieves mIoU $\approx 0.53$ vs. CE's $\approx 0.44$. The Dice objective directly aligns with the mIoU metric, so improvements in the loss translate immediately to improvements in the evaluation metric.
- **CE + Dice overtakes both**: The Combo loss matches or exceeds both individual losses at nearly every epoch, and its final mIoU (0.7602) is the highest. The combination appears to provide a regularization effect — the validation mIoU curve is smoother than pure Dice and higher than pure CE.
- **Validation loss trajectories**: Pure Dice's validation loss is volatile with large epoch-to-epch fluctuations, reflecting the instability of optimizing the Dice coefficient directly via gradient descent. CE's validation loss is monotonic and smooth. The Combo loss inherits CE's stability while achieving Dice's higher final mIoU.

**Figure 7: Training vs. Validation per Loss Function**

![Train vs Val](report_figures/asgn03_train_val_per_loss.png)

Key observations from the train/val breakdown:

- **No clear overfitting**: In all three configurations, training mIoU continues to rise through epoch 30, and the train/val gap remains small. This suggests that 30 epochs may not be sufficient for full convergence — the U-Net trained from scratch with only ~3,680 images benefits from extended training.
- **CE has the smallest generalization gap**: Training mIoU (0.754) vs. validation mIoU (0.738) — a difference of only 0.016, indicating excellent generalization. CE's per-pixel supervision leaves less room for the model to overfit to training-set-specific spatial patterns.
- **Dice has the largest train/val gap at the end**: Training mIoU (0.783) vs. validation mIoU (0.748) — a gap of 0.035. While Dice achieves higher training mIoU, the wider generalization gap suggests that optimizing the Dice coefficient on the training set can find solutions that are slightly overfit to training-set object boundaries.
- **Combo strikes a balance**: Training mIoU (0.778) vs. validation mIoU (0.760) — gap of 0.018, bridging the stability of CE and the higher absolute performance of Dice.

# Computer Vision — HW2

This project covers three core computer vision tasks:

| Experiment | Task | Model | Dataset |
|---|---|---|---|
| **ASGN01** | Image Classification | ResNet34 / ViT-Tiny | Oxford-IIIT Pet (37 classes) |
| **ASGN02** | Object Detection & Tracking | YOLOv8n + ByteTrack | VisDrone2019-DET (10 classes) |
| **ASGN03** | Semantic Segmentation | U-Net (from scratch) | Oxford-IIIT Pet (trimap, 3 classes) |

---

## 1. Environment Setup

```bash
# ASGN01: classification
pip install -r ASGN01/requirements.txt

# ASGN02: detection & tracking
pip install -r ASGN02/requirements.txt

# ASGN03: segmentation
pip install -r ASGN03/requirements.txt
```

---

## 2. ASGN01 — Image Classification

### 2.1 Dataset

Download the Oxford-IIIT Pet Dataset and place it under `ASGN01/dataset/`:

```text
ASGN01/dataset/
├── annotations.tar.gz
└── images.tar.gz
```

The training script automatically extracts both archives into `dataset/images/` and `dataset/annotations/` on first run.

### 2.2 Train a single model

```bash
cd ASGN01

# ResNet34 (ImageNet pretrained, recommended baseline)
python train.py --backbone resnet34 --epochs 10 --batch-size 32 --device cuda

# ResNet34 from scratch (no pretrained weights)
python train.py --backbone resnet34 --pretrained False --epochs 10 --batch-size 32 --device cuda

# ViT-Tiny (pretrained)
python train.py --backbone vit_tiny --pretrained True --epochs 10 --batch-size 32 --device cuda

# CPU fallback
python train.py --backbone resnet18 --epochs 10 --batch-size 16 --device cpu --num-workers 0
```

**Key arguments for `train.py`:**

| Argument | Default | Description |
|---|---|---|
| `--backbone` | `resnet18` | `resnet18`, `resnet34`, or `vit_tiny` |
| `--pretrained` | `True` | Load ImageNet pretrained weights |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `32` | Batch size |
| `--head-lr` | `1e-3` | Learning rate for classifier head |
| `--backbone-lr` | `1e-4` | Learning rate for backbone |
| `--device` | auto | `cuda`, `cpu`, or `cuda:0` |
| `--num-workers` | `2` | DataLoader workers |
| `--image-size` | `224` | Input image size |

### 2.3 Hyperparameter sweep (grid search)

```bash
cd ASGN01

# Full sweep over epochs × head_lr × backbone_lr (27 experiments)
python run.py --device cuda

# Custom search space
python run.py \
    --device cuda \
    --epochs-grid 10 12 14 \
    --head-lr-grid 5e-4 1e-3 2e-3 \
    --backbone-lr-grid 5e-5 1e-4 2e-4

# Compare architectures side-by-side
python run.py --device cuda --backbone resnet34 vit_tiny

# Compare pretrained vs scratch
python run.py --device cuda --pretrained True False --output-root outputs/pretrained_comparison

# Dry-run to preview experiments without training
python run.py --dry-run --max-runs 3
```

**Key arguments for `run.py`:**

| Argument | Default | Description |
|---|---|---|
| `--backbone` | `resnet34` | One or more backbones to sweep |
| `--pretrained` | `True` | One or more bool values |
| `--epochs-grid` | `10 12 14` | Epoch values to sweep |
| `--head-lr-grid` | `5e-4 1e-3 2e-3` | Head LR values to sweep |
| `--backbone-lr-grid` | `5e-5 1e-4 2e-4` | Backbone LR values to sweep |
| `--output-root` | `outputs/hparam_sweep` | Output directory |
| `--dry-run` | `False` | Print planned runs without executing |

### 2.4 Outputs

Training writes into `outputs/`:

- `best_model.pt` — model checkpoint with best validation accuracy
- `metrics.json` — per-epoch training/val loss, accuracy, and final test metrics

The sweep script additionally outputs:

- `results.csv` — one-row-per-experiment summary sorted by validation accuracy
- `summary.json` — aggregated analysis grouped by hyperparameter

---

## 3. ASGN02 — Object Detection & Tracking

### 3.1 Dataset

Place the VisDrone2019-DET archive under `ASGN02/`:

```text
ASGN02/
├── archive.zip          # VisDrone2019-DET dataset
├── test.mp4             # Test video for tracking
└── ...
```

### 3.2 Prepare dataset (convert to YOLO format)

```bash
cd ASGN02

python prepare_visdrone.py \
    --archive archive.zip \
    --output-dir data/visdrone_yolo \
    --force
```

This generates:

```text
data/visdrone_yolo/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── data.yaml
└── dataset_summary.json
```

The 10 VisDrone classes are: `pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor`.

### 3.3 Train YOLOv8n

```bash
cd ASGN02

python train_yolo.py \
    --data data/visdrone_yolo/data.yaml \
    --model yolov8n.pt \
    --epochs 20 \
    --imgsz 960 \
    --batch 16 \
    --device 0
```

**Key arguments for `train_yolo.py`:**

| Argument | Default | Description |
|---|---|---|
| `--data` | `data/visdrone_yolo/data.yaml` | Dataset config file |
| `--model` | `yolov8n.pt` | Pretrained weights (nano by default) |
| `--epochs` | `20` | Training epochs |
| `--imgsz` | `960` | Input image size |
| `--batch` | `16` | Batch size |
| `--device` | auto | `0` for GPU, `cpu` for CPU |
| `--workers` | `8` | DataLoader workers |
| `--patience` | `10` | Early stopping patience |

Outputs:

- `runs/detect/visdrone_yolov8n/weights/best.pt` — best checkpoint
- `runs/detect/visdrone_yolov8n/weights/last.pt` — last epoch checkpoint
- `runs/detect/visdrone_yolov8n/train_args.json` — training config summary
- `runs/detect/visdrone_yolov8n/results.csv` — per-epoch metrics

### 3.4 Video Tracking & Cross-Line Counting

```bash
cd ASGN02

python track_count.py \
    --model runs/detect/visdrone_yolov8n/weights/best.pt \
    --source test.mp4 \
    --output-video outputs/test_tracked.mp4 \
    --output-csv outputs/test_tracks.csv \
    --output-summary outputs/test_tracking_summary.json
```

A vertical counting line is drawn at the horizontal center of the frame ($x = \text{width} / 2$) by default. To customize:

```bash
# Specify line endpoints in absolute pixels
python track_count.py \
    --model runs/detect/visdrone_yolov8n/weights/best.pt \
    --source test.mp4 \
    --line-points 640 60 640 660
```

**Key arguments for `track_count.py`:**

| Argument | Default | Description |
|---|---|---|
| `--model` | *(required)* | Path to trained YOLO weights |
| `--source` | `test.mp4` | Input video |
| `--tracker` | `bytetrack.yaml` | Tracker config (ultralytics built-in) |
| `--conf` | `0.25` | Detection confidence threshold |
| `--iou` | `0.45` | NMS IoU threshold |
| `--line-points` | auto (center) | Counting line as `x1 y1 x2 y2` |
| `--device` | `cpu` | `cuda` or `cpu` |

Outputs:

- `outputs/test_tracked.mp4` — annotated video with boxes, IDs, and crossing count
- `outputs/test_tracks.csv` — per-frame tracking log (frame, track_id, class, confidence, bbox, etc.)
- `outputs/test_tracking_summary.json` — total frames, unique IDs, crossing counts by class

---

## 4. ASGN03 — Semantic Segmentation

### 4.1 Dataset

The same Oxford-IIIT Pet dataset is reused, but with trimap annotations for segmentation. Place it under `ASGN03/dataset/`:

```text
ASGN03/dataset/
├── images/              # .jpg images
└── annotations/
    ├── trainval.txt
    ├── test.txt
    └── trimaps/         # .png trimap labels (values: 1=bg, 2=boundary, 3=foreground)
```

Trimap values `{1, 2, 3}` are automatically remapped to class indices `{0, 1, 2}` during loading.

### 4.2 Train one loss configuration

```bash
cd ASGN03

# Cross-Entropy only
python train.py --loss ce --epochs 30 --batch-size 16 --image-size 256

# Dice Loss only
python train.py --loss dice --epochs 30 --batch-size 16 --image-size 256

# Combo (CE + Dice), recommended
python train.py --loss combo --epochs 30 --batch-size 16 --image-size 256
```

### 4.3 Compare all three loss functions

```bash
cd ASGN03

python train.py --compare-all --epochs 30 --batch-size 16 --image-size 256
```

This trains the U-Net from scratch three times (once per loss) and writes a comparison summary.

**Key arguments for `train.py`:**

| Argument | Default | Description |
|---|---|---|
| `--loss` | `ce` | `ce`, `dice`, or `combo` |
| `--epochs` | `20` | Training epochs |
| `--batch-size` | `16` | Batch size |
| `--image-size` | `256` | Input image size (resize square) |
| `--lr` | `1e-3` | Adam learning rate |
| `--base-channels` | `32` | U-Net base channel count (~1.9M params) |
| `--device` | auto | `cuda` or `cpu` |
| `--seed` | `42` | Random seed |
| `--compare-all` | `False` | Run ce, dice, and combo sequentially |
| `--save-every` | `5` | Save checkpoint every N epochs |

### 4.4 Outputs

Per-loss outputs:

```text
outputs/
├── ce/
│   ├── metrics.json        # per-epoch train/val loss, mIoU, pixel_acc
│   ├── best_model.pt       # best validation mIoU checkpoint
│   └── checkpoint_*.pt     # periodic saves
├── dice/
│   └── ...
├── combo/
│   └── ...
└── comparison_summary.json  # best mIoU for each loss config
```


# IDL Project MiCS Semester 2 2026

### Datasets

**FLAME Dataset** — [Aerial Imagery Pile Burn Detection Using Drones & UAVs](https://ieee-dataport.org/open-access/flame-dataset-aerial-imagery-pile-burn-detection-using-drones-uavs)  

**Next Day Wildfire Spread** — [Kaggle](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread)  


### Pipeline

```
1. pretrain_flame.py   →  FLAME binary classifier (fire / no-fire)
                           ResNet18 backbone learns visual fire features
                           Saved: checkpoints/flame_pretrained.pth

2. train_wildfire.py   →  Spread predictor fine-tuned on TFRecord data
                           Differential LR: backbone at lr/10, head at lr
                           Weight decay (L2 regularisation) on all parameters
                           Input: PrevFireMask only (1 channel, 224×224)
                           Output: (dx, dy) spread vector in 64×64 pixel units
                           Saved: checkpoints/wildfire_spread.pth

3. eval_wildfire.py    →  Quantitative evaluation on held-out test TFRecords
                           Reports: MSE, mean L2 error, MAE angle, dir. accuracy
                           Compares model against random and predict-mean baselines

4. demo_uav.py         →  Qualitative demo on any UAV video or FLAME frames
                           Overlays predicted spread arrow on original footage
```

## Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv idlvenv
.\idlvenv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

For GPU support (CUDA 12.8):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. Place datasets in the expected folders

**FLAME dataset:**
- `data/Training/Training/` — fire/no-fire subfolders
- `data/Test/Test/`
- `data/Masks/Masks/` — binary PNG masks

**Next Day Wildfire Spread TFRecords:**
- `archive/next_day_wildfire_spread_train_*.tfrecord`
- `archive/next_day_wildfire_spread_eval_*.tfrecord`
- `archive/next_day_wildfire_spread_test_*.tfrecord`

---

## How to Use

### Step 1 — Pre-train on FLAME

```powershell
python src/pretrain_flame.py --epochs 20 --batch-size 32
```

Trains a ResNet18 binary fire classifier on FLAME RGB frames. Saves the best
checkpoint (by val accuracy) to `checkpoints/flame_pretrained.pth`.

### Step 2 — Fine-tune on wildfire spread data

```powershell
python src/train_wildfire.py --epochs 20 --batch-size 32
```

Options:
- `--lr` — learning rate for the head (backbone uses lr/10, default: 1e-4)
- `--weight-decay` — L2 regularisation strength (default: 1e-4)
- `--subset-size` — train on a fixed number of samples for quick experiments
- `--flame-checkpoint` — path to a custom FLAME checkpoint

Saves the best checkpoint (by val loss) to `checkpoints/wildfire_spread.pth`.

### Step 3 — Evaluate

```powershell
python src/eval_wildfire.py
```

Options:
- `--angle-threshold` — directional accuracy threshold in degrees (default: 15)
- `--split` — TFRecord split to evaluate on (`test` or `eval`, default: test)
- `--max-visuals` — number of visualisation images to save (default: 50)

Uses the held-out test TFRecords. Saves per-sample CSV to `eval_results/` and
visualisation images to `eval_vis_wildfire/`.

### Step 4 — Demo on UAV video

**FLAME training frames (with ground-truth masks):**

```powershell
python src/demo_uav.py --show
```

**Any MP4 fire video — GradCAM fire detection (recommended):**

```powershell
python src/demo_uav.py --frames-dir path/to/fire.mp4 --use-gradcam --show
```

**Any MP4 fire video — HSV colour thresholding (faster, no second model):**

```powershell
python src/demo_uav.py --frames-dir path/to/fire.mp4 --use-hsv --show
```

> Passing a video file without `--use-gradcam` or `--use-hsv` will
> auto-enable GradCAM if `flame_pretrained.pth` exists, otherwise fall back
> to HSV.

Options:
- `--show` — display a live window (press **q** to quit early)
- `--use-gradcam` — fire detection via GradCAM saliency (best for smoky video)
- `--use-hsv` — fire detection via HSV colour thresholding (fast)
- `--sensitivity` — HSV sensitivity: `low`, `medium`, `high` (default: medium)
- `--fps` — playback speed (default: 6)
- `--arrow-scale` — scale factor for the predicted spread arrow (default: 5.0)
- `--output-dir` — where to save frames and video (default: `demo_output/`)

Output: `demo_output/demo.mp4` + individual PNG frames.

---

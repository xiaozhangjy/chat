# Reproduction Guide and Repository Analysis

## 1) Repository analysis

### What this project is
- **Task**: binary semantic segmentation of rice leaf disease regions (`background`, `target`).
- **Framework**: customized MMSegmentation/SegFormer codebase in `AISOA-SSformer/code`.
- **Current dataset format**: Pascal VOC-style directory (`JPEGImages`, `SegmentationClass`, split txt files).
- **Current model family**: SegFormer-like encoder-decoder with custom modules in:
  - `AISOA-SSformer/code/mmseg/models/backbones/mix_transformer.py`
  - `AISOA-SSformer/code/mmseg/models/decode_heads/segformer_head.py`
- **Dataset class used**: `PascalVOCDataset` in `AISOA-SSformer/code/mmseg/datasets/voc.py`.
  - Classes are currently set to `('background', 'target')`.

### Code structure and entry points
- `/AISOA-SSformer/code/tools/train.py`: single-GPU training entry.
- `/AISOA-SSformer/code/tools/test.py`: evaluation entry.
- `/AISOA-SSformer/code/demo/image_demo.py`: single-image inference/visualization.
- `/AISOA-SSformer/code/tools/dist_train.sh`: distributed training launcher.
- `/AISOA-SSformer/code/tools/dist_test.sh`: distributed evaluation launcher.
- `/AISOA-SSformer/code/local_configs/rice/segformer.b0.512x512.rice.40k.py`: added rice baseline config.

### Environment requirements (from repo)
From `AISOA-SSformer/code/README.md`, `docs/get_started.md`, and imports:
- Python: 3.7/3.8 recommended (docs mention Python 3.6+).
- PyTorch: 1.6+ (repo README example uses 1.7.1 + CUDA 10.1).
- CUDA: 10.1 in the provided examples (other compatible combinations possible).
- MMCV/MMCV-Full: required (`import mmcv` in train/test scripts).
- Other key runtime deps: `numpy`, `matplotlib`, `terminaltables`, `timm==0.3.2`, `opencv-python`.

Repository dependency files:
- `AISOA-SSformer/code/requirements.txt`
- `AISOA-SSformer/code/requirements/runtime.txt`
- `AISOA-SSformer/code/requirements/optional.txt`
- `AISOA-SSformer/code/requirements/tests.txt`
- Added root-level `requirements.txt` for quick setup.

### Data layout and label format
Expected by config (`rice_voc12.py`):

```text
RICE/
└── VOC2012/
    ├── JPEGImages/
    │   ├── xxx.jpg
    │   └── ...
    ├── SegmentationClass/
    │   ├── xxx.png
    │   └── ...
    └── ImageSets/
        └── Segmentation/
            ├── train.txt
            ├── val.txt
            └── (optional) trainval.txt/test.txt
```

Rules:
- Each split line is an **ID stem** (e.g., `BROWNSPOT1_001`), optionally with whitespace.
- Image and mask must share the same stem: `xxx.jpg` ↔ `xxx.png`.
- Mask suffix must be `.png`.

### Missing/non-versioned items to prepare before full reproduction
- Pretrained encoder checkpoint expected by config: `AISOA-SSformer/code/pretrained/mit_b0.pth` (not in repo).
- Trained model checkpoints for evaluation/inference (not in repo).
- No `environment.yml` is provided.
- Data acquisition script is not included; dataset is expected to be prepared manually in VOC structure.

---

## 2) Step-by-step reproduction

> All commands below use absolute paths under this repository clone.

### A. Environment setup (conda)

```bash
cd /home/runner/work/chat/chat
conda create -n rice-seg python=3.8 -y
conda activate rice-seg
```

Install PyTorch/CUDA according to your machine (example for CUDA 10.1):

```bash
conda install pytorch=1.7.1 torchvision=0.8.2 cudatoolkit=10.1 -c pytorch -y
```

Install project dependencies:

```bash
pip install -r /home/runner/work/chat/chat/requirements.txt
pip install mmcv-full==1.2.7 -f https://download.openmmlab.com/mmcv/dist/index.html
pip install -e /home/runner/work/chat/chat/AISOA-SSformer/code
```

### B. Environment setup (venv alternative)

```bash
cd /home/runner/work/chat/chat
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r /home/runner/work/chat/chat/requirements.txt
pip install mmcv-full==1.2.7 -f https://download.openmmlab.com/mmcv/dist/index.html
pip install -e /home/runner/work/chat/chat/AISOA-SSformer/code
```

### C. Prepare dataset

If your dataset already exists in `RICE/VOC2012`, create a symlink so config default path works:

```bash
mkdir -p /home/runner/work/chat/chat/AISOA-SSformer/code/data/VOCdevkit
ln -s /home/runner/work/chat/chat/RICE/VOC2012 /home/runner/work/chat/chat/AISOA-SSformer/code/data/VOCdevkit/VOC2012
```

Or set dataset root explicitly with env var (supported by the new rice dataset config):

```bash
export RICE_DATA_ROOT=/home/runner/work/chat/chat/RICE/VOC2012
```

Run sanity check:

```bash
python /home/runner/work/chat/chat/scripts/dataset_sanity_check.py \
  --data-root /home/runner/work/chat/chat/RICE/VOC2012 \
  --check-size 50
```

Expected: `[OK] Dataset sanity check passed`.

### D. Training

Single GPU:

```bash
cd /home/runner/work/chat/chat/AISOA-SSformer/code
python tools/train.py local_configs/rice/segformer.b0.512x512.rice.40k.py \
  --work-dir /home/runner/work/chat/chat/AISOA-SSformer/code/work_dirs/rice_b0_40k
```

Multi-GPU:

```bash
cd /home/runner/work/chat/chat/AISOA-SSformer/code
bash tools/dist_train.sh local_configs/rice/segformer.b0.512x512.rice.40k.py 2
```

### E. Evaluation

```bash
cd /home/runner/work/chat/chat/AISOA-SSformer/code
python tools/test.py \
  local_configs/rice/segformer.b0.512x512.rice.40k.py \
  /path/to/your_checkpoint.pth \
  --eval mIoU
```

### F. Inference (single image)

```bash
cd /home/runner/work/chat/chat/AISOA-SSformer/code
python demo/image_demo.py \
  /home/runner/work/chat/chat/RICE/VOC2012/JPEGImages/<your_image>.jpg \
  local_configs/rice/segformer.b0.512x512.rice.40k.py \
  /path/to/your_checkpoint.pth \
  --device cuda:0
```

### G. Expected outputs and verification

- Training logs/checkpoints: `AISOA-SSformer/code/work_dirs/...`
- Evaluation prints class-wise and summary metrics including mIoU.
- Inference visualization image is displayed/saved according to demo arguments.
- Basic checks:
  1. training starts and loads dataset without missing file errors;
  2. validation runs and reports mIoU;
  3. inference returns a segmentation map without runtime exceptions.

### H. Troubleshooting

- `ModuleNotFoundError: mmcv`: install matching `mmcv-full` for your torch/cuda combo.
- Dataset file not found: ensure `RICE_DATA_ROOT` or symlink path points to `VOC2012` root.
- `split` issues: remove trailing spaces or regenerate split lists; sanity script handles whitespace trimming.
- CUDA OOM: lower `samples_per_gpu` in config or image scale/crop size.
- Missing pretrained backbone: place `mit_b0.pth` under `AISOA-SSformer/code/pretrained/`.

---

## 3) Baselines and paper-ready extension plan

### Reasonable baselines for this repository
1. **U-Net baseline**
   - Use existing U-Net compatible heads in `local_configs/_base_/models/*unet*.py` with rice VOC dataset config.
2. **DeepLabV3+ baseline**
   - Use `configs/deeplabv3plus/*` pattern with `num_classes=2` and rice VOC data config.
3. **SegFormer-B0 baseline** (already added config)
   - `local_configs/rice/segformer.b0.512x512.rice.40k.py`.

### Publishable improvement direction (example)
A practical extension in this codebase:
- **Lightweight transformer + attention fusion + lesion-aware training losses**
  - backbone: B0/B1-level encoder for efficiency,
  - decoder: keep/customize current attention fusion block,
  - losses: CE + Dice (or CE + Focal) for imbalance,
  - augmentation: stronger color jitter, blur/noise, random scale,
  - optional semi-supervised pseudo-labeling for unlabeled leaves.

Suggested ablations:
1. Baseline SegFormer-B0 (CE only)
2. + Dice/Focal composite loss
3. + Multi-scale training/inference
4. + Attention fusion module
5. + Strong augmentation
6. Full model (all enabled)

Evaluation metrics:
- mIoU, mDice, pixel accuracy (aAcc)
- per-class IoU (background/target)
- optional boundary F1 for lesion contours
- efficiency: FPS, params, FLOPs

Use `/home/runner/work/chat/chat/EXPERIMENTS.md` as experiment log template.

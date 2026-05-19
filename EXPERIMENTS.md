# Experiment Plan and Reporting Template

## 0. Goal
- Task: rice leaf disease binary segmentation.
- Dataset: VOC-style (`RICE/VOC2012`).
- Main metric: mIoU.

## 1. Environment
- Commit hash:
- Python / PyTorch / CUDA / MMCV:
- GPU model / VRAM:
- Batch size / workers:

## 2. Dataset
- Data root:
- Train/Val split sizes:
- Class definition:
- Sanity-check output:

## 3. Baselines

| Exp ID | Model | Config | Input Size | Iter/Epoch | Loss | Seed | mIoU | mDice | aAcc | Params | FLOPs | Notes |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| B1 | U-Net | `...` | 512x512 | 40k | CE | 42 |  |  |  |  |  |  |
| B2 | DeepLabV3+ | `...` | 512x512 | 40k | CE | 42 |  |  |  |  |  |  |
| B3 | SegFormer-B0 | `local_configs/rice/segformer.b0.512x512.rice.40k.py` | 512x512 | 40k | CE | 42 |  |  |  |  |  |  |

## 4. Ablation Study

| Exp ID | Base | Change | Details | Seed(s) | mIoU | ΔmIoU | mDice | aAcc | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|
| A1 | B3 | +Loss | CE + Dice | 42 |  |  |  |  |  |
| A2 | B3 | +Aug | stronger augmentation | 42 |  |  |  |  |  |
| A3 | B3 | +Module | attention/multi-scale fusion | 42 |  |  |  |  |  |
| A4 | B3 | +All | full method | 42, 43, 44 |  |  |  |  |  |

## 5. Hyperparameters
- Optimizer:
- LR schedule:
- Weight decay:
- Warmup:
- Crop size / scale range:
- Train-time augmentations:

## 6. Multi-seed Report

| Model | Seed 42 | Seed 43 | Seed 44 | Mean mIoU | Std mIoU |
|---|---:|---:|---:|---:|---:|
| Baseline |  |  |  |  |  |
| Proposed |  |  |  |  |  |

## 7. Qualitative Results
- Save representative segmentation overlays.
- Include failure cases and likely causes.

## 8. Reproducibility Checklist
- [ ] Config path recorded
- [ ] Exact checkpoint path recorded
- [ ] Exact command lines recorded
- [ ] Seeds fixed and logged
- [ ] Dataset sanity check attached
- [ ] Environment versions exported

## 9. Final Table for Paper Draft

| Method | Backbone | Extra Modules | Loss | mIoU | mDice | aAcc | Params | FLOPs | FPS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline-1 |  |  |  |  |  |  |  |  |  |
| Baseline-2 |  |  |  |  |  |  |  |  |  |
| Proposed |  |  |  |  |  |  |  |  |  |

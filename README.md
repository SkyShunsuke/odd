# Diffusion Models are Secretly One-step Anomaly Detectors

## Overview
Code for reproducing One-step Diffusion anomaly Detector (ODD). We uncover that reconstruction-based anomaly detection with a well-trained diffusion model surprisingly achieves the best accuracy with a **single** denoising step — additional steps increase anomaly leakage in its reconstruction, thereby reducing detection performance.

![Teaser image](assets/teaser.png)

## Setup

```bash
pip install -r requirements.txt
mkdir -p logs          # required before any run (logging opens logs/app_rank*.log)
bash scripts/download_mvtec.sh   # MVTec AD -> data/mvtec_ad
```

Everything runs through `torchrun` (even single-GPU) and **must be launched from
the repo root**.

Supported datasets: `mvtec_ad`, `visa`, `mpdd` (and `*_all` multi-class
variants). Place VisA / MPDD under `data/visa`, `data/mpdd` manually.

## 1. Train unsupervised DiT.
Multi-class MVTec AD:
```bash
bash scripts/train.sh    # configs/train/mvtec_dit_fm.yaml, 8 GPUs by default
```
The results are saved in `logs/mvtec_dit_fm/`. 

## 2. Reconstruction-steps sweep

```bash
bash scripts/eval.sh     # configs/eval/mvtec_dit_fm_steps.yaml
```

This script sweeps `logging.eval.ablation_steps = [1, 2, 4, 8, 20, 40, 80, 200]`
and writes `eval_results_<K>.csv` (per-category image/pixel metrics) into
`logs/mvtec_dit_fm/results/`. The summary metric **mAD** is the mean of the seven
AD metrics. You can skip the expensive pixel
metrics (PRO/AU-PRO) by setting`--img_metric_only`. 


## Repository structure

```
main.py                     # entry point (--task train | eval)
configs/
  train/mvtec_dit_fm.yaml   # training config
  eval/mvtec_dit_fm_steps.yaml  # K-step sweep eval config
scripts/                    # torchrun launchers + MVTec AD download
src/
  vfad/                     # train / eval drivers, reconstruction eval, visualization
  models/                   # DiT velocity-field network
  backbones/                # frozen EfficientNet-B4 feature extractor
  datasets/                 # MVTec AD / VisA / MPDD loaders
  flow_matching/            # CondOT flow matching (velocity_model.py) + Meta library core
  utils/                    # logging, distributed, optimizer, ADEval metrics
```

## Acknowledgements / third-party code
We appreciate the authors of the following third-party code:
- `src/flow_matching/` (except `velocity_model.py`) is adapted from Meta's
  [flow_matching](https://github.com/facebookresearch/flow_matching) library.
- `src/utils/adeval/` is a vendored copy of
  [ADEval](https://pypi.org/project/adeval/) (fast AUROC/AUPR/AUPRO).

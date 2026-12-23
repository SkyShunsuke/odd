<h1 align="center">
    Diffusion Models are Secretly One-step <br>Anomaly Detectors
</h1>

<p align="center">
  <strong>ICLR 2027</strong> ·
  <a href="https://openreview.net/forum?id=KA5Msh8ETw">OpenReview</a>
</p>

<p align="center">
  <strong>
    Shunsuke Sakai, Shumpei Takezaki, Chunzhi Gu, Xiangteng He, Mizuki Kojima,<br>
    Wenmin Li, Hirokatsu Kataoka, Chao Zhang, Leonid Sigal, Tatsuhito Hasegawa
  </strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/arXiv-b31b1b?logo=arxiv" alt="arXiv">
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow" alt="MIT License">
  </a>
</p>

**ODD** trains a diffusion transformer on normal samples. At test time it adds noise, reconstructs the input with **one Euler step**, and scores the reconstruction error.

![One-step reconstruction and the effect of extra denoising steps](assets/teaser.png)

All four modalities use [main.py](main.py). The dataset selects the input pipeline, configuration and scoring rules. Training, reconstruction and evaluation share the same [core](src/core).

For a hands-on example, open [Train DiT-S on VAE latents](notebooks/ODD_DiT_S_VAE.ipynb). It trains a randomly initialized detector, sweeps the number of Euler steps, and plots decoded reconstructions, latent grids and anomaly maps.

| Experiments | Configuration | Guide |
|---|---|---|
| Table 1, image sweeps and empirical patch velocity | [Image](configs/image.yaml) | [Image experiments](EXPERIMENTS.md) |
| Table 2, skeleton video, point clouds and time series | [Video](configs/video.yaml), [point cloud](configs/pointcloud.yaml), [time series](configs/timeseries.yaml) | [Data layouts and reference results](MODALITIES.md) |

No FlowAD checkout, external logging account or baseline implementation is required.

## Setup

Use Python 3.10–3.12. Choose one setup guide for [pip](ENVIRONMENT.md#pip), [uv](ENVIRONMENT.md#uv) or [Conda](ENVIRONMENT.md#conda). All three use the same [pinned dependencies](requirements.txt). For GPU experiments, [choose a CUDA build](ENVIRONMENT.md#choose-a-pytorch-build) before installing.

After activating the environment, run these offline checks from the repository root.

```bash
python main.py --help
python -m unittest discover -s tests -v
```

The raw point-cloud test is skipped without Open3D. See [optional dataset tools](ENVIRONMENT.md#optional-dataset-tools) for downloads and point-cloud preparation.

The Table 1 image models download [EfficientNet-B4 weights](https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b4-6ed6700e.pth) to the PyTorch cache. For offline runs, pass `--backbone-weights /path/to/efficientnet-b4-6ed6700e.pth` to each command. Datasets and trained ODD checkpoints are separate from this repository.

### Image notebook

In the activated environment, run the following commands from the repository root.

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/ODD_DiT_S_VAE.ipynb
```

The notebook defaults to the MVTec AD bottle category. CUDA runs train for 100 epochs. CPU runs use a two-epoch check on a small subset. Set `QUICK` to override this choice. The notebook uses a frozen [MAR KL-16 VAE](https://github.com/LTH14/mar) and caches latents on the CPU. The first run downloads missing data and [VAE weights](https://huggingface.co/xwen99/mar-vae-kl16/blob/cc92c6872af17ade1c8d2adb61f435bcbd22ff72/kl16.ckpt) unless disabled. See [experiment details](EXPERIMENTS.md#dit-s-on-vae-latents) for offline paths and evaluation settings.

## Install datasets

From the repository root, choose dataset IDs with the same names used by `main.py`. The installer downloads, extracts and validates the selected datasets under `data/`.

```bash
bash scripts/download_datasets.sh --list
bash scripts/download_datasets.sh mvtec_ad visa mpdd
bash scripts/download_datasets.sh smd ucr --data-dir /path/to/data
bash scripts/prepare_datasets.sh smd ucr --data-dir /path/to/data --check
```

Use `table1`, `table2` or `all` for the paper experiments. See the [dataset guide](DATASETS.md) for Real-IAD access, Google Drive and RAR dependencies, offline installation, and point-cloud feature extraction. Pass the same `--data-dir` to training and evaluation.

### Image layouts

If you already have the images, check the paths below. The original `bash scripts/download_mvtec.sh [archive]` command is also supported. Use each dataset under its own terms.

| Dataset | Expected files under `data/` | Normal train | Normal test | Anomalous test |
|---|---|---:|---:|---:|
| MVTec AD | `mvtec_ad/<class>/{train,test,ground_truth}` | 3,629 | 467 | 1,258 |
| VisA | `visa/split_csv/1cls.csv` and `visa/<class>/Data/` | 8,659 | 962 | 1,200 |
| MPDD | `mpdd/<class>/{train,test,ground_truth}` | 888 | 176 | 282 |
| Real-IAD | `realiad/<class>/` and `realiad_meta/realiad_jsons/<class>.json` | 36,465 | 63,256 | 51,329 |

MVTec AD and MPDD use `train/good/*.png`, `test/<defect>/*.png` and `ground_truth/<defect>/*_mask.png`. Real-IAD also supports nested `<class>/<class>/` archives and `--meta-dir` for an alternate directory of JSON files. Each camera view counts as an image.

## Train and evaluate

```bash
python main.py train --dataset mvtec_ad --model dit_b --seed 0
python main.py eval  --dataset mvtec_ad --model dit_b --seed 0
```

Choose `mvtec_ad`, `visa`, `mpdd` or `realiad` and train one model per dataset. The default trains on all categories. For a single category, add e.g. `--category bottle` to both commands. The [configuration](configs/image.yaml) defines the architectures, optimizer schedule and sweep grids.

The example writes to `logs/mvtec_ad/dit_b/seed0/`.

| File | Contents |
|---|---|
| `train.yaml`, `train.csv` | Run settings, epoch loss and learning rate |
| `latest.pth` | Model and Adam state every 25 epochs |
| `final.pth` | Final weights used by default for evaluation |
| `odd_full_noise0/summary.csv` | Category averages, mAD, solver, steps, noise strength and NFE |
| `odd_full_noise0/euler_tau0.9_k1/{metrics,scores}.csv` | Per-category metrics and per-image scores |

Use `--resume logs/mvtec_ad/dit_b/seed0/latest.pth` for interrupted training and `--checkpoint PATH` for other evaluation weights. Add `--save-maps` for raw 256 × 256 anomaly maps, indexed by the row IDs in `scores.csv`. Use `--image-only` to skip mask loading and pixel metrics.

### Table 1

The launcher trains and evaluates six seeds, then writes `table1.csv` with means and sample standard deviations in percentage points. Set `GPUS` to the number of devices on a single node. The default is one.

```bash
GPUS=8 bash scripts/table1.sh mvtec_ad dit_b
GPUS=8 bash scripts/table1.sh mvtec_ad dit_g

# Recompute the summary from existing evaluations
python scripts/summarize.py logs/mvtec_ad/dit_b

# Measure one-step throughput on one GPU
python main.py fps --dataset mvtec_ad --model dit_b
```

Repeat with the other three dataset names. For individual distributed runs use `GPUS=8 bash scripts/train.sh ...` and `GPUS=8 bash scripts/eval.sh ...`. The global batch stays at 64 through gradient accumulation. Reduce `train.micro_batch` for smaller GPUs. DiT-G still needs memory for all model parameters, gradients and optimizer states on each device.

### Sweeps

```bash
python main.py eval --dataset mvtec_ad --model dit_b --sweep steps
python main.py eval --dataset mvtec_ad --model dit_b --sweep solvers
python main.py eval --dataset mvtec_ad --model dit_g --sweep landscape
```

Each sweep reuses the same checkpoint and noise tensor. See [EXPERIMENTS.md](EXPERIMENTS.md) for all grids, the exact scoring rule and differences between the paper and historical training runs.

## Table 2

```bash
python main.py train --dataset smd
python main.py eval --dataset smd
```

Choose `hr_stc`, `hr_ubn`, `real3d_ad`, `anomalyshape`, `smd` or `ucr`. Point clouds need a separate preparation step. See [Table 2 instructions](MODALITIES.md) for dependencies, archived settings, paper variants and the SMD result discrepancy.

For commands from earlier releases, replace `python modalities.py` with `python main.py`. Omit `--config` to use the new dataset defaults. You can still pass a custom copy of the previous combined YAML file.

## Code

Start with [flow.py](src/core/flow.py) for the training objective and one-step reconstruction. The [training loop](src/core/train.py) handles optimization, microbatches, EMA and distributed training. The [evaluation loop](src/core/evaluate.py) runs the solver grid and streams predictions to each modality for scoring.

| Modality | Data and preprocessing | Model | Scoring |
|---|---|---|---|
| Images | [Image splits](src/datasets/image.py) | [EfficientNet-B4](src/models/efficientnet.py), [DiT](src/models/dit.py) | [Image](src/modalities/image.py) |
| Video | [Skeleton windows](src/datasets/video.py) | [TokenDiT](src/models/tokens.py) | [Video](src/modalities/video.py) |
| Point clouds | [Registration and cache](src/datasets/pointcloud.py) | [Point-MAE](src/models/pointmae.py), [TokenDiT](src/models/tokens.py) | [Point cloud](src/modalities/pointcloud.py) |
| Time series | [Series windows](src/datasets/timeseries.py) | [TokenDiT](src/models/tokens.py) | [Time series](src/modalities/timeseries.py) |

The [modality interface](src/modalities/base.py) separates feature encoding, noise sampling, reconstruction aggregation and metrics. For example, video pools per-draw errors, while point clouds average reconstructions before computing the residual. [Metrics](src/metrics) and [experiment utilities](src/utils) are independent of the training loop. The [empirical velocity model](src/models/optimal.py) implements Figure 2(e).

## Citation

If you use ODD in your research, please cite our paper.

```bibtex
@inproceedings{sakai2027odd,
  title={Diffusion Models are Secretly One-step Anomaly Detectors},
  author={Shunsuke Sakai and Shumpei Takezaki and Chunzhi Gu and
          Xiangteng He and Mizuki Kojima and Wenmin Li and
          Hirokatsu Kataoka and Chao Zhang and Leonid Sigal and
          Tatsuhito Hasegawa},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=KA5Msh8ETw}
}
```

The citation is also available in [CITATION.cff](CITATION.cff).

## License

ODD is released under the [MIT License](LICENSE). Third-party components retain their own licenses. See the [included notices](licenses).

The implementation builds on [FlowAD](licenses/FlowAD.txt), [DiT](https://github.com/facebookresearch/DiT), [EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch) and the metric conventions of [ADEval](licenses/ADEval.txt).

The Table 2 pipelines use DCMD pose processing, [MC3D-AD](https://github.com/iCAN-SZU/MC3D-AD) and [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) feature extraction, [AnomalyFilter](https://github.com/KoheiObata/AnomalyFilter) window conventions and the TSB-UAD VUS metric.

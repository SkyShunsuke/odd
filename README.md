# Diffusion Models are Secretly One-step Anomaly Detectors

**ODD** trains a diffusion transformer on normal samples. At test time it adds noise, reconstructs the input with **one Euler step**, and scores the reconstruction error.

![One-step reconstruction and the effect of extra denoising steps](assets/teaser.png)

| Experiments | Entry point | Guide |
|---|---|---|
| Table 1, image sweeps and empirical patch velocity | `main.py` | [Image experiments](EXPERIMENTS.md) |
| Table 2, skeleton video, point clouds and time series | `modalities.py` | [Data layouts, commands and reference results](MODALITIES.md) |

No FlowAD checkout, external logging account or baseline implementation is required.

## Setup

Run from the repository root with Python 3.10–3.12. Use a CUDA-enabled PyTorch build for the full experiments. The offline tests use generated samples and random weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The first image experiment downloads [EfficientNet-B4 weights](https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b4-6ed6700e.pth) to the PyTorch cache. For offline runs, pass `--backbone-weights /path/to/efficientnet-b4-6ed6700e.pth` to each command. Datasets and trained ODD checkpoints are separate from this repository.

## Prepare the images

Place the extracted datasets under `data/` or pass their parent directory with `--data-dir`. For MVTec AD, run `bash scripts/download_mvtec.sh` or pass a local archive as the first argument. Use each dataset under its own terms.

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

Choose `mvtec_ad`, `visa`, `mpdd` or `realiad` and train one model per dataset. The default trains on all categories. For a single category, add e.g. `--category bottle` to both commands. The [configuration](configs/odd.yaml) defines the architectures, optimizer schedule and sweep grids.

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
python modalities.py train --dataset smd
python modalities.py eval --dataset smd
```

Choose `hr_stc`, `hr_ubn`, `real3d_ad`, `anomalyshape`, `smd` or `ucr`. Point clouds need a separate preparation step. See [Table 2 instructions](MODALITIES.md) for dependencies, archived settings, paper variants and the SMD result discrepancy.

## Code

| Module | Purpose |
|---|---|
| [data](src/data.py) | Dataset splits, labels, masks and image transforms |
| [backbone](src/backbone.py), [dit](src/dit.py) | Frozen EfficientNet-B4 and class-conditioned DiT |
| [flow](src/flow.py), [optimal](src/optimal.py) | Flow matching, ODE solvers and empirical velocity |
| [train](src/train.py), [utils](src/utils.py) | Optimization, distributed execution and checkpoints |
| [evaluate](src/evaluate.py), [metrics](src/metrics.py) | Reconstruction, metrics, sweeps and throughput |
| [tokens](src/tokens.py) | DiT and training schedules for the Table 2 experiments |
| [pose](src/pose.py), [timeseries](src/timeseries.py) | Track and window processing, frame AUROC and VUS-AUROC |
| [pointmae](src/pointmae.py), [pointcloud](src/pointcloud.py) | Registration, frozen Point-MAE features and point-cloud scoring |

## Citation and terms

The paper citation is in [CITATION.cff](CITATION.cff). The repository currently retains the peer-review terms in [LICENSE](LICENSE).

The implementation builds on [FlowAD](licenses/FlowAD.txt), [DiT](https://github.com/facebookresearch/DiT), [EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch) and the metric conventions of [ADEval](licenses/ADEval.txt).

The Table 2 pipelines use DCMD pose processing, [MC3D-AD](https://github.com/iCAN-SZU/MC3D-AD) and [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) feature extraction, [AnomalyFilter](https://github.com/KoheiObata/AnomalyFilter) window conventions and the TSB-UAD VUS metric.

# Video, point clouds and time series

[Table 2](#reference-results) uses one Euler step. The [video](configs/video.yaml), [point-cloud](configs/pointcloud.yaml) and [time-series](configs/timeseries.yaml) configurations set the noise fraction τ, training recipe and evaluation parameters per dataset. Run from the repository root after [setup](README.md#setup). All commands use one device. Place datasets under `data/` or supply the parent directory with `--data-dir`.

Follow the [dataset guide](DATASETS.md) to install individual datasets or all of Table 2. The installer can also use preprocessed tracks or point clouds from local archives.

```bash
# Install the pose tracks and run one experiment
python -m pip install 'gdown>=6.1'
bash scripts/download_datasets.sh hr_stc
python main.py train --dataset hr_stc
python main.py eval --dataset hr_stc

# Run a subset, or omit DATASETS to run all six, including point-cloud preparation
DATASETS="hr_stc hr_ubn smd ucr" bash scripts/table2.sh
```

The default `--protocol archive` follows the saved experiment configurations. Use `--protocol paper` for the HR-STC and UCR training settings from Tables 6 and 8. Pass the same protocol, output directory and training seed to train and eval. Both protocols use the archived inference settings. For a smaller GPU, lower the training `micro_batch` and evaluation `batch_size` values in a copy of the YAML file and pass it with `--config`.

## Reference results

These are historical percentages from the preprint and supplied experiment records. They serve as comparison targets for new runs.

| Dataset | Command name | Metric | τ | Table 2 | Archived K = 1 | Record |
|---|---|---|---:|---:|---:|---|
| HR-STC | `hr_stc` | Frame AUROC | 0.5 | 79.1 | 79.13 | Mean over draws |
| HR-UBN | `hr_ubn` | Frame AUROC | 0.3 | 69.7 | 69.68 | Minimum over draws |
| Real3D-AD | `real3d_ad` | Object AUROC | 0.4 | 83.8 | 83.80 | Epoch 1,000 |
| AnomalyShape | `anomalyshape` | Object AUROC | 0.8 | 90.5 | 90.49 | Epoch 200, best of four registrations plus identity |
| SMD | `smd` | VUS-AUROC | 0.2 | 89.4 | **88.83** | One model for 28 machines |
| UCR | `ucr` | VUS-AUROC | 0.1 | 79.3 | 79.26 | One model for each of 250 series |

**SMD discrepancy.** The archived sweep for the 96-wide model at a peak learning rate of 5e−5 reaches 89.38% at K = 4 and τ = 0.2. At K = 1 its best tested value is 89.01% at τ = 0.1. The available files do not establish the paper's 89.4% as a one-step result. The default uses the fixed τ from the step study.

The video and time-series records come from the archived modality sweeps. The cloud records come from `real3d_hps_dit_summary.csv` and `shapenet_methods_summary.csv` under `artifacts/mc3dad`, using the 512-wide logit-normal runs without registration augmentation. The original experiments used test scores to select some checkpoints, noise levels and aggregations. The release fixes those settings up front and never searches the test split during training. Differences in initialization, noise draws, hardware and registration can affect reruns.

## Skeleton video

Use preprocessed DCMD-style tracks. The loader starts from joint coordinates. Raw videos require a separate pose detector and tracker.

| Dataset | Root under `data/` | Frame size | Train stride |
|---|---|---:|---:|
| HR-STC | `hrsht_pose/HR-ShanghaiTech` | 856 × 480 | 6 |
| HR-UBN | `ubnormal_pose/UBnormal` | 1,080 × 720 | 1 |

- Store one headerless CSV per track at `{training,testing}/trajectories/<scene>_<clip>/<person>.csv`. Each row contains a one-based frame ID followed by 17 COCO (x, y) pairs. Zero denotes a missing coordinate.
- Store binary frame labels at `testing/test_frame_mask/<scene>_<clip>.npy`. HR-UBN also uses a Boolean inclusion mask at `hr_bool_masks/testing/test_frame_mask/<scene>_<clip>.npy`.
- Center coordinates in each padded bounding box, then apply a robust scaler fitted on training tracks. Each seven-frame window yields 119 tokens. Apply the identity, a flip, 90° rotation with and without a flip, and 45° rotation.

The six-block DiT uses learned positions. The archived HR-STC recipe uses 50 epochs, learning rate 1e−4 and batch 5,096 in two microbatches. The paper recipe and both HR-UBN runs use 100 epochs, learning rate 1e−3 and batch 1,024.

At test time, stride is one. Pool three smooth-L1 errors per window by mean or minimum (`best`). Take the maximum over windows covering each frame for each person, then add the mean across people to the range of their log-transformed scores. Apply the HR mask, shift and Gaussian smoothing per clip. Average predictions over transforms before computing frame AUROC. Macro AUROC averages clips containing both labels.

## Point clouds

Install Open3D for raw preparation. Use the Point-MAE `modelnet_8k.pth` weights used by [MC3D-AD](https://github.com/iCAN-SZU/MC3D-AD). Place the file in `data/pretrain_ckp/` or pass `--pointmae PATH`. The loader expects a PyTorch checkpoint with a `base_model` state dictionary.

```bash
python -m pip install open3d==0.19.0
bash scripts/download_datasets.sh real3d_ad pointmae
python main.py prepare --dataset real3d_ad
python main.py train   --dataset real3d_ad
python main.py eval    --dataset real3d_ad
```

Repeat with `anomalyshape`. The [split manifests](configs/splits) contain one JSON object per line. Preserve case in the listed relative paths. Normal clouds use PCD files. For defective test objects, the ground truth text file provides x, y, z and the point label in the same row.

| Dataset | Root under `data/` | Classes | Train / test | Groups |
|---|---|---:|---:|---:|
| Real3D-AD | `real3d_ad` | 12 | 48 / 1,206 | 4,096 |
| AnomalyShape | `Anomaly-ShapeNet-v2/dataset/pcd` | 40 | 160 / 1,312 | 1,024 |

Training clouds for Real3D-AD are capped at 150,000 points by farthest point sampling. Registration uses the first training template per class in sorted order, FPFH and RANSAC with voxel size 0.5. AnomalyShape retains the smallest nearest-neighbor error among four registrations and the centered input. The frozen [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) encoder uses 128 neighbors per group and returns layer-normalized block-four tokens. Channel statistics use normal training tokens only.

Preparation can be slow. Completed features are reused under `data/mc3dad_cache/{real3d_ad,shapenet_regbest}/`. Use a fresh `--cache PATH` after changing preprocessing, weights or data. A compatible archive cache with `feat/*.npz` and `norm_stats.npz` is sufficient for training and evaluation. Throughput also needs `reg/*.npy` and the backbone weights.

Train the 12-block TokenDiT with logit-normal flow times and EMA decay 0.999 for 1,000 epochs. AnomalyShape saves and evaluates epoch 200 by default. Use `--epoch 0` to evaluate the final weights. Average eight reconstructions, compute the residual norm per group and project to each point via its nearest center. Smooth with a 511-point average pool and use the maximum for object scoring. Average AUROCs equally across classes.

## Time series

- [SMD](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset) uses `smd/{train,test,test_label}/machine-<group>-<id>.txt`. The data files have 38 comma-separated, min-max scaled values per row. Each label file has one binary value per time step.
- UCR uses `ucr_anomaly/AnomalyArchive/<id>_UCR_Anomaly_<name>_<train_end>_<start>_<stop>.txt`. Keep the three-digit IDs. The loader fits min-max scaling on the training prefix and follows the archived AnomalyFilter offsets. Testing starts at index `train_end + 1`. Labels cover `[start − train_end, stop − train_end)` before prepending a zero to the series and labels. Equal endpoints denote one anomalous sample.

```bash
python main.py train --dataset smd
python main.py eval --dataset smd --steps 1 2 4 8 --tau 0.1 0.2
python main.py train --dataset ucr --entities 001 002
python main.py eval --dataset ucr --entities 001 002
```

Omit `--entities` for the full benchmark. UCR trains 250 independent models, so separate devices can train disjoint sets of IDs. Evaluate all IDs together for the reported mean. SMD conditions one shared model on machine ID.

Both loaders train on the first 90% of each training split and rescale values to [−1, 1]. The window length is 100. SMD uses stride 10. The archived UCR stride is 1, 10 or 100 for prefixes shorter than 10,000, shorter than 100,000 or longer, respectively. Each UCR model trains for at least 100 epochs and 2,000 updates with 5% warmup. The paper variant fixes stride 10, 100 epochs and 20 warmup epochs, capping the batch at the available window count for short sequences.

Testing uses non-overlapping windows, a shared noise draw and squared errors summed across channels. UCR drops the incomplete last window. SMD pads that window and discards its padded scores. Set the first 50 scores to zero, then apply a centered 50-point moving average. Report the mean TSB-UAD VUS-ROC across entities with buffer 50 and 250 thresholds. The command uses τ = 1 − `inv_stop_time` from the archived time-series code.

## Outputs and step sweeps

Runs live under `logs/<dataset>/<protocol>/seed<N>/`, with one subdirectory per UCR model. Training saves `train.yaml`, `train.csv` and inference weights in `final.pth`. Pose runs also save `scaler.npz`. Use `--save-every N` for additional inference snapshots and `--epoch N` to evaluate one. For resumable training set `train.save_every` in the YAML file and pass `--resume PATH/TO/latest.pth` to train. For UCR specify one entity when resuming. Keep the pose scaler beside its checkpoint. Evaluation writes a CSV per (τ, K) and `summary.csv` under `eval_final/` or `eval_epoch<N>/`. Subset evaluations append `_subset`. The resolved arguments and settings are saved in `eval.yaml` or `fps.yaml` alongside the results. Metrics are fractions. Use a distinct `--output` to preserve separate sweeps.

```bash
python main.py eval --dataset hr_stc --steps 1 2 4 8 20 40 80 200
python main.py eval --dataset anomalyshape --steps 1 2 4 8 20 40 80 100 200 --tau 0.7 0.8
python main.py fps --dataset ucr --entities 001 --warmup 10 --iterations 200
```

[Archived step results](results/modality_steps.csv) preserve the original exports for all six datasets. HR-STC switches from mean at K = 1 to minimum at larger K. Cloud exports selected noise by the sum of object and point AUROC. At K = 1 these exports give 83.70% and 89.49% object AUROC. Use the separate object-score records above for Table 2. The evaluator reports both pose aggregations and every requested noise level without choosing the highest score.

Throughput uses batch size one. Video times one transformed window, including three draws. Time series times one window through squared-error scoring. Both exclude cross-window postprocessing. Point-cloud timing includes Point-MAE, nearest-center assignment and scoring of a median-size registered test cloud. It excludes registration. File I/O and dataset metrics are outside all timings.

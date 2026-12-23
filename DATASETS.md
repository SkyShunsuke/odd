# Installing experiment datasets

Run from the repository root after [setting up pip, uv or Conda](ENVIRONMENT.md). Use a dataset ID, several IDs, or an experiment group. Downloading requires `curl` for HTTPS archives. The catalog and help commands work with Python alone.

```bash
bash scripts/download_datasets.sh --list
bash scripts/download_datasets.sh mpdd smd
bash scripts/prepare_datasets.sh mpdd smd --check
python main.py train --dataset mpdd
```

The default destination is `data/`. Use the same `--data-dir /path/to/data` in every command to change it. Relative paths in both dataset scripts resolve from the current directory.

| Selection | Datasets |
|---|---|
| `table1` | `mvtec_ad visa mpdd realiad` |
| `table2` | `hr_stc hr_ubn real3d_ad anomalyshape smd ucr` and `pointmae` weights |
| `all` | Tables 1 and 2. Select additional image experiments explicitly. |

## Download and prepare

The download script installs and validates each selected dataset. It retains the downloads under `data/archives/<id>/`. Allow space for both archives and extracted data. Repeating a command checks existing installations and skips downloading them. A failure with one dataset does not prevent the remaining downloads. The command exits with a nonzero status if any dataset failed.

Install the [optional tools](ENVIRONMENT.md#optional-dataset-tools) for the datasets you select.

```bash
# After obtaining access to Real-IAD, authenticate with Hugging Face
hf auth login

# Select one group or run both with "all"
bash scripts/download_datasets.sh table1
bash scripts/download_datasets.sh table2
```

Use each provider's data under its own terms. The [source catalog](configs/datasets.json) records download locations and SHA-256 digests where available. The installer verifies these digests for cached and new downloads. Interrupted HTTPS downloads use `.part` files and resume when the server supports byte ranges. For a checksum failure, move the named cache file aside before retrying.

### Images

| ID | Source and installation |
|---|---|
| `mvtec_ad` | [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). Extracts the original class folders. |
| `visa` | [Amazon VisA](https://github.com/amazon-science/spot-diff). Preserves `split_csv/1cls.csv` and the original image and mask paths. |
| `mpdd` | [MPDD](https://github.com/stepanje/MPDD) via a pinned [public mirror](https://huggingface.co/datasets/meksamiao/mpdd). A local copy of the original release also works. |
| `realiad` | Request access to [Real-IAD](https://huggingface.co/datasets/Real-IAD/Real-IAD). Install `huggingface_hub` and use `hf auth login` or `HF_TOKEN`. Downloads the 30 archives in `realiad_1024/` and `realiad_jsons.zip`. |

For offline Real-IAD, pass the directory containing `realiad_1024/` and `realiad_jsons.zip` with `--source`. Installation writes images to `realiad/` and split metadata to `realiad_meta/realiad_jsons/`. Keep both directories together.

### Skeleton video and time series

| ID | Source and installation |
|---|---|
| `hr_stc`, `hr_ubn` | Install `gdown` to download the [precomputed tracks](https://drive.google.com/drive/folders/1aUDiyi2FCc6nKTNuhMvpGG_zLZzMMc83) used by [DCMD](https://github.com/guijiejie/Dual-Conditioned-Motion-Diffusion). For a local import, select the `HR-ShanghaiTech` or `UBnormal` folder containing `training/` and `testing/`. UBnormal also needs `hr_bool_masks/`. |
| `smd` | [OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset). Installs `ServerMachineDataset` as `smd/` and checks all 28 machines. |
| `ucr` | [UCR Time Series Anomaly Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip). Installs the 250 series from `UCR_Anomaly_FullData` under `ucr_anomaly/AnomalyArchive/`. |

Google Drive can rate-limit folders with many files. If needed, download the folder through the provider and use the local import below. Use pose tracks with frame masks. Raw videos require a separate tracker.

### Point clouds

The raw data sources are [Real3D-AD](https://github.com/M-3LAB/Real3D-AD) in PCD format and [Anomaly-ShapeNet v2](https://huggingface.co/datasets/Chopper233/Anomaly-ShapeNet). Real3D-AD uses `gdown`. AnomalyShape requires the Python package `rarfile` and a RAR extraction backend such as `unrar` or `bsdtar` on the system path.

```bash
# Download the raw clouds and Point-MAE weights, then build the feature cache
bash scripts/download_datasets.sh real3d_ad --features
bash scripts/download_datasets.sh anomalyshape --features

# Or prepare previously installed data and weights separately
python main.py prepare --dataset real3d_ad
```

Without `--features`, individual cloud IDs install raw data only. Add `pointmae` to download the [Point-MAE weights](https://github.com/Pang-Yatian/Point-MAE/releases/download/main/modelnet_8k.pth) separately. Feature extraction uses Open3D and can take considerable time. See [point-cloud preparation](MODALITIES.md#point-clouds) for cache reuse and custom paths.

## Offline use and validation

```bash
# On a connected machine, download without extracting
bash scripts/download_datasets.sh smd ucr --download-only --data-dir /path/to/data

# Copy the archives/ directory to the data root on the training machine
bash scripts/prepare_datasets.sh smd ucr --data-dir /path/to/data

# Import one local archive or extracted folder per command
bash scripts/prepare_datasets.sh mvtec_ad --source /path/to/mvtec_anomaly_detection.tar.xz
bash scripts/prepare_datasets.sh hr_ubn --source /path/to/UBnormal

# Validate a dataset already in its final location, without changing it
bash scripts/prepare_datasets.sh mvtec_ad hr_ubn --check
```

The offline script never downloads data. It accepts ZIP, TAR (including gzip and xz), RAR or a directory. Only import trusted sources. It copies existing source directories and stages new installations under the destination before checking them. If the destination is incomplete, move it aside or use a different `--data-dir`. The scripts do not replace existing installations.

Checks cover image split membership and required mask paths, time-series dimensions and labels, pose tracks and masks, and raw files named in the point-cloud manifests. They do not decode every image or run training.

## Additional image experiments

Download `mvtec_ad_2`, `mvtec_loco`, `mvtec_3dad`, `btad` or `tcad` directly by ID. The BTAD installer maps folders 01, 02 and 03 to bottle, wood and glass, then converts BMP files to PNG in the staged copy. The `tcad` ID uses [3CAD](https://github.com/ShuCvlab/3CAD) and requires `gdown`.

For [GoodsAD](https://github.com/jianzhang96/GoodsAD) (`grocery`), [VIADUCT](https://fordatis.fraunhofer.de/handle/fordatis/363) (`viaduct`) and the [BMAD](https://github.com/DorisBao/BMAD) experiments (`brats`, `resc`, `rsna`, `hist`, `camelyon`), supply the [experiment-specific layouts](EXPERIMENTS.md#additional-data-layouts) with `--source`. These seven IDs require local copies of the processed splits.

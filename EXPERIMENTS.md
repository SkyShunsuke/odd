# Reproducing the image experiments

## Reference values

Table 1 reports the following mAD values in percent across six training runs. These values come from the preprint. The commands here generate new measurements.

| Dataset | DiT-B | DiT-G |
|---|---:|---:|
| MPDD | 80.1 ± 0.94 | 82.2 ± 0.36 |
| Real-IAD | 73.9 ± 0.23 | 74.2 ± 0.13 |
| VisA | 80.6 ± 0.12 | 80.5 ± 0.00 |
| MVTec AD | 85.1 ± 0.47 | 85.5 ± 0.24 |

**Protocol choice.** The preprint and the saved FlowAD recipes differ. The default presets follow Eq. 2 and Table 5. The remaining presets make the archived checkpoint shapes and training distributions explicit. The original six seeds and a single selection protocol for all eight rows could not be established from the available runs.

| Preset | Blocks | Width | Heads | Grid | Patch | Training time |
|---|---:|---:|---:|---:|---:|---|
| `dit_b` | 8 | 1,024 | 16 | 32 | 2 | Uniform |
| `dit_g` | 16 | 2,048 | 16 | 32 | 2 | Uniform |
| `flowad_b` | 12 | 768 | 12 | 32 | 2 | Logit-normal |
| `flowad_g` | 16 | 2,048 | 16 | 32 | 2 | Logit-normal |
| `flowad_g16` | 16 | 2,048 | 16 | 16 | 1 | Uniform |
| `flowad_b16_logistic` | 12 | 768 | 12 | 16 | 1 | Logit-normal |
| `flowad_g16_logistic` | 16 | 2,048 | 16 | 16 | 1 | Logit-normal |

Table 5 omits head counts and patch sizes. The paper presets use 16 heads and 2 × 2 patches. FlowAD's logit-normal runs use a mean of −2.1972246 and a standard deviation of 0.35 before the sigmoid. Historical real-world runs include per-class Real-IAD checkpoints. To load one, use the corresponding `--category` alongside its architecture. The multi-class loader assigns each of the 30 categories a separate ID.

```bash
python main.py eval --dataset mpdd --model flowad_b --checkpoint /path/to/ckpt_best.pth
python main.py eval --dataset realiad --category audiojack --model flowad_b --checkpoint /path/to/audiojack.pth
```

The two 16 × 16 logit-normal presets use global batch size 8. The archived five-seed runs (`SEEDS="0 1 2 3 4"`) monitored test mAD every epoch with early stopping after ten checks without improvement. These presets preserve the architecture, flow schedule and batch size. The launcher keeps the final epoch and leaves test monitoring off by default.

## Training

- Resize RGB images to 256 × 256, apply ImageNet normalization and use no augmentation. Concatenate EfficientNet-B4 block outputs 1, 5, 9 and 21 by bilinear interpolation.
- Condition DiT on category and time with AdaLN-Zero. Classifier-free guidance is disabled.
- Train on normal images for 300 epochs using Adam, zero weight decay, gradient clipping at 1.0 and global batch size 64 for the paper presets. Warm up from 1e−6 to 5e−5 over 40 epochs and decay to 5e−6 by cosine scheduling. Incomplete global training batches are dropped.
- The default uses FP32 weights and allows TF32 on CUDA. Use `--precision fp32` or `--precision bf16` for alternate arithmetic. Use the same precision, device count and microbatch size across seeds.
- The launcher defaults to seeds 0 through 5. Set `SEEDS="0 10 20 30 40 50"` to specify another list. Set `OUTPUT=logs/experiment` to separate runs. The summary uses sample standard deviation with one degree of freedom.
- The launcher evaluates the final checkpoint. Some archived runs selected the epoch with the highest test mAD. For diagnostics set `train.eval_every` to a positive epoch interval. Monitoring leaves the final checkpoint selection unchanged.

## Inference and metrics

The paper uses noise strength τ. In the code, time runs from noise to data, so `t = 1 − τ`. The flow target is `x − ε`. For τ = 0.9, construct `z = 0.1x + 0.9ε` and predict `x̂ = z + 0.9v(z, 0.1, class)`. This is Eq. 14 with the time axis reversed. The noise is drawn once per evaluation using `--noise-seed` (default 0) and shared across images, ranks and sweep settings.

1. Sum the squared feature residuals over channels and bilinearly resize the map to 256 × 256.
2. Compute the range and sum of each map. Min-max normalize these two statistics separately over the full test split and add them. This FlowAD score depends on the evaluation population. A single image requires previously calibrated normalization bounds for deployment.
3. For each category compute image AUROC, AP and maximum F1, plus pixel AUROC, AP, maximum F1 and AU-PRO. AP groups tied scores and is exact. F1 and pixel curves use 1,000 intervals. AU-PRO gives equal weight to each 8-connected component and integrates up to false positive rate 0.3, normalized by 0.3.
4. Average the available metrics within each category, then average categories equally. Image-only runs have three metrics. Compare full and image-only results separately.

`summary.csv` stores fractions, except `delta_mad_pp`, the percentage point change from K = 1 with the same solver and τ. For FPS, the default is 10 warmup and 50 timed batches of 64 synthetic device-resident images. Timing includes feature extraction, reconstruction, pixel scoring and batch score normalization. It excludes loading and metric calculation. Table 1 used an RTX 4090.

## Experiment map

| Preprint | Model | Evaluation setting |
|---|---|---|
| Table 1 and ODD rows in Table 11 | `dit_b`, `dit_g` | `--sweep odd`, K = 1, τ = 0.9, Euler |
| Figure 1(b) | `dit_b` | `--sweep steps`, K = 1, 2, 4, 8, 20, 40, 80, 200 |
| Figure 2(d) | `dit_b` | `--sweep steps --tau 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9` |
| Figure 2(e) | `optimal` | `--sweep steps` with the empirical training patch distribution |
| Figure 3(a) | `dit_b` | `--sweep solvers`, Euler, Heun and RK4 for K = 1, 2, 4, 8, 20 |
| Figure 3(c) | `dit_g` | `--sweep landscape`, nine perturbation strengths and nine step counts |
| Figure 5 | `dit_b`, `dit_g` | `--sweep noise`, τ = 0.1 through 0.9 with K = 1 |
| Table 12 | `dit_g` | `--sweep odd` on `btad`, `viaduct`, `brats`, `resc`, `rsna` |

```bash
# Custom grids use the Cartesian product of the requested values.
python main.py eval --model dit_b --steps 1 2 4 --tau 0.5 0.9 --solvers euler midpoint

# Empirical velocity on MVTec AD, VisA or TCAD. No trained DiT required.
python main.py eval --dataset mvtec_ad --model optimal --sweep steps
```

Custom grid overrides write to `custom_full_noise0/` with the default noise seed and full metrics. Use a different `--output` directory to retain multiple custom summaries.

The empirical experiment pools every normal training patch and computes Eq. 4 in chunks. It stores about 1.06 MiB per training image on each device at 32 × 32 and compares every test patch with every training patch. This can be substantially slower than DiT. The implementation uses FP32 and Euler.

## DiT-S on VAE latents

The [notebook](notebooks/ODD_DiT_S_VAE.ipynb) demonstrates the image pipeline with a smaller detector. Its results are separate from Table 1. DiT-S uses 12 blocks, width 384, six attention heads and one token per latent location. The frozen KL-16 encoder maps each 256 × 256 RGB image to a 16 × 16 grid of 16 channels. We use the posterior mean scaled by 0.18215 from the FlowAD latent analysis. The decoder reverses this scaling for visualization. Detection uses latent residuals.

Set `DATASET`, `CATEGORY`, `DATA_DIR`, `EPOCHS`, `TAU` and `STEPS` in the settings cell. The notebook trains on normal examples only and reuses the final checkpoint and one fixed noise draw across the sweep. Each run saves its checkpoint, training curve, metric table, image scores and figures under `logs/notebooks/`. Set `TRAIN = False` to evaluate an existing notebook checkpoint. Choose a new `RUN_NAME` before retraining to preserve past files.

For offline use, set `ALLOW_DOWNLOADS = False` and point `VAE_WEIGHTS` to the [KL-16 checkpoint](https://huggingface.co/xwen99/mar-vae-kl16/blob/cc92c6872af17ade1c8d2adb61f435bcbd22ff72/kl16.ckpt) or place it at `data/pretrain_ckp/kl16.ckpt`. The loader verifies the file digest. The encoder and decoder architecture follows [MAR](https://github.com/LTH14/mar) and [latent diffusion](https://github.com/CompVis/latent-diffusion).

The same preset is available from the command line. The CLI encodes each batch on demand. It supports `--backbone-weights PATH` for the KL-16 checkpoint.

```bash
python main.py train --dataset mvtec_ad --category bottle --model dit_s_vae
python main.py eval --dataset mvtec_ad --category bottle --model dit_s_vae --steps 1 2 4 8 16 32
```

## Additional data layouts

See the [dataset guide](DATASETS.md) for downloads and local imports. Paths are relative to `--data-dir`. Preserve the class names in [src/datasets/image.py](src/datasets/image.py).

| Dataset | Layout |
|---|---|
| `btad` | FlowAD's PNG folders `btad/{bottle,glass,wood}/{train/ok,test/ok,test/ko,ground_truth/ko}` |
| `tcad`, `grocery` | MVTec-style folders with same-stem PNG masks. GoodsAD uses JPG images in `grocery/` |
| `mvtec_ad_2` | `mvtec_ad_2/<class>/train/good` and `test_public/{good,bad,ground_truth/bad}` |
| `mvtec_loco` | MVTec-style folders. Merge masks in `ground_truth/<defect>/<stem>/` |
| `mvtec_3dad` | RGB images in `<split>/<defect>/rgb` and masks in `test/<defect>/gt` |
| `viaduct` | `viaduct/<split>/<class>/normal/images` and `test/<class>/anomaly/{images,masks}/<defect>` |
| `brats`, `resc`, `rsna`, `hist`, `camelyon` | `bmad/<folder>/{train/good,test/good,test/Ungood,ground_truth}`. Folders are `BraTS2021_slice`, `RESC`, `Chest-RSNA`, `hist_DIY` and `camelyon16_256` respectively. RSNA and Camelyon use image metrics only |

BMAD also supports the nested layout `test/{good,Ungood}/img/*.png` with same-name masks under `test/Ungood/label/`.

Additional datasets use the extracted layouts from FlowAD. Dataset versions may differ from Table 4. The local LOCO, GoodsAD and Camelyon splits had different counts. The loader uses the supplied files without modifying the split.

See [Table 2](MODALITIES.md) for video, point-cloud and time-series experiments. The release excludes baseline adaptations, alternate diffusion families and architectures, rFID and the appendix's theoretical diagnostics.

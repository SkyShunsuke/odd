# Setting up ODD

Choose one of [pip](#pip), [uv](#uv) or [Conda](#conda). Run the commands in Bash from the repository root, starting with no other Python environment active. All three methods install the same [pinned dependencies](requirements.txt). The examples use Python 3.10 on Linux. ODD supports Python 3.10–3.12.

## Choose a PyTorch build

The commands below use CPU wheels for local tests. For NVIDIA GPU experiments, **replace `cpu` in the install command** with the build compatible with your driver before running it. For example, use `cu126` for CUDA 12.6. On a cluster, check `nvidia-smi` and verify GPU access on an allocated GPU node.

| PyTorch 2.7.0 build | Value |
|---|---|
| CPU | `cpu` |
| CUDA 11.8 | `cu118` |
| CUDA 12.6 | `cu126` |
| CUDA 12.8 | `cu128` |

See the [PyTorch 2.7.0 wheel list](https://pytorch.org/get-started/previous-versions/#v270) for platform details. The pip and Conda recipes install PyTorch first so only that step uses the PyTorch package index.

## pip

Use Python's [venv](https://docs.python.org/3/library/venv.html) module. If your interpreter is named `python3.11` or `python3.12`, substitute that name on the first line.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

## uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. The `--seed` option includes pip for the dataset instructions. The [PyTorch backend](https://docs.astral.sh/uv/guides/integration/pytorch/) selects the wheel source.

```bash
uv venv --python 3.10 --seed .venv
source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt
uv pip check
```

## Conda

Use a shell with [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) initialized. Conda manages the named environment and Python version. Its pip installs the project packages.

```bash
conda create -n odd python=3.10 pip
conda activate odd
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

## Verify the environment

Run these checks in the activated environment. They use generated inputs and require no datasets, pretrained weights or network access.

```bash
python -c 'import sys, torch; print(sys.executable); print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda, "GPU available", torch.cuda.is_available())'
python main.py --help
python -m unittest discover -s tests -v
```

For a CPU build, expect `CUDA build None` and `GPU available False`. For a GPU run, check that the build matches your selection and `GPU available` is `True`. If the build is correct but no GPU is visible, check the driver and device allocation. The raw point-cloud test is skipped until Open3D is installed.

## Jupyter notebook

After installing the core packages, use the same environment to launch the [DiT-S and VAE notebook](notebooks/ODD_DiT_S_VAE.ipynb).

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/ODD_DiT_S_VAE.ipynb
```

## Optional dataset tools

Install only the tools your experiments need. These commands work in all three environments. With uv, you can also use `uv pip install` in place of `python -m pip install`.

| Task | Install in the active environment | Also needed |
|---|---|---|
| HTTPS archive downloads | No extra Python packages | `curl` on the system path |
| Google Drive downloads for HR-STC, HR-UBN, Real3D-AD and 3CAD | `python -m pip install 'gdown>=6.1'` | Access to the shared files |
| Real-IAD download | `python -m pip install huggingface_hub` | Dataset approval and `hf auth login` or `HF_TOKEN` |
| AnomalyShape RAR extraction | `python -m pip install rarfile` | `unrar` or `bsdtar` on the system path |
| Raw point-cloud preparation | `python -m pip install open3d==0.19.0` | Point-MAE weights |

To install all optional Python packages while keeping the core versions pinned, run the following command and then repeat the verification checks.

```bash
python -m pip install -r requirements.txt 'gdown>=6.1' huggingface_hub rarfile open3d==0.19.0
```

Next, [install the datasets](DATASETS.md) and follow the [image](EXPERIMENTS.md) or [video, point-cloud and time-series](MODALITIES.md) instructions.

## Reuse the environment

Activate the environment again in each new terminal or batch job. The pip and uv examples both use `.venv`, so run only one creation recipe per checkout.

| Method | Activate from the repository root | Leave |
|---|---|---|
| pip or uv | `source .venv/bin/activate` | `deactivate` |
| Conda | `conda activate odd` | `conda deactivate` |

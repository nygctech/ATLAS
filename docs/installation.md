# Installation

## Requirements

- Python 3.11 or newer.
- Disk space: about 1.5 GB on macOS. On Linux, about 6 GB with the default install, which includes the GPU libraries of PyTorch, or about 2 GB with the CPU version.
- 8 GB of memory is enough for the tutorials. Larger data need more: see [Choosing parameters](parameters.md#memory-time-and-gpu).

> **Do not run `pip install atlas`.** That name on PyPI belongs to an unrelated package. Install ATLAS from this repository.

## CPU

```bash
git clone https://github.com/nygctech/ATLAS.git
cd ATLAS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[tutorials]"
```

Check `python3 --version` first. If it is older than 3.11, install a newer Python (from [python.org](https://www.python.org/downloads/), conda or your system's package manager) and create the environment with it, for example `python3.12 -m venv .venv`.

`[tutorials]` adds scanpy, Matplotlib and Jupyter. Use `python -m pip install -e .` if you only need the package.

On Linux without a GPU, you can save about 4 GB by installing the CPU version of PyTorch first:

```bash
python -m pip install "torch>=2.13,<2.16" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[tutorials]"
```

Check the installation. The first run can take up to a minute, because Python loads PyTorch for the first time; later runs take a few seconds:

```bash
python -c "
import numpy as np
from atlas import ATLASCounts
x, y = np.meshgrid(np.arange(20), np.arange(20))
counts = np.random.default_rng(0).poisson(2, (400, 50))
model = ATLASCounts(n_topics=2, min_steps=50, max_steps=50).fit(counts, np.c_[x.ravel(), y.ravel()])
print('ATLAS works:', model.theta_.shape)
"
```

It should end with `ATLAS works: (400, 2)`.

These messages are harmless:

- `torch.jit.script is deprecated`, when ATLAS is imported;
- `BuildBackendWarning: Editable installation`, during `pip install -e`;
- `Kernel is running over TCP without encryption`, when a notebook is run from the command line.

## GPU

ATLAS uses NVIDIA GPUs through CUDA. You need a working NVIDIA driver (`nvidia-smi` shows the card). PyTorch brings its own CUDA libraries.

On Linux, the CPU instructions above already install a PyTorch that can use the GPU. Check it:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The second value has to be `True`. Then pass `device="cuda"`:

```python
model = ATLASCounts(device="cuda", seed=0).fit(counts, xy)
print(model.device_)
```

If the value is `False` although `nvidia-smi` works, your driver may be too old for the CUDA version of this PyTorch. Install a build for an older CUDA version before ATLAS: choose it at [pytorch.org](https://pytorch.org/get-started/locally/), and keep PyTorch between 2.13 and 2.15.

Apple GPUs (`device="mps"`) are not supported.

## Exact versions

`requirements.txt` pins the 110 packages that were used to develop version 1.3.0 (PyTorch 2.14.1). Version 1.3.1 did not change it. Use it if you need that exact environment or if a newer package breaks the installation:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

To run the tutorials in this environment, also install `jupyterlab` and `nbconvert`.

## What was tested

All tests installed ATLAS into a new, empty environment, in December 2026. The package tests were run again with version 1.3.1 in every row. In each of them, fits of made-up tissues gave bit-identical results with versions 1.3.0 and 1.3.1.

| System | Python | Installation | PyTorch | Result |
|---|---|---|---|---|
| macOS 27.2, Apple M2, 16 GB | 3.11, 3.12, 3.13, 3.14 | `pip install` of the built package, or from the repository folder | 2.15.0 | installs in 2 to 4 min; all package tests pass |
| macOS 27.2, Apple M2, 16 GB | 3.12 | the same, with the PyTorch version given | 2.13.0 and 2.14.1 | all package tests pass |
| Ubuntu 22.04, Intel Xeon | 3.12 | CPU version of PyTorch, then `pip install -e` | 2.15.0 (CPU) | installs in 2 to 3 min (1.2 GB, or 1.8 GB with the tutorial packages); all package tests pass; CPU fit works |
| Ubuntu 24.04, NVIDIA RTX PRO 6000 Blackwell, driver 590.48 | 3.12 | `pip install` | 2.15.0 (CUDA 13.2) | installs in 1 to 2 min (6 GB); all package tests pass, including the two that need a GPU; fit on the GPU works |
| Ubuntu 22.04, Intel Xeon | 3.12 | `requirements.txt` | 2.14.1 | installs in 4 min (6.2 GB); all package tests pass; CPU fit works |
| any | 3.10 | | | **refused by `pip`**: ATLAS needs Python 3.11 or newer, because scikit-learn 1.9 does |
| any | 3.12 | | 2.16.0 | **refused by `pip`**: PyTorch Geometric 2.8.1 does not work with it |

The other packages in these tests were NumPy 2.4 to 2.5, SciPy 1.17 to 1.18, scikit-learn 1.9 to 1.10, PyTorch Geometric 2.8.1, scanpy 1.11 to 1.13 and anndata 0.12 to 0.14. The GPU fits of the manuscript used PyTorch 2.13.0 with CUDA 12.9.

Nothing else was tested. In particular, **Windows and Intel Macs are untested**.

## Common problems

| Message or symptom | Cause | Solution |
|---|---|---|
| `ATLAS could not load PyTorch Geometric with PyTorch 2.16` on `import atlas` (before 1.3.1: `module 'torch.jit' has no attribute 'script'`) | PyTorch 2.16 or newer, which PyTorch Geometric 2.8.1 does not support | `python -m pip install "torch>=2.13,<2.16"` |
| `TypeError` that names `_build_request_for_signature` when fitting | scikit-learn older than 1.9 | `python -m pip install "scikit-learn>=1.9"`; this needs Python 3.11 or newer |
| `No module named 'atlas.core'`, or `ATLASCounts` cannot be imported | the unrelated package `atlas` from PyPI | `python -m pip uninstall atlas`, then install from this repository |
| `No matching distribution found for scikit-learn>=1.9`, or `requires a different Python` | Python 3.10 or older | Create the environment with Python 3.11 or newer |
| `torch.cuda.is_available()` gives `False` | CPU build of PyTorch, or no working driver | Check `nvidia-smi`, then install the CUDA build |
| `CUDA out of memory` | too many locations or genes for the card | Use larger bins, fewer genes, or a card with more memory |
| `externally-managed-environment` | installing into the system Python | Create a virtual environment as shown above |

Still stuck? [Open an issue](https://github.com/nygctech/ATLAS/issues/new/choose) and use the installation form.

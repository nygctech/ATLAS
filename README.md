# ATLAS

*Adaptable Topic Modeling of Latent Anatomical Structures*

**ATLAS finds molecular programs in spatial transcriptomics data and maps how they mix across a tissue.**

One place in a tissue often carries more than one pattern of gene expression. A spot at the edge of the hippocampus, for example, contains RNA from neurons and from the white matter next to it. Methods that give each location one label hide this. ATLAS describes every location as a **mixture of programs**, and gives you:

- **Programs:** groups of genes that rise and fall together in the tissue.
- **Weights:** the share of each program at each location.
- **Domains:** areas with a similar mixture.
- **The number of programs,** estimated from the data.

ATLAS learns from raw counts and coordinates. It needs no reference atlas, cell-type labels or image. It works on Visium spots, Visium HD bins and single cells (MERFISH or segmented), and several sections can share one set of programs.

## Example: mouse brain

![Maps of six ATLAS programs in a coronal section of the mouse brain](docs/images/mouse_brain_programs.png)

Six of the 13 programs that ATLAS found in a public Visium section of the mouse brain, with the package defaults. Dark blue is a high weight; each map is scaled to its own maximum. Under each name are the four genes with the highest loading.

ATLAS saw only counts and spot positions. The anatomical names are ours, chosen from genes with a known place in the brain: ATLAS does not name programs. With a second random seed, four of these six programs came back almost unchanged and two changed more, which is why we recommend fitting several seeds. [Tutorial 2](tutorials/02_visium_mouse_brain.ipynb) reproduces this analysis in a few minutes on a laptop.

## Installation

You need Python 3.11 or newer (check with `python3 --version`).

```bash
git clone https://github.com/nygctech/ATLAS.git
cd ATLAS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[tutorials]"
```

Do not use `pip install atlas`: that is an unrelated package. The [installation guide](docs/installation.md) covers GPUs, tested versions and common problems.

## Minimal example

This makes a small tissue with three programs and finds them again. It takes about half a minute on a laptop.

```python
import numpy as np
from atlas import ATLASCounts

# a made-up tissue: 900 locations, 200 genes, three areas with 30 marker genes each
rng = np.random.default_rng(0)
x, y = np.meshgrid(np.arange(30), np.arange(30))
xy = np.column_stack([x.ravel(), y.ravel()])
area = xy[:, 0] // 10
rates = np.ones((3, 200))
for k in range(3):
    rates[k, 30 * k:30 * (k + 1)] = 5
counts = rng.poisson(rates[area])

# fit ATLAS; it estimates the number of programs
model = ATLASCounts(seed=0).fit(counts, xy)

print(model.n_topics_)                        # number of programs: 3
print(model.theta_[0].round(2))               # program weights at the first location, for example [0. 1. 0.]
print(np.argsort(-model.loadings_[0])[:10])   # ten genes with the highest loading in program 0
```

The ten genes should all come from one block of marker genes: 0 to 29, 30 to 59 or 60 to 89. Which program gets which number is arbitrary.

With an AnnData object from scanpy, use `ATLASCounts(seed=0).fit(adata.X, adata.obsm["spatial"])`, as long as `adata.X` holds raw counts.

## Inputs and outputs

| Input | Shape | Content |
|---|---|---|
| `counts` (argument `X`) | locations × genes | **raw** counts, NumPy array or SciPy sparse matrix. Do not normalise. |
| `xy` (argument `locs`) | locations × 2 | x and y in pixels or µm, in the same order as `counts` |

| Output | Shape | Content |
|---|---|---|
| `model.theta_` | locations × programs | weights; each row sums to 1 |
| `model.loadings_` | programs × genes | positive where a gene is above its tissue average; 0 for genes that were not fitted |
| `model.labels_` | locations | domain of each location |
| `model.n_topics_` | one number | number of programs |

ATLAS fits the 500 most variable genes unless you change `n_genes`. Program numbers are arbitrary, and domain 3 is not program 3.

The code uses the words of topic models: a program is a *topic* (`n_topics`), and a neighbourhood is a *document* (`doc_size`). The [documentation index](docs/README.md) has a list of terms.

Weights are shares of a rebuilt expression profile, **not cell-type fractions**. Read [Interpreting the results](docs/interpretation.md) before you draw conclusions. The [API reference](docs/api.md) lists every parameter and attribute.

## Choosing the neighbourhood size

ATLAS averages each location with its neighbours. It recognises the layout from the coordinates:

| Data | Layout | `doc_size="one_hop"` (default) | `doc_size="two_hop"` |
|---|---|---|---|
| Visium spots | hexagonal | 7 locations | 19 |
| Visium HD bins | square | 9 | 25 |
| Cells (MERFISH, segmented) | irregular | 7 | 19 |

Start with one hop. It keeps narrow layers and sharp borders. Two hops suppress noise when counts are low, but blur small structures. Fit both and report what holds in both. [Choosing parameters](docs/parameters.md) explains this and the other settings, and separates package defaults from what the manuscript used.

## Several sections

Put the sections in one matrix and fit them together. Each program then has the same meaning in all of them.

ATLAS does not know about sections, so **their coordinates must not overlap**:

```python
# counts_a, counts_b: raw counts of two sections with the same genes in the same order
# xy_a, xy_b: their coordinates
counts = np.vstack([counts_a, counts_b])    # scipy.sparse.vstack for sparse matrices
xy = np.vstack([xy_a, xy_b]).astype(float)
section = np.repeat(["a", "b"], [len(xy_a), len(xy_b)])

# move each section along x, further than any section is wide
width = np.ptp(xy, axis=0).max()
for i, name in enumerate(np.unique(section)):
    xy[section == name, 0] += 3 * width * i

model = ATLASCounts(seed=0).fit(counts, xy)
```

ATLAS does not correct batch effects. [Multiple tissue sections](docs/multiple_sections.md) has a checked version of this code and explains the limits.

## CPU and GPU

A CPU is enough for a Visium section. Above about 100,000 locations, use an NVIDIA GPU:

```python
ATLASCounts(seed=0, n_jobs=2)         # CPU; fits two candidate numbers of programs at a time
ATLASCounts(seed=0, device="cuda")    # GPU
```

Estimating the number of programs for the mouse-brain section above (2,702 spots) took 4 minutes on a laptop (Apple M2) and 1.5 minutes on an NVIDIA RTX PRO 6000 GPU. A GPU uses other random numbers than a CPU, so the two results are not identical: in this test the GPU fit found 15 programs and the CPU fit 13.

## Tutorials

| Tutorial | Data | Time on a laptop (Apple M2) |
|---|---|---|
| [1. Getting started](tutorials/01_getting_started.ipynb) | made-up tissue with known programs | 2 min |
| [2. Mouse brain, Visium](tutorials/02_visium_mouse_brain.ipynb) | public 10x section, 30 MB download | 5 min |
| [3. Several tissue sections](tutorials/03_multiple_sections.ipynb) | two public 10x sections, 60 MB download | 9 to 10 min |

All pages are listed in the [documentation index](docs/README.md). [REPRODUCIBILITY.md](REPRODUCIBILITY.md) says where to download the public data of the manuscript and which settings its fits used.

## Citation and licence

The ATLAS manuscript is in preparation; its reference will be added here. Until then, cite the software with the details in [CITATION.cff](CITATION.cff).

ATLAS is distributed under the [MIT License](LICENSE). Changes are in the [changelog](CHANGELOG.md), and [CONTRIBUTING.md](CONTRIBUTING.md) explains how to report a problem or propose a change.

## Contact

For problems with the package, open an [issue](https://github.com/nygctech/ATLAS/issues). For other questions about ATLAS, write to Sanja Vicković (sv2701@columbia.edu).

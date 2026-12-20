# Reproducing the manuscript

This page is for readers who want to repeat analyses of the ATLAS manuscript. To analyse your own data, start with the [README](README.md).

## What is available

| | Available? | Where |
|---|---|---|
| ATLAS package | yes | this repository |
| Input data | yes, all public | from the original providers: see [Public data](#public-data) |
| Data needed to reproduce the figures | **at publication** | Zenodo, [doi:10.5281/zenodo.25411847](https://doi.org/10.5281/zenodo.25411847). The record becomes public when the manuscript is published. The data are not in this repository. |
| Analysis and figure scripts of the manuscript | **at publication** | the same Zenodo record |

There are two ways to reproduce a result. Until the Zenodo record is public, only the second is open to you:

| | What it does | Possible? |
|---|---|---|
| **Redraw a figure from stored results** | reads the stored fits and draws or tabulates them | **After publication**, with the files of the Zenodo record. |
| **Refit the model** | downloads the public data and runs ATLAS again | **Yes**, with the [settings below](#refitting-with-the-settings-of-the-manuscript). A refit gives close but not identical numbers: see [Known limitations](#known-limitations). |

The [tutorials](tutorials/README.md) are the quickest check that ATLAS works on your computer. Tutorial 2 fits the 10x mouse-brain Visium dataset of the manuscript with the package defaults.

## Software

The manuscript names ATLAS version 1.3.1, the first version in this repository, and its Methods section gives the software used for each analysis. Version 1.3.1 fits exactly as version 1.3.0 (commit fac2457 of the authors' development repository, which is not public): with valid input, every output was bit-identical in the tests of the release. It adds checks of the coordinates. [Installation](docs/installation.md) gives the commands. `requirements.txt` pins the exact versions of the development environment. It is not the environment of the manuscript fits, which the table below gives.

| Purpose | Python | Main versions |
|---|---|---|
| ATLAS fits on a CPU | 3.12.15 | PyTorch 2.13.0, PyTorch Geometric 2.8.1, NumPy 2.4.6, SciPy 1.18.1, scikit-learn 1.9.0, scanpy 1.12.2, anndata 0.12.5, pandas 3.0.5 |
| ATLAS fits on a GPU | 3.12.15 | the same, with PyTorch 2.13.0 for CUDA 12.9 |

## Public data

Download each dataset from its provider. Each provider's terms of use apply.

| Data | Where to download | Access |
|---|---|---|
| Mouse brain, Visium | 10x Genomics, dataset `V1_Adult_Mouse_Brain`: [count matrix](https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Adult_Mouse_Brain/V1_Adult_Mouse_Brain_filtered_feature_bc_matrix.h5) and [spot positions](https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Adult_Mouse_Brain/V1_Adult_Mouse_Brain_spatial.tar.gz). The manuscript used the copy of this dataset that Squidpy distributes. A second section, `V1_Mouse_Brain_Sagittal_Anterior` ([count matrix](https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5)), was used only for the comparison with simulated tissues (Extended Data Fig. 2b-d). | open |
| Mouse brain, Visium HD (FFPE) | 10x Genomics, dataset `Visium_HD_Mouse_Brain`, Space Ranger 3.0.0. File addresses start with `https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Mouse_Brain/Visium_HD_Mouse_Brain_`; the 10x page of the dataset lists the files. | open |
| Mouse brain, MERFISH, nine sections | Vizgen MERFISH Mouse Brain Receptor Map, data release V1.0 (May 2021): [request page](https://info.vizgen.com/mouse-brain-map). The files are in Google Cloud Storage under `gs://public-datasets-vizgen-merfish/datasets/mouse_brain_map/BrainReceptorShowcase/`. | needs a Google account: the storage refuses anonymous downloads |
| Mouse cell types, atlases and anatomy | Allen Brain Cell Atlas, `https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/`: `WMB-taxonomy` (20231215), MapMyCells statistics `precomputed_stats_ABC_revision_230821.h5` (20240831), `WMB-10Xv3` (20230630), `Zhuang-ABCA-1` to `Zhuang-ABCA-3` (cell metadata 20241115, CCF coordinates 20230830), `Allen-CCF-2020` | open |
| Mouse brain, in situ hybridization | Allen Mouse Brain Atlas, experiments [72119628](https://mouse.brain-map.org/experiment/show/72119628) (*Adra1d*) and [79591723](https://mouse.brain-map.org/experiment/show/79591723) (*Grm1*), used in Fig. 5e. Section images download from `https://api.brain-map.org/api/v2/section_image_download/<image id>`. | open |
| Colorectal cancer, Visium HD, five sections, and the Flex single-cell reference | GEO [GSE280318](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280318): Visium HD samples GSM8594567 to GSM8594571; Flex filtered count matrices (`*_count_filtered_feature_bc_matrix.h5`, 32 files) of samples GSM8594533 to GSM8594544. Tumour periphery and cell-type estimates for each bin, and the cell annotation of the Flex reference (`MetaData/SingleCell_MetaData.csv.gz`): [10XGenomics/HumanColonCancer_VisiumHD](https://github.com/10XGenomics/HumanColonCancer_VisiumHD), commit `df5801c`. | open |
| Colorectal cancer, single-cell cohort, 62 patients | GEO [GSE178341](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE178341): count matrix and published cell annotation | open |
| Colorectal cancer, Visium, 14 sections from seven patients, with pathologist annotation | Zenodo [doi:10.5281/zenodo.7551712](https://doi.org/10.5281/zenodo.7551712) | open |
| Human prefrontal cortex, Visium, 12 sections with layer annotations | [spatialLIBD](http://research.libd.org/spatialLIBD/) | open |
| Human cortex, layer markers | Allen Institute, [Human Multiple Cortical Areas SMART-seq](https://portal.brain-map.org/atlases-and-data/rnaseq/human-multiple-cortical-areas-smart-seq) | open |

Two examples. The 10x server refuses some automatic downloaders, so use `curl`:

```bash
# Mouse brain, Visium: the count matrix (21 MB)
curl -fLO https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Adult_Mouse_Brain/V1_Adult_Mouse_Brain_filtered_feature_bc_matrix.h5
shasum -a 256 V1_Adult_Mouse_Brain_filtered_feature_bc_matrix.h5
# eb78379e02dcf48036abf05b67233e73ecb0d880787feb82f76ff16f6ce01eb3

# Colorectal cancer: the bin positions of one section
curl -fLO https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8594nnn/GSM8594567/suppl/GSM8594567_P1CRC_tissue_positions.parquet.gz
shasum -a 256 GSM8594567_P1CRC_tissue_positions.parquet.gz
# abbbd79cbc05533782578b2293df5c4e932d09642e535b9f23cb92f4243d6801
```

[Tutorial 2](tutorials/02_visium_mouse_brain.ipynb) downloads the mouse-brain Visium section, checks it and loads it. Use it as the pattern for the other 10x datasets.

## Refitting with the settings of the manuscript

ATLAS takes raw counts and coordinates. It selects genes and scales the data itself, so the defaults need no preprocessing ([inputs](README.md#inputs-and-outputs)). The manuscript selected genes before the fit: for Visium, Visium HD and the colorectal sections it kept genes with at least 5 counts and then 2,000 highly variable genes (scanpy, `seurat_v3`), and ATLAS fitted 500 of these. MERFISH used the whole gene panel. The Methods section of the manuscript describes these steps for each analysis. In the code below, `counts` holds the raw counts of the selected genes.

```python
from atlas import ATLASCounts

# one hop, K estimated: the package defaults
model = ATLASCounts(seed=0).fit(counts, xy)

# two hops, K estimated
model = ATLASCounts(doc_size="two_hop", learn_rate=1e-3, min_steps=4000, lr_hold=1500, lr_half=500, seed=0).fit(counts, xy)
```

- The MERFISH fits also used `input_clip=10`.
- A joint fit of several sections needs the sections placed apart: see [Analysing several sections](docs/multiple_sections.md).
- The largest fits ran on a GPU (`device="cuda"`): see the table below.

These settings describe the manuscript. They are not general advice: see [Choosing parameters](docs/parameters.md).

### Hardware and time

| Fit | Hardware | Time for one fit |
|---|---|---|
| Visium HD cells, 42,000 locations, K = 13 | 4 CPU cores | 15 min |
| Visium HD 16 µm, 99,000 bins, K = 13 | 4 CPU cores | 40 min |
| Visium HD 8 µm, 393,000 bins, K = 13 | 4 CPU cores | 2.6 h |
| Visium HD 8 µm, 393,543 bins, K estimated | one GPU, NVIDIA L40S or RTX PRO 6000 Blackwell | 17 to 32 min |
| Nine MERFISH sections, 734,696 cells, K estimated | one NVIDIA RTX PRO 6000 Blackwell | 47 min; 11 GB GPU memory |

For the small Visium section, the [tutorials](tutorials/README.md) give times measured on a laptop.

## Known limitations

- **A refit does not repeat a fit exactly.** Numbers change in the last digits, and sometimes the number of programs changes, with the processor type, the number of threads, a CPU against a GPU, and the versions of PyTorch and scikit-learn. [Random seeds and reproducibility](docs/parameters.md#random-seeds-and-reproducibility) says what to expect.
- **The data needed to reproduce the figures become public only at publication** (Zenodo, [doi:10.5281/zenodo.25411847](https://doi.org/10.5281/zenodo.25411847)). Until then, the figures and tables cannot be redrawn without refitting, and the simulation benchmark cannot be repeated on the same simulated tissues.
- **The MERFISH data need a Google account.** We cannot redistribute them.
- **GPU driver versions were not recorded** for the fits of the manuscript. Run times depend on the card and the computer.
- **One annotation of the colorectal sections is not released.** No reported result needs it.

# Changelog

Dates are those of the release. Each entry says how to get the earlier behaviour where results change.

## 1.3.1 (18 December 2026)

**Fits do not change.** With valid input, every output is bit-identical to 1.3.0. This version checks the coordinates, installs with dependency limits that work, changes the licence and adds the documentation.

**Licence**

- Changed from Apache 2.0 to MIT. See `LICENSE`.

**Coordinates (`ATLASCounts.fit`)**

- More than two coordinate columns are now an error. Version 1.3.0 used the first two with a warning, so `(section, x, y)` was read with the section number as x. There is no way back to that behaviour: pass x and y only, and [place several sections apart](docs/multiple_sections.md).
- Missing or infinite coordinates, text, complex numbers and true/false values are errors with a message that names the problem. Before, they failed inside another library or were fitted.
- New warning when locations share their coordinates, as sections laid on top of each other do.
- A square grid at even positions (for example 8-µm bins at 0, 8, 16, …) is no longer reported as Visium array indices.

**Installation**

- `import atlas` with PyTorch 2.16 now stops with a message that says which versions to install.
- A package test that used a Linux-only function now also runs on macOS.
- The automatic tests also install ATLAS as the documentation says, with Python 3.11 to 3.14.

**Documentation and packaging**

- New README, documentation in `docs/`, three tutorials, `REPRODUCIBILITY.md`, `CITATION.cff` and `CONTRIBUTING.md`.
- Package metadata moved from `setup.py` to `pyproject.toml`.
- Dependency limits now match what works:
  - Python 3.11 or newer. Version 1.3.0 allowed 3.10, where fitting fails because scikit-learn 1.9 is not available.
  - scikit-learn 1.9 or newer.
  - PyTorch from 2.13 to below 2.16. PyTorch 2.16 removed a function that PyTorch Geometric 2.8.1 needs, so `import atlas` fails.
- `requirements.txt` saved as plain text (it was UTF-16). The pinned versions are unchanged.
- The development folders `benchmarks/`, `notebooks/` and `reports/` are not part of the public repository.
- `REPRODUCIBILITY.md` says where to download the public data of the manuscript and which settings its fits used.

## 1.3.0 (4 December 2026)

**Warm start (changes results).** Every fit first learns a k-means grouping of its own input, then trains without it. This gives different seeds a common start.

- New parameters `warm_start=10`, `warm_passes`, `warm_pcs=50`, `warm_seed=0`; new attributes `warm_labels_` and `warm_taught_`; new functions `warm_scores` and `warm_labels`.
- All K programs are present from the first pass: `grow_every` is now 0 (before: 25).
- Fit of 1.2.0: `ATLASCounts(warm_start=0, grow_every=25)`.

**Other changes**

- `input_clip` limits scaled expression before averaging. Off by default.
- `n_jobs` fits several values of K at the same time, with the same result as one at a time.
- `device` selects a CPU or an NVIDIA GPU. GPU numbers differ from CPU numbers.
- On a CPU, the first fit of a process is preceded by a discarded fit of three passes. Before, the first fit of a process with several threads could differ slightly from later ones.

## 1.2.0 (1 December 2026)

**Domain labels (changes `labels_`, not the programs).** Domains are now k-means groups of the square root of the program weights.

- Labels of 1.0 and 1.1: `label_rule='loadings'`, also kept in `labels_loadings_`.
- New function `mixture_labels`.
- A fit that diverges raises `FloatingPointError`. Impossible values of `n_topics` raise `ValueError`.
- Warnings for extra coordinate columns and for Visium `array_row` and `array_col`. New function `looks_like_visium_indices`.

## 1.1.0 (30 November 2026)

**Neighbourhood (changes results).** The size is read from the layout of the coordinates: 7 locations on a hexagonal grid, 9 on a square grid, 7 for cells. Before, it was 8 everywhere.

- `doc_size='two_hop'` gives 19, 25 and 19.
- `kld_reference` keeps the balance of the loss when the neighbourhood size changes.
- New functions `grid_layout` and `neighbourhood_size`; new attributes `doc_size_`, `layout_` and `kld_scale_`.
- Fit of 1.0: `ATLASCounts(doc_size=8, kld_reference=None, label_rule='loadings', warm_start=0, grow_every=25)`.

## 1.0.3 (29 November 2026)

- Neighbourhood averaging of large data runs in blocks and needs less memory. Results are the same.

## 1.0.2 (29 November 2026)

- Sparse matrices stay sparse until the genes are chosen. Results are the same.

## 1.0.1 (29 November 2026)

- Labelling no longer needs memory that grows with the square of the number of locations. Labels are the same.

## 1.0.0 (27 November 2026)

- New class `ATLASCounts` for count data. It selects and scales genes, estimates K from separate fits, and lowers the learning rate during training.
- New functions `fall_rule_k`, `decayed_learning_rate` and `top_variable_genes`.

## 0.0.1

- The class `ATLAS`.

# API reference

Version 1.3.1. All public names are imported from `atlas`:

```python
from atlas import ATLASCounts
```

**Use `ATLASCounts`.** It is the interface for all new analyses and the one described in the manuscript. The older class `ATLAS` stays in the package for old code; see [the comparison](#the-older-class-atlas).

Symbols: *N* locations (spots, bins or cells), *G* genes in your matrix, *K* programs.

- [ATLASCounts](#atlascounts)
  - [fit](#fit) · [Parameters](#parameters) · [Fitted attributes](#fitted-attributes) · [Saving a fit](#saving-a-fit) · [Errors and warnings](#errors-and-warnings)
- [Helper functions](#helper-functions)
- [The older class `ATLAS`](#the-older-class-atlas)

## ATLASCounts

```python
ATLASCounts(n_topics=None, *, k_max=30, fall_cutoff=0.0075, n_genes=500, doc_size='one_hop', ...)
```

A scikit-learn style estimator. All parameters except `n_topics` are passed by name. `get_params`, `set_params` and `sklearn.base.clone` work.

### fit

```python
model.fit(X, locs)            # returns the fitted model
model.fit_predict(X, locs)    # fits and returns labels_
```

| Argument | Type | Shape | Content |
|---|---|---|---|
| `X` | NumPy array or SciPy sparse matrix | (N, G) | raw counts, locations in rows. Not an `AnnData` object: pass `adata.X`. |
| `locs` | array, nested list or DataFrame | (N, 2) | x and y of each location, in the same order as `X`, in pixels or µm. Exactly two columns of numbers, none missing or infinite; anything else is an error. |

There is no `predict` or `transform`: weights exist only for the locations that were fitted.

### Parameters

**Programs and input**

| Parameter | Default | Meaning |
|---|---|---|
| `n_topics` | `None` | Number of programs K. `None` estimates it. |
| `k_max` | `30` | Largest K tried when K is estimated. |
| `fall_cutoff` | `0.0075` | Stop at the first K for which one more program lowers the error by less than this share. |
| `n_genes` | `500` | Number of most variable genes to fit. `None` fits all genes. |
| `input_clip` | `None` | Limit scaled expression to ±this value before averaging. |
| `doc_size` | `'one_hop'` | Neighbourhood: `'one_hop'`, `'two_hop'`, or a number of nearest locations that includes the location itself. |
| `seed` | `0` | Seed of the model. The same seed is used at every K. |

**Computing**

| Parameter | Default | Meaning |
|---|---|---|
| `device` | `'cpu'` | `'cpu'`, `'cuda'`, `'cuda:<n>'` or `'auto'`. Other PyTorch devices, such as Apple `'mps'`, are not supported, although they are not rejected. |
| `n_jobs` | `1` | Number of values of K fitted at the same time. Not used when K is given. |
| `verbosity` | `0` | `1` shows a progress bar for each fit. |

**Warm start**

| Parameter | Default | Meaning |
|---|---|---|
| `warm_start` | `10.0` | Strength of the k-means guidance at the start. `0` turns it off. |
| `warm_passes` | `None` | Passes with guidance. `None` uses `lr_hold`. |
| `warm_pcs` | `50` | Principal components used for the k-means. |
| `warm_seed` | `0` | Seed of the components and the k-means. |

**Training** (change only with a reason)

| Parameter | Default | Meaning |
|---|---|---|
| `learn_rate` | `0.01` | Starting learning rate. |
| `lr_decay` | `True` | Lower the learning rate during training. |
| `lr_hold` | `150` | Passes before the learning rate starts to fall. |
| `lr_half` | `250.0` | Passes in which the learning rate halves. |
| `lr_floor` | `0.0001` | Lowest learning rate. |
| `min_steps` | `2000` | Passes after the last program was added before the fit ends. |
| `max_steps` | `10000` | Upper limit of passes. |
| `grow_every` | `0` | `0` starts with all K programs. A positive number adds one program after that many passes and needs `warm_start=0`. |
| `channels` | `(128, 32)` | Widths of the encoder layers. |
| `kld_scale` | `0.3` | Weight of the penalty on the latent values. |
| `kld_reference` | `8` | Neighbourhood size at which `kld_scale` applies. `None` turns the scaling off. |

**Domain labels** (do not affect programs or weights)

| Parameter | Default | Meaning |
|---|---|---|
| `label_rule` | `'mixture'` | `'mixture'`: k-means on the square root of the weights. `'loadings'`: the rule of versions 1.0 and 1.1. |
| `label_n_init` | `10` | Starts of the k-means. |
| `label_seed` | `0` | Seed of the k-means. |

### Fitted attributes

**Main results**

| Attribute | Type and shape | Meaning |
|---|---|---|
| `theta_` | float32 (N, K) | Program weights. At least 0; each row sums to 1. |
| `loadings_` | float32 (K, G) | Gene loadings in scaled expression. Columns follow your genes. Genes that were not fitted are 0. |
| `labels_` | int64 (N,) | Domain of each location, 0 to K − 1. **The numbers do not match the program numbers.** |
| `n_topics_` | int | K of the returned fit. |
| `genes_` | int64 (number fitted,) | Column numbers of the fitted genes. |

**Choice of K and fit quality**

| Attribute | Type and shape | Meaning |
|---|---|---|
| `errors_` | list of float | Reconstruction error at K = 1, 2, …. With a given K: one value. |
| `falls_` | list of float | Relative gain from K to K + 1. One shorter than `errors_`; empty with a given K. |
| `reconstruction_error_` | float | Error of the returned fit. |
| `n_passes_` | int | Passes of the returned fit. |
| `loss_log_`, `topic_log_` | lists | Loss and number of programs per pass. |

**What was used**

| Attribute | Type and shape | Meaning |
|---|---|---|
| `doc_size_` | int | Neighbourhood size, with the location itself. |
| `layout_` | str or None | `'hexagonal'`, `'square'` or `'irregular'`. `None` if `doc_size` was a number. |
| `kld_scale_` | float | Penalty weight after scaling to the neighbourhood. |
| `device_` | str | Device of the fit. |
| `warm_labels_` | int64 (N,) or None | k-means groups of the warm start. |
| `warm_taught_` | float or None | Share of locations that matched their group at the end of the warm start. |
| `labels_loadings_` | int64 (N,) | Domains by the rule of versions 1.0 and 1.1. |
| `model_` | PyTorch module | The trained network. Its methods are internal and may change. |

### Saving a fit

`ATLASCounts` has no save method. Store the arrays, for example in an AnnData object:

```python
adata.obsm["atlas_weights"] = model.theta_
adata.varm["atlas_loadings"] = model.loadings_.T
adata.obs["atlas_domain"] = model.labels_.astype(str)
adata.uns["atlas"] = {"n_topics": model.n_topics_, "errors": model.errors_, "seed": model.seed}
adata.write_h5ad("atlas_result.h5ad")
```

`joblib.dump(model, path)` keeps the whole model. It depends on the installed versions, and loading a file of this type can run code, so open only files you trust.

### Errors and warnings

| Message (shortened) | Cause | What to do |
|---|---|---|
| `X has to be (n_spots, n_genes) with one row of locs per spot` | Different numbers of rows, or genes in rows | Transpose `X`, or select the same locations in both. |
| `X has to hold counts (no negative values)` | Scaled data | Pass raw counts. |
| `Input X contains NaN` | Missing values in `X` | Replace or remove them. |
| `setting an array element with a sequence` | An `AnnData` object was passed | Pass `adata.X`. |
| `locs has to be (n_spots, 2): x, y` | Fewer than two coordinate columns | Pass x and y. |
| `locs has 3 columns; ATLASCounts needs exactly two: x, y` | Often `(section, x, y)`, or a z column | Pass x and y only, and [place the sections apart](multiple_sections.md). Before 1.3.1 this was a warning, and the first two columns were used. |
| `locs has … spot(s) with a missing or infinite coordinate` | Locations without a position | Remove these locations from `X` and `locs`. |
| `locs has to hold numbers` or `locs has to hold real numbers` | Text, complex numbers or true/false values | Pass numbers. |
| Warning: `… spots share their coordinates with another spot` | Often sections laid on top of each other | [Place the sections apart](multiple_sections.md). Locations at the same place are averaged together. |
| Warning: `the coordinates look like Visium array_row / array_col indices` | Grid numbers in place of positions | Pass pixel positions. Otherwise 9 neighbours are used in place of 7. |
| `n_topics (…) is larger than the number of spots` | K too large | Lower `n_topics`. |
| `warm_start is the strength of the teaching` | `warm_start=True` or `False` | Pass a number, or `0` for off. |
| `the warm start needs all K topics from the first pass` | `grow_every` above 0 with a warm start | Set `warm_start=0` as well, or leave both at their defaults. |
| `device 'cuda' was asked for, but torch finds no GPU` | No GPU, or a CPU build of PyTorch | See [Installation](installation.md#gpu). |
| `FloatingPointError: the fit with K = … diverged` | Training became unstable | Try `input_clip=10`, another seed, or a lower `learn_rate`. |

Two mistakes give **no message**: log-normalised values in place of counts, and sections that overlap in space.

## Helper functions

`fit` calls these itself. They are useful for checks.

| Function | Returns | Use |
|---|---|---|
| `grid_layout(locs)` | `(layout, square signal, hexagonal signal)` | See how a layout is read. A grid needs a signal of at least 0.3. |
| `neighbourhood_size(locs, hops=1)` | `(size, layout)` | See how many locations one or two hops hold. |
| `looks_like_visium_indices(locs)` | bool | Detect `array_row` and `array_col`. |
| `top_variable_genes(counts, n)` | int64 (n,) | The genes that `fit` would choose. |
| `mixture_labels(theta, n_clusters=None, n_init=10, random_state=0)` | int64 (N,) | Make domains from weights, also with another number of groups. |
| `fall_rule_k(errors, cutoff)` | int or None | Apply another cut-off to stored `errors_`. |
| `decayed_learning_rate(topic_log, lr, hold, half, floor)` | float | Learning rate of the next pass. |
| `input_variance(x, locs, doc_size)` | float | Total variance of the averaged input (PyTorch tensors). |
| `warm_scores(data, n_pcs=50, seed=0)` | array (N, n_pcs) | Principal components for the warm start. |
| `warm_labels(scores, k, seed=0)` | int64 (N,) | k-means groups for the warm start. |

`fall_rule_k` only sees the fits that were made. A lower cut-off than the one used in the fit often needs more fits, and then returns `None`.

## The older class `ATLAS`

`ATLAS` is the original, general class. It is kept unchanged so that old code still runs. Do not use it for new analyses of count data.

| | `ATLASCounts` (use this) | `ATLAS` (older) |
|---|---|---|
| Input | raw counts, dense or sparse | dense, already scaled PyTorch tensor |
| Gene selection and scaling | built in | none; done by you |
| Coordinates | x, y of locations in one space | x, y, or section, x, y with neighbours kept within a section |
| Neighbourhood | read from the layout (7 to 25) | `doc_size=16` nearest |
| Default K | separate fits and a stopping rule | programs added during one training run |
| Programs trained | K | K + 1, of which K are reported |
| Learning rate | falls during training | constant |
| Program weights after the fit | `theta_` | not provided |
| Gene loadings after the fit | `loadings_` | not provided |
| Domain labels | k-means on the weights, NumPy array | best matching program, PyTorch tensor |

Known behaviour of `ATLAS` in version 1.3.1:

- `fit` always runs 10,000 steps unless you set `n_steps`. The early stop controlled by `min_steps` is never reached.
- Only `verbosity=1` works. Other values raise `UnboundLocalError`.
- NumPy arrays raise `AttributeError`. Pass PyTorch tensors.

These are described here and were not changed, because results made with the class depend on it.

The class accepts `(section, x, y)`. `ATLASCounts` does not, and stops with an error. When you move old code, follow [Multiple tissue sections](multiple_sections.md).

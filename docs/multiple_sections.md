# Multiple tissue sections

Fitting sections together gives every program one identity across all of them. Program 3 then means the same thing in each section, and its weight can be compared between samples. The sections do not need to be aligned, and they can differ in shape and size.

`ATLASCounts` has no argument for the section. It sees one matrix and one set of coordinates, so **you have to keep the sections apart in space**. If two sections overlap in their coordinates, ATLAS averages expression across them.

> **Do not pass `(section, x, y)`.** `ATLASCounts` takes exactly two columns, x and y, and stops with an error otherwise. The three-column format belongs to the older class `ATLAS`. Up to version 1.3.0, `ATLASCounts` used the first two columns and only showed a warning, so the section number was read as x.

`fit` warns when locations share their coordinates, as two sections with the same grid do when they are not placed apart. It cannot see sections that overlap without sharing exact positions, so run the check in step 2 in every case.

## 1. Use the same genes in the same order

Concatenate the raw counts of the sections, one row per location, with identical gene columns. The examples on this page use one AnnData object, `adata`, with

- raw counts in `adata.X`,
- coordinates in `adata.obsm["spatial"]`,
- the name of the section in `adata.obs["section"]`.

```python
import anndata as ad

# adata_a and adata_b: one AnnData object per section, with the same genes in the same order
adata = ad.concat({"A": adata_a, "B": adata_b}, label="section", index_unique="-")
```

To try the page without your own data, run [Tutorial 3](../tutorials/03_multiple_sections.ipynb) and load its result: `adata = ad.read_h5ad("tutorials/two_sections_result.h5ad")`.

## 2. Place the sections apart

```python
import numpy as np
from scipy.spatial import cKDTree


def place_sections(xy, section):
    """Put sections side by side, further apart than any two locations of one section."""
    xy, section = np.asarray(xy, dtype=float), np.asarray(section)
    names = list(dict.fromkeys(section))
    extent = max(np.ptp(xy[section == s], axis=0).max() for s in names)
    placed = np.empty_like(xy)
    for i, s in enumerate(names):
        at = section == s
        placed[at] = xy[at] - xy[at].min(axis=0) + [2.5 * extent * i, 0]
    return placed


def links_between_sections(xy, section, size):
    """Number of neighbour links that cross from one section to another (has to be 0)."""
    section = np.asarray(section)
    _, neighbours = cKDTree(xy).query(xy, k=size)
    return int((section[neighbours] != section[:, None]).sum())
```

The gap is at least 1.5 times the largest section, which is more than the longest distance within a section. No neighbourhood can cross it, as long as every section has at least as many locations as the neighbourhood (7 to 25).

All sections must use the same unit, for example pixels of the same scale or micrometres. Distances are only compared within a section, but the gap depends on the largest one.

## 3. Check before fitting

```python
from atlas import grid_layout, neighbourhood_size

xy = place_sections(adata.obsm["spatial"], adata.obs["section"])

for s in adata.obs["section"].unique():
    print(s, grid_layout(xy[adata.obs["section"] == s])[0])    # layout of each section

size, layout = neighbourhood_size(xy, hops=1)                  # what fit() will use
print(size, layout)
assert links_between_sections(xy, adata.obs["section"], size) == 0
```

`fit` reads one layout from all sections together. If square-grid sections are rotated against each other (45° is the worst case), their grid directions cancel and the layout is read as `'irregular'`, which gives 7 locations in place of 9. If the joint layout differs from that of the sections, pass the number yourself, for example `doc_size=9`.

Coordinates are stored in single precision. Keep them below about 10 million units. In our test with a spacing of 100 units, an offset of 100 million units changed every neighbourhood, and one of 10 million changed none.

## 4. Fit and compare

```python
from atlas import ATLASCounts

model = ATLASCounts(seed=0).fit(adata.X, xy)

# mean weight of each program in each section: rows are sections, columns are programs
shares = {s: model.theta_[adata.obs["section"] == s].mean(axis=0) for s in adata.obs["section"].unique()}
```

With the two sections of the tutorial (6,050 spots) and `n_jobs=2`, as in the tutorial, this fit takes 8 to 10 minutes on a laptop. [Tutorial 3](../tutorials/03_multiple_sections.ipynb) is a complete example.

## What a joint fit does not do

- **No batch correction.** Genes are selected and scaled over all sections together. A difference in staining, chemistry or depth between sections can become a program of its own. Be careful with a program found in one section only: check its genes before calling it biology.
- **No equal weighting of sections.** Every location counts the same, so a large section has more influence.
- **No replicate statistics.** Locations are not independent samples. Compare samples or patients with one value per sample, not one per spot.
- **Not always better than separate fits.** In the joint MERFISH analysis of the manuscript, agreement with anatomical regions rose while several other measures fell.

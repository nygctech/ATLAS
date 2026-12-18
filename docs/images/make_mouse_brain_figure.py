"""Draws docs/images/mouse_brain_programs.png from the result of tutorial 2.

Run tutorials/02_visium_mouse_brain.ipynb first, then, from the ATLAS folder:
    python docs/images/make_mouse_brain_figure.py
"""
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INK = "#333333"
# a gene with a known place in the mouse brain, and our name for the program in which it ranks highest
KNOWN = {"Lamp5": "Cortex", "Hpca": "Hippocampus", "Plp1": "White matter",
         "Prkcd": "Thalamus", "Nnat": "Hypothalamus", "Ttr": "Choroid plexus"}

adata = ad.read_h5ad(ROOT / "tutorials" / "mouse_brain_result.h5ad")
weights, loadings, xy = adata.obsm["atlas_weights"], adata.varm["atlas_loadings"].T, adata.obsm["spatial"]
rank = (-loadings).argsort(axis=1).argsort(axis=1)

fig, axes = plt.subplots(2, 3, figsize=(9, 6.6), layout="constrained")
used = []
for ax, (gene, name) in zip(axes.ravel(), KNOWN.items()):
    k = int(rank[:, adata.var_names.get_loc(gene)].argmin())
    used.append(k)
    top = adata.var_names[np.argsort(-loadings[k])[:4]]
    ax.scatter(xy[:, 0], xy[:, 1], c=weights[:, k], s=5.5, cmap="Blues", vmin=0, linewidths=0)
    ax.set_title(name, fontsize=12, color=INK, loc="left", pad=16)
    ax.text(0, 1.01, ", ".join(top), transform=ax.transAxes, fontsize=9, color=INK, style="italic")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
assert len(set(used)) == len(used), used
fig.savefig(ROOT / "docs" / "images" / "mouse_brain_programs.png", dpi=150, facecolor="white")
print("programs shown:", used, "of", weights.shape[1])

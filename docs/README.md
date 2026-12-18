# ATLAS documentation

| Page | Read it to |
|---|---|
| [Installation](installation.md) | install ATLAS on a CPU or GPU and solve common problems |
| [Choosing parameters](parameters.md) | decide on K, the neighbourhood, genes, seeds and hardware |
| [Multiple tissue sections](multiple_sections.md) | fit sections together without linking them in space |
| [Interpreting the results](interpretation.md) | understand programs, weights, loadings and domains, and their limits |
| [API reference](api.md) | look up parameters, attributes, shapes and errors |
| [Method](method.md) | read the model and the training procedure |

## Terms

| Term | In the code | Meaning |
|---|---|---|
| Location | row of `X` | a spot, a bin or a cell |
| Program | topic; `n_topics`, `n_topics_` | a pattern of gene expression that ATLAS found |
| K | `n_topics_` | the number of programs |
| Weight | `theta_` | the share of a program at a location; the weights of a location sum to 1 |
| Loading | `loadings_` | how far a gene is above or below its tissue average in a program |
| Domain | `labels_` | a group of locations with a similar mixture of programs |
| Neighbourhood | document; `doc_size`, `doc_size_` | a location and its nearest neighbours, which ATLAS averages before fitting |
| Hop | `'one_hop'`, `'two_hop'` | one hop is the ring of direct neighbours; two hops add the next ring |
| Fall | `falls_`, `fall_cutoff` | how much one more program lowers the reconstruction error, as a share of that error |
| Warm start | `warm_start` | guidance from a k-means grouping in the first passes of training |
| Pass | `min_steps`, `max_steps` | one training step over all locations |

The [tutorials](../tutorials/README.md) show complete analyses. [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) says where to download the public data of the manuscript and which settings its fits used.

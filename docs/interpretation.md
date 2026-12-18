# Interpreting the results

## The four results

| Result | Attribute | Meaning |
|---|---|---|
| Molecular programs | `loadings_` | which genes are high or low in each program |
| Program weights | `theta_` | how much each program contributes at each location |
| Domains | `labels_` | groups of locations with a similar mixture of programs |
| Number of programs | `n_topics_` | how many programs improved the fit enough to be kept |

## What is a molecular program?

A program is a pattern of gene expression that ATLAS uses to rebuild the expression of many neighbourhoods. It can reflect a cell type, several cell types that occur together, a cell state, a tissue layer or a technical effect. ATLAS does not know which. The name is yours to give, from the genes, the location and other evidence.

The number of programs depends on the data and the settings. It is the number that this rule supports: stop when one more program lowers the reconstruction error by less than 0.75%. It is not a count of the biological processes in the tissue.

## What do the weights mean?

The weights at one location are at least 0 and sum to 1. They say how the programs combine to rebuild the **average expression of the neighbourhood** around that location, not of the location alone.

Compare the weights of **one program between locations**. Be careful when you compare **two programs at one location**: a program with a low weight and large loadings can change expression as much as a program with a high weight. For the same reason, a program that never reaches a high weight is not unimportant. In the mouse-brain tutorial, seven of the thirteen programs stay below a weight of 0.3 everywhere. They were also the ones that changed most with a second seed, so interpret such programs with more care.

## Why are weights not cell-type fractions?

A weight of 0.4 does not mean that 40% of the cells belong to a cell type:

- A program need not match one cell type.
- The input is scaled per location and per gene. Large cells with much RNA, and genes with strong variation, count differently from cell numbers.
- Weights rebuild scaled expression. They were never fitted to cell counts.
- The weights describe the neighbourhood, which reaches beyond the location.

Weights can follow cell-type frequency closely. In one MERFISH section of the manuscript, three programs had correlations of 0.88 to 0.97 with the frequency of the matching cell class. A correlation is not a fraction, and it has to be checked in each dataset. For cell-type fractions, use a deconvolution method with a single-cell reference.

## How do I read gene loadings?

- Loadings are on the scale of the model input: counts per million over the fitted genes, then scaled to mean 0 and variance 1 per gene.
- They have a sign. **Positive** means higher than that gene's average in the tissue; **negative** means lower.
- Compare genes within a program by rank. A loading is not a fold change or a p-value.
- Genes that were not fitted have a loading of exactly 0. That means "not used", not "not expressed". With the default, 500 genes are fitted (`genes_`).
- **Do not compare the size of loadings between programs.** ATLAS rebuilds expression as weight × loading, so a program whose weights are low everywhere has large loadings. In the mouse-brain tutorial the highest loading is about 4 in the strongest programs and above 40 in others. To ask which program a gene belongs to, compare its rank within each program.
- A gene can rank high in several programs.

Confirm important genes in the raw counts. The [third tutorial](../tutorials/03_multiple_sections.ipynb) also computes weighted expression for genes that were not fitted.

## Programs and anatomical domains are different things

| | Program | Domain |
|---|---|---|
| Answers | What is expressed here, and how much of each pattern? | Which places look alike? |
| Form | a weight for every program at every location | one label per location |
| Attribute | `theta_` | `labels_` |

A domain is a group of locations with similar mixtures, found by k-means on the square root of the weights. One domain can contain several programs, and one program can occur in several domains. ATLAS makes as many domains as programs, but **domain 3 is not program 3**. For the strongest program at a location, use `model.theta_.argmax(axis=1)`.

Domains are not anatomy either. Compare them with a reference or with known markers before giving them anatomical names.

If you only need one label per location, clustering the neighbourhood-averaged expression with k-means can do as well. In the simulations of the manuscript it matched the regional accuracy of ATLAS when it was given the true number of regions.

## Why does a neighbourhood contain several programs?

- A Visium spot covers several cells.
- ATLAS averages each location with its neighbours, so a location near a border takes up expression from both sides.
- Cells of different types can be mixed throughout a tissue.
- One cell can carry several expression patterns at once.

Mixed weights are therefore expected near borders, even when every cell belongs to one clear type. A gradual change over one or two locations can come from the averaging alone. Do not read it as a biological gradient unless it is wider than the neighbourhood.

## Sequencing depth and neighbourhood size

**Low depth hides programs.** In simulated tissues with five programs, ATLAS found all five in every fit on easy and medium tissues. On hard tissues, where the programs resemble each other, the result depended on the depth:

| Counts per location | Fits that found 5 programs (of 50) |
|---|---|
| 100 | 0 |
| 300 | 25 |
| 1,000 | 50 |
| 3,000 | 50 |

When ATLAS missed programs, it merged similar ones. With 10 or 15 similar programs it usually found too few.

**A larger neighbourhood trades detail for signal.** In the 20 hard tissues with 100 or 300 counts, the median agreement with the true regions (adjusted Rand index) was 0.83 with two hops and 0.53 with one. The price is that narrow structures blur and mixtures near borders become more even. In the colorectal analysis of the manuscript, some patterns were found only with two hops and others more often with one.

So repeat the fit with the other neighbourhood, and report which conclusions hold in both. [Choosing parameters](parameters.md) has the details.

## Keep independent sections apart

Sections that overlap in their coordinates are averaged together. `fit` warns only when locations share exactly the same coordinates. Place the sections apart and check that no neighbourhood crosses from one to the next: [Multiple tissue sections](multiple_sections.md).

## Before you report a result

1. Fit several seeds. Check that the program comes back, and how `n_topics_` varies.
2. Repeat with the other neighbourhood size.
3. Look at the raw counts of the top genes.
4. Check whether a program follows depth, slide position or section instead of tissue.
5. Test the conclusion with data that were not used in the fit.

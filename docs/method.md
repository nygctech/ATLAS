# Method

This page describes the procedure of `ATLASCounts` in version 1.3.1. It fits in the same way as version 1.3.0. The code is in [`atlas/core/_counts.py`](../atlas/core/_counts.py).

## 1. Input

1. Keep the 500 genes with the largest variance of log(1 + counts per 10,000) (`n_genes`).
2. Scale each location to 1,000,000 counts over these genes.
3. Scale each gene to mean 0 and variance 1. A gene without variance becomes 0.
4. Optionally clip the values to $[-c, c]$ (`input_clip`).

This gives a vector $\mathbf{x}_i$ for each location $i$.

## 2. Neighbourhood average

$$\tilde{\mathbf{x}}_i = \frac{1}{|\mathcal{N}_i|} \sum_{j \in \mathcal{N}_i} \mathbf{x}_j$$

$\mathcal{N}_i$ holds the locations that count $i$ among their $m$ nearest, with $i$ itself included. Within a regular grid these are simply the $m$ nearest locations; at tissue edges and for cells the number can differ. The average is taken once.

ATLAS reads the layout from the directions between neighbouring locations, and sets $m$ from it:

| Layout | Typical data | `'one_hop'` | `'two_hop'` |
|---|---|---|---|
| `hexagonal` | Visium spots | 7 | 19 |
| `square` | Visium HD bins | 9 | 25 |
| `irregular` | segmented cells | 7 | 19 |

## 3. Model

An encoder with 128 hidden units turns $\tilde{\mathbf{x}}_i$ into a normal distribution over 32 latent values, with mean $\boldsymbol{\mu}_i$ and variance $\boldsymbol{\sigma}_i^2$. With $\mathbf{z}_i$ drawn from it, the program weights and the rebuilt expression are

$$\boldsymbol{\theta}_i = \mathrm{softmax}(\mathbf{D}\mathbf{z}_i), \qquad \hat{\mathbf{x}}_i = \sum_{k=1}^{K} \theta_{ik}\,\mathbf{w}_k .$$

$\mathbf{w}_k$ are the gene loadings of program $k$. Two small recurrent networks generate the rows of $\mathbf{D}$ and the program vectors behind $\mathbf{w}_k$, so their number of parameters does not depend on $K$. After training, $\boldsymbol{\mu}_i$ replaces $\mathbf{z}_i$.

## 4. Training

The loss is the reconstruction error plus a penalty on the latent values:

$$\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} \left[ \lVert \hat{\mathbf{x}}_i - \tilde{\mathbf{x}}_i \rVert^2 + \beta\,\mathrm{KL}\left(\mathcal{N}(\boldsymbol{\mu}_i, \boldsymbol{\sigma}_i^2) \,\Vert\, \mathcal{N}(0, I)\right) \right]$$

A larger neighbourhood lowers the variance of the input and with it the first term. To keep the balance, $\beta = 0.3\, S_m / S_8$, where $S_m$ is the total variance of the input averaged over $m$ locations (`kld_scale`, `kld_reference`).

All locations are used in every pass, with the Adam optimiser. The default is about 2,000 passes. The learning rate is 0.01 for 150 passes, then halves every 250 passes down to 0.0001.

**Warm start.** Fits from random networks differ between seeds. ATLAS therefore first groups the locations with k-means ($K$ groups, on 50 principal components of $\tilde{\mathbf{x}}$). During the first 150 passes the loss has an extra term that pulls the weights towards these groups:

$$\lambda_t \,\frac{1}{N} \sum_i -\log \theta_{i, c_i}, \qquad \lambda_t = 10\,(1 - t/150)$$

$c_i$ is the group of location $i$. The term then disappears, and the rest of the training can move away from the groups. The grouping does not depend on the model seed.

## 5. Number of programs

ATLAS fits $K = 1, 2, 3, \ldots$ separately and compares the reconstruction errors $E_K$. It chooses the first $K$ with

$$\frac{E_K - E_{K+1}}{E_{K+1}} < 0.0075 .$$

If this does not happen up to `k_max` = 30, it returns 30. Finding $K$ programs takes $K + 1$ fits.

The cut-off of 0.75% was calibrated on simulated tissues with five programs and one-hop neighbourhoods.

## 6. Domains

k-means with $K$ groups on $\sqrt{\boldsymbol{\theta}_i}$ gives one label per location. The square root makes distances between mixtures less dependent on the largest weight. This step does not change the programs or the weights.

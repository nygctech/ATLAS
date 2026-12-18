# Choosing parameters

Start with the defaults:

```python
model = ATLASCounts(seed=0).fit(counts, xy)
```

Three kinds of setting are easy to confuse, so this page keeps them apart:

- **Package default**: what you get if you pass nothing.
- **Manuscript**: what a particular analysis used. Some of these were chosen after results were seen, so they are a record and not advice.
- **Suggestion**: general guidance. It has not been proven best for your tissue.

## Decision table

| Decision | Package default | Manuscript | Suggestion |
|---|---|---|---|
| **K known or estimated** | estimated, up to 30 (`n_topics=None`) | estimated in the main analyses; also fixed for comparisons (19 or 23 for brain, 16 for joint MERFISH) | Estimate K first. Fix it to compare settings at the same K, or if you have outside evidence. If `n_topics_` equals `k_max`, no stopping point was found: raise `k_max`. |
| **One or two hops** | `doc_size='one_hop'` | both; see [below](#one-hop-or-two-hops) | Start with one hop. Repeat with two hops and compare, above all when counts are low. |
| **Visium** (55 µm spots) | hexagonal grid: 7 or 19 spots | one hop for the ranked comparison | Use pixel positions, not `array_row` and `array_col`. |
| **Visium HD** (bins) | square grid: 9 or 25 bins | two hops at 8 and 16 µm, with the longer training | The neighbourhood is narrow in µm: about 24 µm for 9 bins of 8 µm. Choose the bin size and hops together. |
| **MERFISH** | irregular layout: 7 or 19 cells | two hops, `input_clip=10` | Clip if a few cells have extreme counts. With a small gene panel, all or most genes are fitted. |
| **Segmented cells** | irregular layout: 7 or 19 cells | two hops, no clipping (Visium HD cells) | Remove empty and broken segments first. Try `input_clip=10` if training diverges. |
| **Genes** | 500 most variable genes of those you pass (`n_genes=500`) | 2,000 genes selected first (scanpy, `seurat_v3`), of which ATLAS fitted 500 | Pass raw counts of all genes after light filtering. Remove genes you do not want to drive programs *before* fitting. |
| **Warm start** | on, strength 10 (`warm_start=10`) | strength 10; switched off only for ablations | Keep it on. |
| **Seeds** | one fit, `seed=0` | 3 to 30 seeds on measured tissue | Fit at least 3 to 5 seeds before you interpret a program. |
| **Parallel fits** | `n_jobs=1` | not used for the reported timings | `n_jobs=2` to `4` speeds up the search for K if you have enough cores and memory. |
| **Device** | `device='cpu'` | CPU for small data, GPU for large data | A CPU is fine for a Visium section. Use a GPU above about 100,000 locations. |

## One hop or two hops

Each location is averaged with its neighbours before fitting. The number of neighbours decides how much detail is kept and how much noise is removed.

| | One hop | Two hops |
|---|---|---|
| Keeps | narrow layers, small niches, sharp borders | broad regions |
| Helps when | counts per location are high | counts are low or programs are similar |
| Risk | too few programs found when counts are low | thin structures blur; too many programs in a small tissue with sharp borders (see below) |

What the manuscript used, and why this is not a recommendation:

- For the Visium and Visium HD comparison, the neighbourhood with the **higher observed agreement with the reference** was ranked: one hop at 55 µm, two at finer resolution. That choice used the answer. You usually cannot make it, and it should not be copied as a rule.
- In the 20 simulated tissues with similar programs and 100 or 300 counts per location, two hops recovered regions better (median adjusted Rand index 0.83 against 0.53). Most of the gain came from the larger neighbourhood.
- In the colorectal tumours, two-hop fits more often separated two macrophage niches. One-hop fits more often found T cells enriched at the tumour margin. Neither was better for everything.

**Training schedule for two hops.** The manuscript trained its two-hop fits with estimated K more slowly and for longer:

```python
# manuscript configuration for two hops with K estimated; not a package default
model = ATLASCounts(doc_size="two_hop", learn_rate=1e-3, min_steps=4000,
                    lr_hold=1500, lr_half=500, seed=0).fit(counts, xy)
```

It takes about twice as many passes. In the simulations above, the longer schedule alone changed the median agreement by 0.007. `doc_size='two_hop'` with the default schedule is therefore a reasonable first test.

**Two hops can report more programs than there are.** We saw this on the small made-up tissue of the README: 900 locations on a square grid, three areas with sharp borders, about 300 counts per location. One hop found 3 programs with each of three seeds. Two hops found 5 or 6 programs in all six fits, three with the default schedule and three with the schedule above. This is one made-up tissue, so do not generalise from it. But if two hops give more programs than one hop, look at the maps of the additional programs before you interpret them.

## Genes

ATLAS chooses genes by the variance of log(1 + counts per 10,000). This is not the same as most "highly variable gene" methods, and it favours genes with high expression.

- Pass **raw counts**. ATLAS cannot tell if the data were already normalised: negative values stop the fit, but log-normalised values run and give a different result without a warning.
- Mitochondrial, ribosomal or haemoglobin genes can be among the 500. If they are not of interest, remove them first.
- For several sections, use the same genes in the same order.
- `n_genes=None` fits every gene you pass. Use it with small panels or your own gene list. Time and memory grow with the number of genes.

## Number of programs

- Look at `model.falls_`. These are the gains from each additional program. A clear drop supports the chosen K. A slow decline past 0.0075 means that nearby values of K are also plausible.
- K varies between seeds. On the mouse-brain Visium section of the manuscript it was 13 in the median over 30 seeds, and ranged from 11 to 16.
- The cut-off was calibrated on simulated tissues with five programs and one hop. In tissues with many similar programs, ATLAS can find too few.
- Changing `fall_cutoff` to obtain an expected K is the same as fixing K. Report it that way.

## Warm start

Every fit first learns a k-means grouping of the same input, and is then trained without it. This gives different seeds a common starting point. Simulated tissues with five programs showed less variation between seeds with it.

- `warm_start` is a strength, not a switch. `True` raises an error; `0` turns it off.
- `warm_taught_` shows how well the start was learned: the share of locations that matched their k-means group at the end of this phase.
- If you lower `learn_rate`, lengthen the phase through `lr_hold`, as in the two-hop example above.

## Random seeds and reproducibility

| Comparison | What to expect |
|---|---|
| Same machine, versions, thread count and seed | identical results on a CPU |
| `n_jobs=1` against `n_jobs>1` | identical, if there are enough cores for all workers and threads |
| Different processors or thread counts | small differences; the k-means start can differ, and K may change |
| CPU against GPU | different random numbers, so compare over several seeds |
| Different seeds | programs in another order, and sometimes another K |

Program numbers have no meaning across fits. Match programs by the correlation of their loadings before comparing seeds.

To make a fit repeatable, store `model.get_params()`, the package versions, the thread count (`torch.get_num_threads()`), the device and `model.warm_labels_`.

## Memory, time and GPU

- Memory grows with the number of locations times the number of fitted genes. Pass a sparse matrix: it stays sparse until the 500 genes are taken.
- `n_jobs` workers each hold a copy of the data.
- Estimating K takes K + 1 fits. If you only want to test your setup, fix `n_topics` first.
- If memory is short, try in this order: `n_jobs=1`, larger bins, fewer genes, a machine with more memory.

Measured times:

| Data | Locations | Task | Hardware | Time |
|---|---|---|---|---|
| Visium HD cells | 42,000 | one fit, K = 13 | 4 CPU cores | 15 min |
| Visium HD, 16 µm | 99,000 | one fit, K = 13 | 4 CPU cores | 40 min |
| Visium HD, 8 µm | 393,000 | one fit, K = 13 | 4 CPU cores | 2.6 h |
| Visium HD, 8 µm | 393,543 | K estimated | one GPU (L40S or RTX PRO 6000) | 17 to 32 min |
| MERFISH, nine sections | 734,696 | K estimated | one GPU (RTX PRO 6000) | 47 min, 11 GB GPU memory |

Laptop measurements are in the [tutorials](../tutorials/README.md). Estimating K on 6.3 million bins of 2 µm did not finish on a 96-GB GPU, so use larger bins or fix K at that size.

```python
model = ATLASCounts(device="cuda", seed=0).fit(counts, xy)    # or "auto": a GPU if there is one
print(model.device_)
```

With `device='auto'`, check `device_`: without a usable GPU the fit runs on the CPU and gives no message.

# Tutorials

| Notebook | You learn to |
|---|---|
| [1. Getting started](01_getting_started.ipynb) | prepare inputs, fit, map programs, find their genes, save the result; the true programs are known |
| [2. Mouse brain, Visium](02_visium_mouse_brain.ipynb) | do the same with a public section, name programs and check them with a second seed |
| [3. Several tissue sections](03_multiple_sections.ipynb) | fit two public sections together and compare them |

Start with the first one.

## Run them

Install ATLAS with the tutorial packages ([instructions](../docs/installation.md)). Then, from the ATLAS folder and with the environment active (`source .venv/bin/activate`):

```bash
cd tutorials
jupyter lab
```

Or run a notebook without opening it. This writes a new file and keeps the stored one:

```bash
jupyter nbconvert --to notebook --execute 01_getting_started.ipynb --output my_01_getting_started.ipynb
```

With `--inplace` in place of `--output …`, the result replaces the stored notebook.

Tutorials 2 and 3 download public data from 10x Genomics into `tutorials/data/`. They need `curl`, which macOS, Linux and Windows 10 or later include.

## Measured time and memory

Measured in December 2026 on a laptop (Apple M2, 16 GB, macOS 27.2, Python 3.12, PyTorch 2.15.0). Each notebook was run from the command line several times. The table gives the range. The outputs stored in the notebooks are those of the last run. The times include the download and the start of Python.

| Notebook | Locations | Programs found | Time for the fit | Time for the whole notebook | Peak memory |
|---|---|---|---|---|---|
| 1. Getting started | 1,600 | 4 | 1.1 to 1.2 min | 1.3 to 1.8 min | 0.7 to 0.8 GB |
| 2. Mouse brain, Visium | 2,702 | 13 | 3.9 to 4.5 min | 4.5 to 5.2 min | 1.7 to 2.5 GB |
| 3. Several tissue sections | 6,050 | 12 | 8.3 to 9.6 min | 8.5 to 10.3 min | 2.1 to 2.5 GB |

The fit estimates the number of programs, which takes one fit more than the number found. Tutorials 2 and 3 run two fits at a time (`n_jobs=2`). The memory is that of the largest single process. It varied between runs, and the value printed in the last cell of a notebook can be lower.

Your numbers will differ with the processor. The number of programs can also differ: it depends on the random numbers of the machine ([details](../docs/parameters.md#random-seeds-and-reproducibility)).

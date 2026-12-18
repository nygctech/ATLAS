# Contributing to ATLAS

Bug reports, questions and improvements are welcome. For questions that do not fit an issue, write to Sanja Vicković (sv2701@columbia.edu).

## Ask a question or report a problem

Open an [issue](https://github.com/nygctech/ATLAS/issues) with one of the two templates:

- **Installation problem**: ATLAS does not install or import.
- **Reproducibility question**: a result differs between runs, machines or versions, or from a published value.

Do not attach patient data or other restricted data. A small synthetic example that shows the problem is best; the [first tutorial](tutorials/01_getting_started.ipynb) has code to make one.

## Change the code or the documentation

1. Fork the repository and create a branch.
2. Create and activate an environment ([installation](docs/installation.md)), and install the package with its test dependency:

   ```bash
   pip install -e ".[test]"
   ```

3. Make the change, with a test if it changes behaviour.
4. Run the package tests:

   ```bash
   python -m pytest atlas
   ```

5. Open a pull request that says what changed and why.

All tests should pass on Linux and macOS. Two GPU tests are skipped on a computer without an NVIDIA GPU.

## Changes that alter results

A change to preprocessing, neighbourhoods, training, the choice of K or the labels can change published results. Such a change needs:

- a new version number in `atlas/__init__.py`;
- an entry in [CHANGELOG.md](CHANGELOG.md) that says how to get the earlier behaviour;
- a test that the earlier behaviour is still available, where it is kept.

## Tutorials

The notebooks in `tutorials/` are stored with their outputs. After a change, run them from a clean environment and commit the new outputs:

```bash
pip install -e ".[tutorials]"
jupyter nbconvert --to notebook --execute --inplace tutorials/01_getting_started.ipynb
```

## Licence

Contributions are made under the [MIT License](LICENSE).

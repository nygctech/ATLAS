'''
Tests of the checks added before the 1.2.0 release: diverged fits, K above the number of spots, coordinates
(Visium array indices, extra columns, duplicate positions), sparse input, and the block path of neighbour_mean. The checks of the
coordinates added in 1.3.1 are tested at the end of the coordinate tests.
License: MIT license
'''

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import atlas.core._counts as counts_module
from atlas import ATLASCounts, grid_layout, looks_like_visium_indices, mixture_labels
from atlas.core._counts import _require_finite
from atlas.utils import knn2D, neighbour_mean, pad

FAST = dict(warm_start=0., min_steps=5, max_steps=80, grow_every=2, lr_hold=2, lr_half=1., lr_floor=1e-3, n_genes=None, doc_size=9)


def stripes(n=12, seed=0):
    '''Counts in three vertical stripes on an n x n square grid; genes 0-29 mark one stripe each (10 per stripe), genes 30-39 are noise.'''
    rng = np.random.default_rng(seed)
    xy = np.array([(i, j) for i in range(n) for j in range(n)], dtype=float)
    domain = np.minimum((3*xy[:, 0]/(n - 1 + 1e-9)).astype(int), 2)
    rate = np.full((len(xy), 40), 2.)
    for d in range(3):
        rate[domain == d, 10*d:10*(d + 1)] = 20.
    return rng.poisson(rate), xy


def visium_indices(rows=12, cols=24):
    '''(array_row, array_col) of a Visium-like grid: a spot wherever row + col is even.'''
    return np.array([(r, c) for r in range(rows) for c in range(cols) if (r + c) % 2 == 0], dtype=float)


def test_mixture_labels_are_int64_and_reject_non_finite_values():
    theta = np.random.default_rng(1).dirichlet(np.ones(4), 100)
    assert mixture_labels(theta).dtype == np.int64
    bad = theta.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match='not finite'):
        mixture_labels(bad)


def test_require_finite_names_k_and_seed():
    _require_finite(np.full((3, 2), .5), 1., 2, 0)   # finite: nothing happens
    with pytest.raises(FloatingPointError, match=r'K = 2 \(seed 7\)'):
        _require_finite(np.full((3, 2), np.nan), 1., 2, 7)
    with pytest.raises(FloatingPointError):
        _require_finite(np.full((3, 2), .5), float('nan'), 2, 7)


def test_k_has_to_fit_the_spots():
    counts, xy = stripes(n=3)   # 9 spots
    with pytest.raises(ValueError, match='larger than the number of spots'):
        ATLASCounts(10, **FAST).fit(counts, xy)
    with pytest.raises(ValueError, match='at least 1'):
        ATLASCounts(0, **FAST).fit(counts, xy)
    m = ATLASCounts(None, k_max=30, fall_cutoff=-1e9, **FAST).fit(counts, xy)   # no fall is below the cut-off: stops at the number of spots
    assert len(m.errors_) == 9 and m.n_topics_ == 9 and m.labels_.shape == (9,)


def test_visium_indices_are_flagged_and_pixels_are_not():
    idx = visium_indices()
    assert looks_like_visium_indices(idx) and grid_layout(idx)[0] == 'square'   # the trap: index space is a square lattice
    pixels = np.c_[idx[:, 1]*.5, idx[:, 0]*np.sqrt(3)/2]*100.                      # the same spots in physical units
    assert not looks_like_visium_indices(pixels) and grid_layout(pixels)[0] == 'hexagonal'
    bins = np.array([(i, j) for i in range(12) for j in range(12)], dtype=float)  # Visium HD bin indices: every integer position
    assert not looks_like_visium_indices(bins) and grid_layout(bins)[0] == 'square'
    counts = np.random.default_rng(0).poisson(5., (len(idx), 30))
    with pytest.warns(UserWarning, match='array_row'):
        ATLASCounts(2, **dict(FAST, doc_size='one_hop')).fit(counts, idx)


def test_a_square_grid_at_even_positions_is_not_taken_for_visium_indices():
    '''1.3.1: bins at 0, 8, 16, ... (or 4, 12, 20, ...) have an even coordinate sum at every spot, as array indices have.'''
    bins = np.array([(i, j) for i in range(12) for j in range(12)], dtype=float)
    for xy in (bins*8., bins*8. + 4., bins*2., bins*100. + (7., 3.)):
        assert not looks_like_visium_indices(xy) and grid_layout(xy)[0] == 'square'
    idx = visium_indices()
    for xy in (idx, idx + (3., 5.), idx[idx[:, 1] > 0]):                          # array indices, also when they do not start at 0
        assert looks_like_visium_indices(xy)
    assert not looks_like_visium_indices(np.zeros((20, 2)))                       # one position only: nothing to read
    assert not looks_like_visium_indices(np.c_[np.arange(20.)*2, np.zeros(20)])   # one row of positions
    counts = np.random.default_rng(0).poisson(5., (len(bins), 30))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        ATLASCounts(2, **dict(FAST, doc_size='one_hop')).fit(counts, bins*8.)


def test_extra_coordinate_columns_are_an_error():
    '''1.3.1. Before, the first two columns were used with a warning, so (section, x, y) was read with the section as x.'''
    counts, xy = stripes(n=6)
    section = np.repeat([0., 1.], len(xy)//2)
    for locs in (np.c_[section, xy], np.c_[xy, np.full(len(xy), 3.)], np.c_[section, xy, xy]):
        with pytest.raises(ValueError, match='exactly two: x, y') as error:
            ATLASCounts(2, **FAST).fit(counts, locs)
        assert 'section' in str(error.value) and 'multiple_sections' in str(error.value)
    for locs in (xy[:, :1], xy[:, 0], xy[:, :, None]):
        with pytest.raises(ValueError, match='x, y'):
            ATLASCounts(2, **FAST).fit(counts, locs)
    with pytest.raises(ValueError, match='one row of locs per spot'):
        ATLASCounts(2, **FAST).fit(counts, xy[:-1])


def test_coordinates_that_are_not_finite_real_numbers_are_an_error():
    counts, xy = stripes(n=6)
    for value in (np.nan, np.inf, -np.inf):
        bad = xy.copy()
        bad[[3, 7], [0, 1]] = value
        for doc_size in (9, 'one_hop'):
            with pytest.raises(ValueError, match=r'2 spot\(s\) with a missing or infinite coordinate'):
                ATLASCounts(2, **dict(FAST, doc_size=doc_size)).fit(counts, bad)
    with_none = xy.astype(object)
    with_none[2, 0] = None                                                         # None becomes a missing value
    with pytest.raises(ValueError, match='missing or infinite'):
        ATLASCounts(2, **FAST).fit(counts, with_none)
    text = xy.astype(object)
    text[2, 0] = 'left'
    for locs in (text, xy.astype(str), xy.astype(complex), xy > 2, [[0., 1.], [2.]]):
        with pytest.raises(ValueError, match='locs has to hold'):
            ATLASCounts(2, **FAST).fit(counts, locs)


def test_valid_coordinates_give_the_same_fit_in_every_form():
    '''The checks do not change the fit: the same coordinates as float64, float32, integers, a nested list, a tensor and a DataFrame.'''
    counts, xy = stripes(n=6)
    a = ATLASCounts(2, **FAST).fit(counts, xy)
    forms = [xy.astype(np.float32), xy.astype(np.int64), xy.tolist(), torch.as_tensor(xy), np.asfortranarray(xy), xy.astype(object)]
    try:
        import pandas as pd
        forms.append(pd.DataFrame(xy, columns=['x', 'y']))
    except ImportError:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)                               # and no warning for valid coordinates
        for locs in forms:
            b = ATLASCounts(2, **FAST).fit(counts, locs)
            np.testing.assert_array_equal(a.theta_, b.theta_)
            np.testing.assert_array_equal(a.loadings_, b.loadings_)
            assert a.errors_ == b.errors_ and a.doc_size_ == b.doc_size_


def test_shared_coordinates_give_a_warning():
    '''1.3.1: sections laid on top of each other, the mistake that mixes them. The fit itself is not changed.'''
    counts, xy = stripes(n=6)
    both, locs = np.r_[counts, counts], np.r_[xy, xy]
    with pytest.warns(UserWarning, match='72 of 72 spots share their coordinates') as record:
        a = ATLASCounts(2, **FAST).fit(both, locs)
    assert 'multiple_sections' in str(record[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        b = ATLASCounts(2, **FAST).fit(both, np.r_[xy, xy + (100., 0.)])           # the same sections placed apart: no warning
    assert a.theta_.shape == b.theta_.shape
    one = xy.copy()
    one[5] = one[4]
    with pytest.warns(UserWarning, match='2 of 36 spots share'):
        ATLASCounts(2, **FAST).fit(counts, one)


def test_duplicate_positions_do_not_change_the_layout():
    square = np.array([(i, j) for i in range(15) for j in range(15)], dtype=float)
    assert grid_layout(np.r_[square, square])[0] == 'square'
    scatter = np.random.default_rng(0).uniform(0, 30, (600, 2))
    assert grid_layout(scatter)[0] == 'irregular'
    assert grid_layout(np.r_[scatter, scatter, scatter])[0] == 'irregular'


def test_sparse_input_gives_the_same_fit(monkeypatch):
    counts, xy = stripes(n=8)
    monkeypatch.setattr(counts_module, 'GENE_BLOCK_VALUES', 3*len(xy))   # gene variances in blocks of 3 genes
    kw = dict(FAST, n_genes=20)
    a = ATLASCounts(2, **kw).fit(counts, xy)
    for x in (sp.csr_matrix(counts), sp.csc_matrix(counts.astype(np.float32))):
        b = ATLASCounts(2, **kw).fit(x, xy)
        np.testing.assert_array_equal(a.genes_, b.genes_)
        np.testing.assert_array_equal(a.theta_, b.theta_)
        np.testing.assert_array_equal(a.labels_, b.labels_)


def test_neighbour_mean_blocks_match_the_single_call():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(60, 7, generator=gen)
    locs = torch.rand(60, 2, generator=gen)*10
    edges = knn2D(pad(locs, (1, 0)), 5).long()
    full = neighbour_mean(x, edges)
    for max_values in (1, 7*5*3, 7*5*10 + 3):
        np.testing.assert_array_equal(neighbour_mean(x, edges, max_values=max_values).numpy(), full.numpy())

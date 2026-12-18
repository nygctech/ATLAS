'''
Tests of the 1.1.0 neighbourhood rule (doc_size 'one_hop' / 'two_hop' from the layout of the coordinates) and of the KL weight matched
to the reference neighbourhood (kld_reference) of ATLASCounts.
License: MIT license
'''

import numpy as np
import pytest
import torch
from atlas import ATLASCounts, grid_layout, input_variance, neighbourhood_size
from atlas.core._counts import _normalize_total, _take_genes, _zscore

FAST = dict(warm_start=0., min_steps=5, max_steps=80, grow_every=2, lr_hold=2, lr_half=1., lr_floor=1e-3, n_genes=None)


def square(n=30, jitter=0., angle=0., seed=0):
    xy = np.array([(i, j) for i in range(n) for j in range(n)], dtype=float)
    return _move(xy, jitter, angle, seed)


def hexagonal(n=30, jitter=0., angle=0., seed=0):
    xy = np.array([(i + .5*(j % 2), j*np.sqrt(3)/2) for j in range(n) for i in range(n)])
    return _move(xy, jitter, angle, seed)


def _move(xy, jitter, angle, seed):
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return xy@rot.T + np.random.default_rng(seed).normal(0, jitter, xy.shape)


def stripes(xy, seed=0):
    '''Counts in three vertical stripes; genes 0-29 mark one stripe each (10 per stripe), genes 30-39 are noise.'''
    rng = np.random.default_rng(seed)
    x = xy[:, 0] - xy[:, 0].min()
    domain = np.minimum((3*x/(x.max() + 1e-9)).astype(int), 2)
    rate = np.full((len(xy), 40), 2.)
    for d in range(3):
        rate[domain == d, 10*d:10*(d + 1)] = 20.
    return rng.poisson(rate)


def model_input(counts, xy):
    '''The z-scored input exactly as ATLASCounts.fit builds it (all genes) and the coordinates as a tensor.'''
    x = torch.as_tensor(_zscore(_normalize_total(_take_genes(counts, np.arange(counts.shape[1])).astype(np.float64), 1e6)), dtype=torch.float32)
    return x, torch.as_tensor(np.asarray(xy)[:, :2], dtype=torch.float32)


@pytest.mark.parametrize('xy,layout', [(square(), 'square'), (square(angle=.4), 'square'), (square(jitter=.1), 'square'),
                                       (hexagonal(), 'hexagonal'), (hexagonal(angle=.4), 'hexagonal'), (hexagonal(jitter=.1), 'hexagonal'),
                                       (square(jitter=.45), 'irregular'), (np.random.default_rng(1).uniform(0, 30, (900, 2)), 'irregular')],
                         ids=['square', 'square rotated', 'square jitter', 'hexagonal', 'hexagonal rotated', 'hexagonal jitter',
                              'square heavy jitter', 'uniform'])
def test_grid_layout(xy, layout):
    assert grid_layout(xy)[0] == layout


def test_neighbourhood_size():
    assert neighbourhood_size(hexagonal()) == (7, 'hexagonal') and neighbourhood_size(hexagonal(), 2) == (19, 'hexagonal')
    assert neighbourhood_size(square()) == (9, 'square') and neighbourhood_size(square(), 2) == (25, 'square')
    rand = np.random.default_rng(1).uniform(0, 30, (900, 2))
    assert neighbourhood_size(rand) == (7, 'irregular') and neighbourhood_size(rand, 2) == (19, 'irregular')
    with pytest.raises(ValueError):
        neighbourhood_size(square(), 3)


def test_grid_layout_large_input_is_sampled():
    xy = square(500)  # 250,000 spots > LAYOUT_MAX_SPOTS: a seeded sample is read, the same every call
    assert grid_layout(xy) == grid_layout(xy) and grid_layout(xy)[0] == 'square'


def test_input_variance_is_the_network_input():
    '''input_variance(x, locs, d) is the total variance per spot of the averaged input the network trains on (model_._data).'''
    xy = square(12)
    counts = stripes(xy)
    x, locs = model_input(counts, xy)
    m = ATLASCounts(2, doc_size=9, kld_reference=None, **FAST).fit(counts, xy)
    assert input_variance(x, locs, 9) == float(m.model_._data.var(0, unbiased=False).sum())
    assert input_variance(x, locs, 25) < input_variance(x, locs, 9) < input_variance(x, locs, 1)   # averaging lowers it


def test_matched_kl_weight():
    xy = square(12)
    counts = stripes(xy)
    x, locs = model_input(counts, xy)
    m = ATLASCounts(3, doc_size=9, **FAST).fit(counts, xy)
    assert m.doc_size_ == 9 and m.layout_ is None
    assert m.kld_scale_ == .3*input_variance(x, locs, 9)/input_variance(x, locs, 8) and m.kld_scale_ < .3
    assert m.model_.doc_size == 9 and m.model_.kld_scale == m.kld_scale_   # the network trains with them
    assert ATLASCounts(3, doc_size=25, **FAST).fit(counts, xy).kld_scale_ < m.kld_scale_   # more averaging, lower weight


def test_reference_size_and_none_keep_the_weight():
    '''At doc_size = kld_reference, or with kld_reference=None, the weight is kld_scale and the fit is that of 1.0.x.'''
    xy = square(12)
    counts = stripes(xy)
    a = ATLASCounts(3, doc_size=8, **FAST).fit(counts, xy)
    b = ATLASCounts(3, doc_size=8, kld_reference=None, **FAST).fit(counts, xy)
    assert a.kld_scale_ == b.kld_scale_ == .3
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.loss_log_ == b.loss_log_ and a.reconstruction_error_ == b.reconstruction_error_
    assert ATLASCounts(3, doc_size=9, kld_reference=None, **FAST).fit(counts, xy).kld_scale_ == .3


@pytest.mark.parametrize('make,doc,layout', [(square, 9, 'square'), (hexagonal, 7, 'hexagonal')])
def test_one_hop_default(make, doc, layout):
    xy = make(12)
    counts = stripes(xy)
    m = ATLASCounts(3, **FAST).fit(counts, xy)
    assert m.doc_size == 'one_hop' and m.doc_size_ == doc and m.layout_ == layout and m.model_.doc_size == doc
    assert ATLASCounts(3, doc_size='two_hop', **FAST).fit(counts, xy).doc_size_ == {'square': 25, 'hexagonal': 19}[layout]


def test_k_estimated_uses_one_neighbourhood():
    xy = square(12)
    counts = stripes(xy)
    m = ATLASCounts(None, k_max=3, **FAST).fit(counts, xy)
    assert m.doc_size_ == 9 and m.model_.doc_size == 9 and m.model_.kld_scale == m.kld_scale_


@pytest.mark.parametrize('kw', [dict(doc_size='three_hop'), dict(doc_size=0), dict(kld_reference=0)])
def test_invalid_neighbourhood(kw):
    xy = square(12)
    with pytest.raises(ValueError):
        ATLASCounts(2, **dict(FAST, **kw)).fit(stripes(xy), xy)

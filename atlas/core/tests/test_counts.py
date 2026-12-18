'''
Tests of ATLASCounts, the ATLAS version for spot-level count data (atlas/core/_counts.py).
License: MIT license
'''

import numpy as np
import pytest
from atlas import ATLASCounts, decayed_learning_rate, fall_rule_k, top_variable_genes

FAST = dict(warm_start=0., min_steps=5, max_steps=80, doc_size=4, grow_every=2, lr_hold=2, lr_half=1., lr_floor=1e-3)


@pytest.fixture(scope='module')
def tissue():
    '''A 12 x 12 grid of spots in three vertical stripes; genes 0-29 mark one stripe each (10 per stripe), genes 30-39 are noise.'''
    rng = np.random.default_rng(0)
    xy = np.array([(i, j) for i in range(12) for j in range(12)], dtype=float)
    domain = (xy[:, 0]//4).astype(int)
    rate = np.full((len(xy), 40), 2.)

    for d in range(3):
        rate[domain == d, 10*d:10*(d + 1)] = 20.

    return rng.poisson(rate), xy, domain


def test_decayed_learning_rate():
    kw = dict(lr=.01, hold=150, half=250., floor=1e-4)
    assert decayed_learning_rate([], **kw) == decayed_learning_rate([1]*149, **kw) == .01
    assert abs(decayed_learning_rate([1]*400, **kw) - .005) < 1e-12
    assert decayed_learning_rate([1]*25 + [2]*25 + [3]*100, **kw) == .01          # counted from the last addition
    assert decayed_learning_rate([1]*5000, **kw) == 1e-4                          # never below the floor


def test_fall_rule_k():
    assert fall_rule_k([10., 8., 7.99, 7.98], .0075) == 2
    assert fall_rule_k([10., 8., 6.], .0075) is None and fall_rule_k([10.], .0075) is None
    assert fall_rule_k([10., float('nan'), 8., 7.999], .0075) == 3                 # a fall that is not a number is skipped


def test_top_variable_genes_prefers_markers(tissue):
    counts, _, _ = tissue
    genes = top_variable_genes(counts, 30)
    assert list(genes) == sorted(genes) and np.isin(genes, np.arange(30)).mean() > .9


def test_k_given(tissue):
    counts, xy, domain = tissue
    m = ATLASCounts(3, n_genes=None, seed=0, **FAST).fit(counts, xy)
    n, g = counts.shape
    assert m.n_topics_ == 3 and m.labels_.shape == (n,) and m.theta_.shape == (n, 3) and m.loadings_.shape == (3, g)
    np.testing.assert_allclose(m.theta_.sum(1), 1., rtol=1e-5)
    assert m.topic_log_[:4] == [1, 2, 2, 3] and set(m.topic_log_[3:]) == {3}       # grows to K, one topic every grow_every passes
    assert m.n_passes_ == len(m.topic_log_) == FAST['grow_every']*2 + FAST['min_steps'] - 1   # stops min_steps passes after the last addition
    assert m.errors_ == [m.reconstruction_error_] and m.falls_ == []
    lr = m.model_._optim.param_groups[0]['lr']                                     # set before the last pass
    assert abs(lr - decayed_learning_rate(m.topic_log_[:-1], .01, 2, 1., 1e-3)) < 1e-12 and lr < .01
    again = ATLASCounts(3, n_genes=None, seed=0, **FAST).fit(counts, xy)
    np.testing.assert_array_equal(again.labels_, m.labels_)                        # the same seed gives the same fit


def test_constant_rate_and_gene_subset(tissue):
    counts, xy, _ = tissue
    m = ATLASCounts(3, n_genes=20, lr_decay=False, seed=0, **FAST).fit(counts, xy)
    assert m.model_._optim.param_groups[0]['lr'] == .01
    assert len(m.genes_) == 20 and not m.loadings_[:, np.setdiff1d(np.arange(counts.shape[1]), m.genes_)].any()


def test_k_estimated(tissue):
    counts, xy, _ = tissue
    m = ATLASCounts(None, n_genes=None, k_max=5, seed=0, **FAST).fit(counts, xy)
    k = fall_rule_k(m.errors_, .0075)
    assert m.n_topics_ == (5 if k is None else k) and len(m.falls_) == len(m.errors_) - 1 <= 4
    given = ATLASCounts(m.n_topics_, n_genes=None, seed=0, **FAST).fit(counts, xy)
    np.testing.assert_array_equal(given.labels_, m.labels_)                        # the chosen fit is the K-given fit
    capped = ATLASCounts(None, n_genes=None, k_max=3, fall_cutoff=-1e9, seed=0, **FAST).fit(counts, xy)
    assert capped.n_topics_ == 3 and len(capped.errors_) == 3                     # no fall below the cut-off: k_max


def test_invalid_input(tissue):
    counts, xy, _ = tissue
    with pytest.raises(ValueError):
        ATLASCounts(None, k_max=1, **FAST).fit(counts, xy)
    with pytest.raises(ValueError):
        ATLASCounts(3, **dict(FAST, lr_half=0.)).fit(counts, xy)
    with pytest.raises(ValueError):
        ATLASCounts(3, **dict(FAST, grow_every=5)).fit(counts, xy)                # grow_every has to be below min_steps
    with pytest.raises(ValueError):
        ATLASCounts(3, **FAST).fit(-counts, xy)
    with pytest.raises(ValueError):
        ATLASCounts(3, **FAST).fit(counts, xy[:-1])

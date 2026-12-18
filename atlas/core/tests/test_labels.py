'''
Tests of the 1.2.0 label rule of ATLASCounts: label_rule='mixture' (k-means on sqrt(theta), the default) and 'loadings' (1.0.x / 1.1.0).
License: MIT license
'''

import numpy as np
import pytest
from sklearn.cluster import KMeans

from atlas import ATLASCounts, mixture_labels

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


def test_mixture_labels_is_kmeans_on_sqrt_theta():
    theta = np.random.default_rng(1).dirichlet(np.ones(4), 200)
    expected = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(np.sqrt(theta))
    np.testing.assert_array_equal(mixture_labels(theta), expected)
    np.testing.assert_array_equal(mixture_labels(theta, 3), KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(np.sqrt(theta)))
    assert mixture_labels(np.c_[theta[:, :1] - 1e-9, theta[:, 1:]]).shape == (200,)   # tiny negative values are clipped


@pytest.mark.parametrize('k', [3, None])
def test_default_is_mixture_and_the_fit_is_unchanged(k):
    counts, xy = stripes()
    a = ATLASCounts(k, k_max=4, **FAST).fit(counts, xy)                        # 1.2.0 default
    b = ATLASCounts(k, k_max=4, label_rule='loadings', **FAST).fit(counts, xy)  # 1.1.0 labels
    assert a.label_rule == 'mixture'
    np.testing.assert_array_equal(a.theta_, b.theta_)                           # the same fit
    assert a.loss_log_ == b.loss_log_ and a.reconstruction_error_ == b.reconstruction_error_ and a.n_topics_ == b.n_topics_
    np.testing.assert_array_equal(a.labels_, mixture_labels(a.theta_, a.n_topics_))
    np.testing.assert_array_equal(b.labels_, b.labels_loadings_)
    np.testing.assert_array_equal(a.labels_loadings_, b.labels_)                # the 1.1.0 labels are kept


def test_label_seed_and_starts_are_used():
    counts, xy = stripes()
    a = ATLASCounts(3, label_seed=5, label_n_init=3, **FAST).fit(counts, xy)
    np.testing.assert_array_equal(a.labels_, mixture_labels(a.theta_, 3, n_init=3, random_state=5))


@pytest.mark.parametrize('kw', [dict(label_rule='argmax'), dict(label_n_init=0)])
def test_invalid_label_options(kw):
    counts, xy = stripes()
    with pytest.raises(ValueError):
        ATLASCounts(3, **dict(FAST, **kw)).fit(counts, xy)

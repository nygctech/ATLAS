'''
Tests of the 1.3.0 speed options of ATLASCounts: n_jobs (the separate fits of K estimation in worker processes) and device (GPU).
License: MIT license
'''

import numpy as np
import pytest
import torch
from sklearn.metrics import adjusted_rand_score

from atlas import ATLASCounts

FAST = dict(warm_start=0., min_steps=5, max_steps=80, grow_every=2, lr_hold=2, lr_half=1., lr_floor=1e-3, n_genes=None, doc_size=9)


def stripes(n=12, seed=0):
    '''Counts in three vertical stripes on an n x n square grid; genes 0-29 mark one stripe each (10 per stripe), genes 30-39 are noise.'''
    rng = np.random.default_rng(seed)
    xy = np.array([(i, j) for i in range(n) for j in range(n)], dtype=float)
    domain = np.minimum((3*xy[:, 0]/(n - 1 + 1e-9)).astype(int), 2)
    rate = np.full((len(xy), 40), 2.)
    for d in range(3):
        rate[domain == d, 10*d:10*(d + 1)] = 20.
    return rng.poisson(rate), xy, domain


def theta_of_network(model):
    '''The mixtures recomputed from the stored network, as ATLASCounts._fit_k computes them.'''
    net = model.model_
    net.eval()
    with torch.no_grad():
        enc = net._encoder
        z = enc._m_net(enc._q_net(net._data))
        return torch.softmax(z@net._dt_net(n_layers=net.n_topics_).T, 1).cpu().numpy()


def same_fit(a, b):
    assert a.n_topics_ == b.n_topics_ and a.errors_ == b.errors_ and a.falls_ == b.falls_ and a.reconstruction_error_ == b.reconstruction_error_
    assert a.loss_log_ == b.loss_log_ and a.topic_log_ == b.topic_log_ and a.n_passes_ == b.n_passes_
    for name in ('theta_', 'labels_', 'labels_loadings_', 'loadings_', 'genes_'):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


@pytest.mark.parametrize('jobs', [2, 3])
def test_parallel_k_fits_give_the_sequential_result(jobs):
    counts, xy, _ = stripes()
    a = ATLASCounts(None, k_max=5, **FAST).fit(counts, xy)
    b = ATLASCounts(None, k_max=5, n_jobs=jobs, **FAST).fit(counts, xy)
    same_fit(a, b)
    np.testing.assert_allclose(theta_of_network(b), b.theta_, rtol=1e-5, atol=1e-7)   # the rebuilt network is the trained one
    np.testing.assert_allclose(theta_of_network(a), a.theta_, rtol=1e-5, atol=1e-7)


def test_parallel_k_fits_at_the_cap_and_with_k_given():
    counts, xy, _ = stripes()
    kw = dict(k_max=3, fall_cutoff=-1e9, **FAST)                                  # no fall is below the cut-off: K = k_max
    a, b = ATLASCounts(None, **kw).fit(counts, xy), ATLASCounts(None, n_jobs=2, **kw).fit(counts, xy)
    assert a.n_topics_ == b.n_topics_ == 3 and len(b.errors_) == 3
    same_fit(a, b)
    same_fit(ATLASCounts(3, **FAST).fit(counts, xy), ATLASCounts(3, n_jobs=4, **FAST).fit(counts, xy))   # K given: n_jobs is not used


def test_device_defaults_and_bad_options():
    counts, xy, _ = stripes()
    a = ATLASCounts(3, **FAST).fit(counts, xy)
    assert a.device == 'cpu' and a.device_ == 'cpu' and a.n_jobs == 1
    auto = ATLASCounts(3, device='auto', **FAST).fit(counts, xy)
    assert auto.device_ == ('cuda' if torch.cuda.is_available() else 'cpu')
    if auto.device_ == 'cpu':
        same_fit(a, auto)
    else:
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(a.theta_, auto.theta_)                     # another random stream on the GPU
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match='no GPU'):
            ATLASCounts(3, device='cuda', **FAST).fit(counts, xy)
    with pytest.raises(ValueError, match='device'):
        ATLASCounts(3, device='not a device', **FAST).fit(counts, xy)
    with pytest.raises(ValueError, match='n_jobs'):
        ATLASCounts(3, n_jobs=0, **FAST).fit(counts, xy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no GPU')
def test_gpu_fit_finds_the_stripes_and_repeats():
    counts, xy, domain = stripes()
    kw = dict(FAST, min_steps=300, max_steps=600, lr_hold=30, lr_half=40.)
    a = ATLASCounts(3, device='cuda', **kw).fit(counts, xy)
    assert a.device_ == 'cuda' and a.theta_.shape == (len(xy), 3) and np.isfinite(a.theta_).all() and np.isfinite(a.loadings_).all()
    assert adjusted_rand_score(domain, a.labels_) > .8
    cpu = ATLASCounts(3, **kw).fit(counts, xy)
    assert adjusted_rand_score(cpu.labels_, a.labels_) > .8                           # the same answer as the CPU fit on an easy tissue
    b = ATLASCounts(3, device='cuda', **kw).fit(counts, xy)
    assert adjusted_rand_score(a.labels_, b.labels_) > .95                            # the same seed repeats on the GPU
    est = ATLASCounts(None, k_max=5, device='cuda', **FAST).fit(counts, xy)           # K estimated on the GPU
    assert 1 <= est.n_topics_ <= 5 and len(est.errors_) >= 2
    np.testing.assert_allclose(theta_of_network(est), est.theta_, rtol=1e-4, atol=1e-6)

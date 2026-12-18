'''
Tests of the warm start and the input clip of ATLASCounts (1.3.0): the pre-clustering, the teaching term (first passes only, K > 1 only),
the off path (the 1.2.0 fit), K estimated with worker processes, the parameter checks.
License: MIT license
'''

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score

import atlas.core._counts as C
from atlas import ATLASCounts, warm_labels, warm_scores

# the 1.3.0 defaults (warm start 10, all K topics from the first pass); the fit lasts min_steps + 2 passes, the teaching warm_passes = lr_hold
FAST = dict(min_steps=20, max_steps=80, lr_hold=6, lr_half=1., lr_floor=1e-3, n_genes=None, doc_size=9)


@pytest.fixture(autouse=True)
def one_thread_and_no_warm_up():
    '''One thread per fit, and the throwaway fit of the process (1.3.0, see test_warm_up_*) marked as made, so that the tests that count passes or calls
    see only their own fits. Worker processes take the thread count of the calling process and make their own throwaway fit.'''
    n, done = torch.get_num_threads(), C._WARM_UP_DONE
    torch.set_num_threads(1)
    C._WARM_UP_DONE = True
    yield
    C._WARM_UP_DONE = done
    torch.set_num_threads(n)


def stripes(n=12, seed=0):
    '''Counts in three vertical stripes on an n x n square grid; genes 0-29 mark one stripe each (10 per stripe), genes 30-39 are noise.'''
    rng = np.random.default_rng(seed)
    xy = np.array([(i, j) for i in range(n) for j in range(n)], dtype=float)
    domain = np.minimum((3*xy[:, 0]/(n - 1 + 1e-9)).astype(int), 2)
    rate = np.full((len(xy), 40), 2.)
    for d in range(3):
        rate[domain == d, 10*d:10*(d + 1)] = 20.
    return rng.poisson(rate), xy, domain


def same_fit(a, b):
    assert a.n_topics_ == b.n_topics_ and a.errors_ == b.errors_ and a.falls_ == b.falls_ and a.reconstruction_error_ == b.reconstruction_error_
    assert a.loss_log_ == b.loss_log_ and a.topic_log_ == b.topic_log_ and a.n_passes_ == b.n_passes_
    for name in ('theta_', 'labels_', 'labels_loadings_', 'loadings_', 'genes_'):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def same_warm(a, b):
    assert a.warm_taught_ == b.warm_taught_
    if a.warm_labels_ is None or b.warm_labels_ is None:
        assert a.warm_labels_ is None and b.warm_labels_ is None
    else:
        np.testing.assert_array_equal(a.warm_labels_, b.warm_labels_)


def evaluate_120(self, x, update=False):
    '''_CountsNet._evaluate exactly as in 1.2.0 (no teaching term).'''
    enc = self._encoder
    q = enc._q_net(x)
    m, s_log = enc._m_net(q), enc._s_net(q)
    s = (.5*s_log).exp()
    eps = (torch.randn(m.shape, generator=enc._state) if self._device.type == 'cpu'
           else torch.randn(m.shape, generator=self._noise, device=self._device))
    z = m + s*eps
    kld = .5*(m**2 + s_log.exp() - s_log - 1.).sum(1).mean()
    x_k, _ = self._generate(z)

    return ((x_k - x).square().sum(1)/x.shape[0]).sum() + self.kld_scale*kld


@pytest.mark.parametrize('kw', [dict(n_topics=3, warm_start=0., grow_every=2), dict(n_topics=3, warm_start=0., grow_every=0),
                                dict(n_topics=None, k_max=4, warm_start=0., grow_every=2), dict(n_topics=1, warm_start=10., grow_every=0)],
                         ids=['growth', 'all topics, no teaching', 'K estimated, growth', 'K = 1, warm start on'])
def test_off_path_is_the_1_2_0_fit(kw, monkeypatch):
    '''The loss with the warm start off (or at K = 1, where it is not applied) is the 1.2.0 loss operation for operation: the same fit as with
    the 1.2.0 _evaluate put in its place.'''
    counts, xy, _ = stripes()
    a = ATLASCounts(**kw, **FAST).fit(counts, xy)
    monkeypatch.setattr(C._CountsNet, '_evaluate', evaluate_120)
    b = ATLASCounts(**kw, **FAST).fit(counts, xy)
    same_fit(a, b)


def test_defaults_are_the_warm_start():
    est = ATLASCounts()
    assert est.warm_start == 10. and est.grow_every == 0 and est.warm_passes is None and est.warm_pcs == 50 and est.warm_seed == 0
    assert est.input_clip is None and est.lr_hold == 150
    assert clone(ATLASCounts(warm_start=5., warm_passes=9, input_clip=7.)).get_params() == ATLASCounts(warm_start=5., warm_passes=9, input_clip=7.).get_params()
    counts, xy, _ = stripes()
    m = ATLASCounts(3, **FAST).fit(counts, xy)
    assert m.topic_log_ == [3]*m.n_passes_                                    # all K topics from the first pass
    assert m.warm_labels_.shape == (len(xy),) and m.warm_labels_.dtype == np.int64 and 0 <= m.warm_taught_ <= 1
    off = ATLASCounts(3, warm_start=0., **FAST).fit(counts, xy)
    assert off.warm_labels_ is None and off.warm_taught_ is None


def test_preclustering_is_deterministic_and_does_not_depend_on_the_model_seed():
    counts, xy, domain = stripes()
    a = ATLASCounts(3, seed=0, **FAST).fit(counts, xy)
    b = ATLASCounts(3, seed=5, **FAST).fit(counts, xy)
    again = ATLASCounts(3, seed=0, **FAST).fit(counts, xy)
    same_fit(a, again)
    same_warm(a, again)
    np.testing.assert_array_equal(a.warm_labels_, b.warm_labels_)            # the pre-clustering does not know the model seed
    assert not np.array_equal(a.theta_, b.theta_)                             # the fits do
    assert set(np.unique(a.warm_labels_)) == {0, 1, 2} and adjusted_rand_score(domain, a.warm_labels_) > .9
    data = a.model_._data.numpy()                                             # the network input
    scores = warm_scores(data)
    np.testing.assert_array_equal(scores, warm_scores(data))                  # the principal components are deterministic
    for k in (2, 3, 5):
        lab = warm_labels(scores, k)
        np.testing.assert_array_equal(lab, warm_labels(warm_scores(data), k))
        assert lab.dtype == np.int64 and lab.shape == (len(xy),) and set(lab) == set(range(k))
    np.testing.assert_array_equal(warm_labels(scores, 3), a.warm_labels_)    # what the fit was taught
    assert (warm_labels(scores, 1) == 0).all()
    c = ATLASCounts(3, warm_seed=1, **FAST).fit(counts, xy)
    np.testing.assert_array_equal(c.warm_labels_, ATLASCounts(3, warm_seed=1, **FAST).fit(counts, xy).warm_labels_)
    np.testing.assert_array_equal(c.warm_labels_, warm_labels(warm_scores(data, 50, 1), 3, 1))   # warm_seed is random_state of both steps


def test_pcs_are_limited_by_the_genes():
    data = np.random.default_rng(0).normal(size=(60, 12))
    assert warm_scores(data, 50).shape == (60, 11)                            # at most n_genes - 1 components
    assert warm_scores(data, 5).shape == (60, 5)


def test_teaching_is_active_only_in_the_first_passes_and_above_one_topic(monkeypatch):
    '''The cross-entropy is replaced by the constant 1 (no gradient), so the fits do not change and the loss of every pass shows the weight
    lam0 x (1 - t / passes) of the term.'''
    calls = []

    def one(logits, labels):
        calls.append(len(labels))
        return logits.sum()*0. + 1.

    counts, xy, _ = stripes()
    kw = dict(FAST, warm_passes=7)
    off = ATLASCounts(3, warm_start=0., **kw).fit(counts, xy)
    assert off.n_passes_ > 12
    monkeypatch.setattr(torch.nn.functional, 'cross_entropy', one)
    on = ATLASCounts(3, warm_start=10., **kw).fit(counts, xy)
    assert len(calls) == 7 and set(calls) == {len(xy)}                        # the first 7 passes, every spot
    t = np.arange(on.n_passes_)
    extra = np.where(t < 7, 10.*(1. - t/7), 0.)
    np.testing.assert_allclose(np.array(on.loss_log_) - np.array(off.loss_log_), extra, atol=2e-3)   # lam0 x (1 - t / passes), then nothing
    assert on.loss_log_[7:] == off.loss_log_[7:] and on.theta_.tolist() == off.theta_.tolist()      # no gradient: the same fit after it
    assert 0. <= on.warm_taught_ <= 1.

    calls.clear()
    k1 = ATLASCounts(1, warm_start=10., **kw).fit(counts, xy)                 # K = 1: not taught
    assert calls == [] and k1.warm_taught_ is None and (k1.warm_labels_ == 0).all()
    ATLASCounts(3, warm_start=0., **kw).fit(counts, xy)
    assert calls == []
    ATLASCounts(3, **dict(FAST, lr_hold=5)).fit(counts, xy)                   # warm_passes None: lr_hold
    assert len(calls) == 5
    calls.clear()
    est = ATLASCounts(None, k_max=3, fall_cutoff=-1e9, **kw).fit(counts, xy)  # K estimated: the fits at K = 2 and 3 are taught, K = 1 is not
    assert len(est.errors_) == 3 and len(calls) == 2*7 and est.warm_taught_ is not None


@pytest.mark.parametrize('jobs', [2, 3])
def test_k_estimated_with_worker_processes_is_the_sequential_result(jobs):
    counts, xy, _ = stripes()
    a = ATLASCounts(None, k_max=5, **FAST).fit(counts, xy)
    b = ATLASCounts(None, k_max=5, n_jobs=jobs, **FAST).fit(counts, xy)
    assert a.warm_taught_ is not None and a.warm_labels_.shape == (len(xy),) and set(a.warm_labels_) == set(range(a.n_topics_))
    same_fit(a, b)
    same_warm(a, b)
    net = b.model_                                                            # the network rebuilt from the trained state
    net.eval()
    with torch.no_grad():
        z = net._encoder._m_net(net._encoder._q_net(net._data))
        theta = torch.softmax(z@net._dt_net(n_layers=net.n_topics_).T, 1).numpy()
    np.testing.assert_allclose(theta, b.theta_, rtol=1e-5, atol=1e-7)
    assert net.warm_taught_ == b.warm_taught_


def test_warm_start_and_growth_are_exclusive_and_the_options_are_checked():
    counts, xy, _ = stripes()
    with pytest.raises(ValueError, match='grow_every'):
        ATLASCounts(3, grow_every=25, **FAST).fit(counts, xy)                 # the 1.2.0 default of grow_every with the 1.3.0 warm start
    with pytest.raises(ValueError, match='grow_every'):
        ATLASCounts(3, warm_start=10., grow_every=2, **FAST).fit(counts, xy)
    ATLASCounts(3, warm_start=0., grow_every=2, **FAST).fit(counts, xy)       # the 1.2.0 growth
    ATLASCounts(3, warm_start=0., grow_every=0, **FAST).fit(counts, xy)
    for kw, match in ((dict(warm_start=-1.), 'warm_start'), (dict(warm_start=True), 'warm_start'), (dict(warm_start=float('nan')), 'warm_start'),
                      (dict(warm_passes=0), 'warm_passes'), (dict(warm_pcs=0), 'warm_pcs'), (dict(input_clip=0.), 'input_clip'),
                      (dict(input_clip=-3.), 'input_clip')):
        with pytest.raises(ValueError, match=match):
            ATLASCounts(3, **dict(FAST, **kw)).fit(counts, xy)


def test_input_clip():
    counts, xy, _ = stripes()
    kw = dict(FAST, n_genes=None)
    plain = ATLASCounts(3, **kw).fit(counts, xy)
    clipped = ATLASCounts(3, input_clip=.5, **kw).fit(counts, xy)
    assert np.abs(plain.model_._data.numpy()).max() > .5 + 1e-3               # the marker genes have z-scores above 0.5 ...
    assert np.abs(clipped.model_._data.numpy()).max() <= .5 + 1e-6            # ... clipped before the averaging, so the averages stay within
    same_fit(plain, ATLASCounts(3, input_clip=1e9, **kw).fit(counts, xy))    # a clip that clips nothing changes nothing
    np.testing.assert_array_equal(clipped.warm_labels_, warm_labels(warm_scores(clipped.model_._data), 3))   # the pre-clustering is made on the clipped input
    junk = counts.copy()
    junk[0, 35] = 10**6                                                       # a junk spot: one gene far above all others
    wild = ATLASCounts(3, **kw).fit(junk, xy)                                 # its z-score is about 12 and spreads over its neighbourhood
    tame = ATLASCounts(3, input_clip=1., **kw).fit(junk, xy)
    assert np.abs(wild.model_._data.numpy()).max() > 1. + 1e-3
    assert np.isfinite(tame.theta_).all() and np.abs(tame.model_._data.numpy()).max() <= 1. + 1e-6


def test_the_warm_start_finds_the_stripes():
    counts, xy, domain = stripes()
    m = ATLASCounts(3, min_steps=200, max_steps=400, lr_hold=30, lr_half=40., n_genes=None, doc_size=9).fit(counts, xy)
    assert m.warm_taught_ > .9 and adjusted_rand_score(domain, m.labels_) > .8


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no GPU')
def test_gpu_warm_start():
    counts, xy, domain = stripes()
    kw = dict(min_steps=200, max_steps=400, lr_hold=30, lr_half=40., n_genes=None, doc_size=9)
    m = ATLASCounts(3, device='cuda', **kw).fit(counts, xy)
    assert m.device_ == 'cuda' and np.isfinite(m.theta_).all() and m.warm_taught_ > .9 and adjusted_rand_score(domain, m.labels_) > .8
    cpu = ATLASCounts(3, **kw).fit(counts, xy)
    np.testing.assert_array_equal(m.warm_labels_, cpu.warm_labels_)           # the pre-clustering is made on the CPU, the same
    est = ATLASCounts(None, k_max=4, device='cuda', **dict(FAST, lr_hold=6)).fit(counts, xy)
    assert est.warm_taught_ is not None and 1 <= est.n_topics_ <= 4


def trained(monkeypatch):
    '''Records the calls of ATLASCounts._train: (K, passes, pre-clustering given).'''
    calls, train0 = [], C.ATLASCounts._train

    def train(self, x, locs, k, warm, passes=None):
        calls.append((int(k), passes, warm is not None))
        return train0(self, x, locs, k, warm, passes)

    monkeypatch.setattr(C.ATLASCounts, '_train', train)

    return calls


def test_warm_up_is_made_once_per_process_before_the_first_fit(monkeypatch):
    counts, xy, _ = stripes()
    calls = trained(monkeypatch)
    C._WARM_UP_DONE = False
    ATLASCounts(3, **FAST).fit(counts, xy)
    assert calls == [(3, C.WARM_UP_PASSES, True), (3, None, True)] and C.WARM_UP_PASSES == 3 and C._WARM_UP_DONE   # the throwaway fit: same K, 3 passes
    ATLASCounts(3, **FAST).fit(counts, xy)
    assert calls[2:] == [(3, None, True)]                                       # not again in this process
    calls.clear()
    C._WARM_UP_DONE = False
    ATLASCounts(None, k_max=3, fall_cutoff=-1e9, **FAST).fit(counts, xy)        # K estimated: before the first fit, at its K (1)
    assert calls[:2] == [(1, C.WARM_UP_PASSES, True), (1, None, True)] and [c[1] for c in calls].count(C.WARM_UP_PASSES) == 1
    calls.clear()
    C._WARM_UP_DONE = False
    ATLASCounts(3, warm_start=0., grow_every=2, **FAST).fit(counts, xy)         # without the warm start too (no pre-clustering given)
    assert calls == [(3, C.WARM_UP_PASSES, False), (3, None, False)]


def test_warm_up_leaves_no_trace():
    '''The fit with the throwaway fit before it is the fit without it, in everything the estimator keeps and in the global random states.'''
    counts, xy, _ = stripes()
    out = []
    for flag in (True, False):                                                  # True: the warm-up is switched off for this fit
        C._WARM_UP_DONE = flag
        m = ATLASCounts(3, **FAST).fit(counts, xy)
        out.append((m, torch.get_rng_state().clone(), np.random.get_state()[1].copy()))
    (a, ta, na), (b, tb, nb) = out
    same_fit(a, b)
    same_warm(a, b)
    assert a.n_passes_ == len(a.model_.topic_log_) == len(b.model_.topic_log_) and a.errors_ == b.errors_ and len(a.errors_) == 1
    assert torch.equal(ta, tb) and np.array_equal(na, nb)                       # torch and numpy are left where the real fit leaves them
    for name in ('loss_log_', 'topic_log_'):
        assert getattr(a.model_, name) == getattr(b.model_, name)
    C._WARM_UP_DONE = True
    e1 = ATLASCounts(None, k_max=3, fall_cutoff=-1e9, **FAST).fit(counts, xy)
    C._WARM_UP_DONE = False
    e2 = ATLASCounts(None, k_max=3, fall_cutoff=-1e9, **FAST).fit(counts, xy)
    same_fit(e1, e2)
    same_warm(e1, e2)


def test_warm_up_makes_no_pre_clustering(monkeypatch):
    counts, xy, _ = stripes()
    seen = dict(scores=0, labels=0)
    scores0, labels0 = C.warm_scores, C.warm_labels
    monkeypatch.setattr(C, 'warm_scores', lambda *a, **k: seen.__setitem__('scores', seen['scores'] + 1) or scores0(*a, **k))
    monkeypatch.setattr(C, 'warm_labels', lambda *a, **k: seen.__setitem__('labels', seen['labels'] + 1) or labels0(*a, **k))
    C._WARM_UP_DONE = False
    ATLASCounts(3, **FAST).fit(counts, xy)
    assert seen == dict(scores=1, labels=1)                                     # as without the warm-up
    seen.update(scores=0, labels=0)
    C._WARM_UP_DONE = False
    ATLASCounts(None, k_max=3, fall_cutoff=-1e9, **FAST).fit(counts, xy)
    assert seen == dict(scores=1, labels=2)                                     # K = 2 and 3 (K = 1 needs none)


def test_warm_up_runs_in_the_calling_code_of_every_worker():
    '''_fit_k_job is what a worker process runs: in a process whose flag is not set it makes the throwaway fit before the real one.'''
    counts, xy, _ = stripes()
    est = ATLASCounts(None, k_max=3, **FAST)
    x = torch.as_tensor(np.random.default_rng(0).normal(size=(len(xy), 20)), dtype=torch.float32)
    locs = torch.as_tensor(xy, dtype=torch.float32)
    params = dict(est.get_params(), n_jobs=1, verbosity=0)
    C._WARM_UP_DONE = False
    a = C._fit_k_job(params, x.numpy(), locs.numpy(), 2, 9, None, 0.1, 'cpu', 1, np.arange(len(xy)) % 2)
    assert C._WARM_UP_DONE
    b = C._fit_k_job(params, x.numpy(), locs.numpy(), 2, 9, None, 0.1, 'cpu', 1, np.arange(len(xy)) % 2)
    assert a['error'] == b['error'] and a['loss_log'] == b['loss_log'] and len(a['loss_log']) == len(b['loss_log'])   # the throwaway fit left nothing in the real one


def test_k_estimated_with_workers_at_several_threads_is_the_sequential_result():
    '''The case that failed before the warm-up: several threads per fit, the first fit of each worker process.'''
    import os
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1   # sched_getaffinity: Linux only
    if cores < 6:
        pytest.skip('needs cores for 3 workers x 2 threads')
    counts, xy, _ = stripes()
    torch.set_num_threads(2)
    C._WARM_UP_DONE = False
    a = ATLASCounts(None, k_max=5, **FAST).fit(counts, xy)
    for jobs in (2, 3):
        b = ATLASCounts(None, k_max=5, n_jobs=jobs, **FAST).fit(counts, xy)
        same_fit(a, b)                                                          # including every fit error
        same_warm(a, b)

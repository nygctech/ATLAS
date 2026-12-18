'''
Tests of ATLAS fitting semantics (topic count, loss, early stopping, verbosity).
License: MIT license
'''

import pytest
import torch
from atlas import ATLAS
from atlas.utils import get_methods
from atlas.utils.data import make_dataset

STEPS_BUG = pytest.mark.xfail(strict=True, raises=UnboundLocalError,
                              reason='fit binds `steps` only inside the tqdm branch (verbosity == 1); '
                                     'verbosity > 1 would then also hit self.step_n, which is never set')


@pytest.fixture(scope='module')
def toy():
    x, locs, _ = make_dataset(block_size=3, n_features=20, seed=0, return_tensor=True)

    return x, locs


def test_build_scan_finds_only_atlas_builders():
    # @buildmethod calls every method whose name starts with '_build'. scikit-learn < 1.9 adds
    # BaseEstimator._build_request_for_signature, which the scan then calls and fit fails.
    assert get_methods(ATLAS(), '_build') == ['_build']


@pytest.mark.parametrize('n_topics', [2, 5])
def test_fixed_k_returns_k_topics(toy, n_topics):
    model = ATLAS(n_topics=n_topics, seed=0).fit(*toy, n_steps=5)
    assert model.n_topics_ == n_topics
    assert set(model.topic_log_) == {n_topics}
    assert model._generate().shape[0] == n_topics
    assert int(model.labels_.max()) < n_topics


def test_fixed_k_training_loss_uses_k_plus_1_topics(toy):
    '''Pins the current behaviour; the convention may change.

    With fixed K, the training loss is the reconstruction from K+1 topics plus the KL term, while
    labels and returned loadings use the first K topics.
    '''
    K = 4
    model = ATLAS(n_topics=K, seed=0).fit(*toy, n_steps=3)
    model.eval()
    data, n = model._data, model._data.shape[0]

    with torch.no_grad():
        state = model._state.get_state()
        loss = model._evaluate(data)
        model._state.set_state(state)
        z, kld = model._encoder(data, return_kld=True)

        def expected(k):
            x_hat, _ = model._generate(z, k)

            return (x_hat - data).square().sum(1).sum()/n + model.kld_scale*kld

        assert torch.allclose(loss, expected(K + 1))
        assert not torch.allclose(loss, expected(K))


@pytest.mark.xfail(strict=True, reason='fit replaces the n_steps=-1 sentinel with max_steps before the loop, '
                                       'so the early-stop condition (n_steps == -1) is never true')
def test_early_stop_when_topic_count_is_stable(toy):
    model = ATLAS(n_topics=3, seed=0).fit(*toy, min_steps=3, max_steps=40)
    assert len(model.loss_log_) < 40


@pytest.mark.parametrize('verbosity', [1, pytest.param(0, marks=STEPS_BUG), pytest.param(2, marks=STEPS_BUG)])
def test_fit_runs_at_any_verbosity(toy, verbosity):
    ATLAS(n_topics=2, seed=0).fit(*toy, n_steps=2, verbosity=verbosity)


def test_same_seed_gives_same_labels(toy):
    a = ATLAS(n_topics=3, seed=7).fit(*toy, n_steps=5).labels_
    b = ATLAS(n_topics=3, seed=7).fit(*toy, n_steps=5).labels_
    assert torch.equal(torch.as_tensor(a), torch.as_tensor(b))

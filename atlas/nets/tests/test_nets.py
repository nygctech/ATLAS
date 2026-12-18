'''
Tests of the recurrent topic generator.
License: MIT license
'''

import pytest
import torch
from atlas.nets import RNN


@pytest.mark.parametrize('n_topics', [1, 2, 3, 5, 8])
def test_rnn_returns_requested_number_of_topics(n_topics):
    # The first loop step slices x[-1:0], which is empty, so a request for K rows yields K rows.
    rnn = RNN(8, act='prelu', seed=0)
    assert rnn(n_layers=n_topics).shape == (n_topics, 8)


def test_rnn_zero_topics_returns_initial_row():
    # Current behaviour: n_layers=0 still returns the transformed initial row.
    assert RNN(8, act='prelu', seed=0)(n_layers=0).shape[0] == 1


def test_rnn_topics_are_nested():
    # Topic k is step k of one recurrence, so the first K rows of a K+1 request equal the K request.
    rnn = RNN(8, act='prelu', seed=0)

    with torch.no_grad():
        assert torch.allclose(rnn(n_layers=6)[:5], rnn(n_layers=5))

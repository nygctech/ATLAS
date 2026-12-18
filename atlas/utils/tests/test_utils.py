'''
Tests of the spatial graph and padding helpers.
License: MIT license
'''

import numpy as np
import pytest
import torch
from torch_geometric.nn.conv import SimpleConv
from atlas.utils import knn, knn2D, pad

K = 3
SIZES = (5, 7, 9)


def _sections(n_sections, first_id=0, seed=0):
    rng = np.random.default_rng(seed)
    sizes = SIZES[:n_sections]
    locs = np.vstack([np.column_stack([np.full(n, first_id + i), rng.random((n, 2))]) for i, n in enumerate(sizes)])
    offsets = np.cumsum((0,) + sizes)
    expected = np.hstack([knn(locs[locs[:, 0] == first_id + i], K) + offsets[i] for i in range(n_sections)])

    return locs, expected


@pytest.mark.parametrize('as_tensor', [False, True])
@pytest.mark.parametrize('n_sections', [1, 2, 3])
def test_knn2D_matches_per_section_knn(n_sections, as_tensor):
    locs, expected = _sections(n_sections)
    edges = knn2D(torch.tensor(locs) if as_tensor else locs, K)
    np.testing.assert_array_equal(np.asarray(edges), expected)


@pytest.mark.parametrize('n_sections', [2, 3])
def test_knn2D_has_no_cross_section_edges(n_sections):
    locs, _ = _sections(n_sections)
    edges = np.asarray(knn2D(locs, K))
    section = locs[:, 0].astype(int)
    assert (section[edges[0]] == section[edges[1]]).all()


def test_knn2D_accepts_section_ids_not_starting_at_zero():
    locs, expected = _sections(2, first_id=1)
    np.testing.assert_array_equal(np.asarray(knn2D(locs, K)), expected)


@pytest.mark.parametrize('as_tensor', [False, True])
def test_knn2D_spots_need_not_be_grouped_by_section(as_tensor):
    '''Shuffling the spots gives the same edges, in the shuffled indices.'''
    locs, expected = _sections(3)
    order = np.random.default_rng(2).permutation(len(locs))
    edges = np.asarray(knn2D(torch.tensor(locs[order]) if as_tensor else locs[order], K))
    want = np.argsort(order)[expected]
    assert sorted(map(tuple, edges.T)) == sorted(map(tuple, want.T))


def test_neighbourhood_mean_is_over_reverse_knn():
    '''Pins the current behaviour; the convention may change.

    knn2D returns edges as [spot, neighbour] and SimpleConv aggregates at edge_index[1], so each spot is
    averaged with the spots that list it among their nearest neighbours (reverse kNN). The number of spots
    averaged therefore varies from spot to spot instead of equalling doc_size.
    '''
    locs = np.random.default_rng(1).random((40, 2))
    edges = torch.as_tensor(knn2D(locs, K)).long()
    x = torch.randn(40, 4, generator=torch.Generator().manual_seed(0))
    out = SimpleConv(aggr='mean')(x, edges)
    own = x[edges[1].view(-1, K)].mean(1)
    reverse = torch.stack([x[edges[0][edges[1] == i]].mean(0) for i in range(40)])
    assert torch.allclose(out, reverse)
    assert not torch.allclose(out, own)


def test_build_padding_of_2d_tensor_locs():
    locs = torch.rand(10, 2)
    n = 3 - locs.shape[1]
    assert tuple(pad(locs, (n*(n > 0), 0)).shape) == (10, 3)


def test_build_padding_of_2d_numpy_locs():
    locs = np.random.default_rng(0).random((10, 2))
    n = 3 - locs.shape[1]
    assert pad(locs, (n*(n > 0), 0)).shape == (10, 3)


@pytest.mark.parametrize('as_tensor', [False, True])
def test_knn_breaks_distance_ties_by_spot_index(as_tensor):
    '''On a square lattice most spots have several equidistant candidates for the k-th neighbour; knn takes them in
    spot-index order (stable sort), so the graph is the same on every call (the unstable sort of earlier versions was not).'''
    grid = np.stack(np.meshgrid(np.arange(6.), np.arange(6.)), -1).reshape(-1, 2)
    X = torch.tensor(grid, dtype=torch.float32) if as_tensor else grid
    first = np.asarray(knn(X, 4))
    for _ in range(5):
        np.testing.assert_array_equal(np.asarray(knn(X, 4)), first)
    # spot 7 (row 1, col 1): itself, then its 4 lattice neighbours 1, 6, 8, 13 tie; the first three by index are kept
    assert first[1, 7*4:8*4].tolist() == [7, 1, 6, 8]


@pytest.mark.parametrize('as_tensor', [False, True])
@pytest.mark.parametrize('loop', [True, False])
def test_knn_matches_brute_force(as_tensor, loop):
    X = np.random.default_rng(3).random((200, 2))
    order = np.linalg.norm(X[:, None] - X[None], axis=-1).argsort(1, kind='stable')
    want = order[:, :5] if loop else order[:, 1:6]
    edges = np.asarray(knn(torch.tensor(X) if as_tensor else X, 5, loop))
    np.testing.assert_array_equal(edges[0], np.arange(200).repeat(5))
    np.testing.assert_array_equal(edges[1].reshape(200, 5), want)


@pytest.mark.parametrize('k', [4, 8, 16])
def test_knn_on_a_lattice_does_not_depend_on_a_shift(k):
    '''float32 lattice coordinates: equally distant neighbours differ only by rounding, which changes with a shift.
    The tie rule (spot-index order within the coordinates' precision) makes the graph the same.'''
    grid = np.stack(np.meshgrid(np.arange(20), np.arange(20)), -1).reshape(-1, 2)*.02
    a = np.asarray(knn(torch.tensor(grid + .01, dtype=torch.float32), k))
    b = np.asarray(knn(torch.tensor(grid + 37.31, dtype=torch.float32), k))
    np.testing.assert_array_equal(a, b)


def test_knn2D_ignores_the_scale_of_section_ids():
    '''Section ids are labels: large ids must not blur distances between spots.'''
    locs, expected = _sections(2)
    big = locs.copy()
    big[:, 0] = np.where(locs[:, 0] == 0, 151507., 151673.)
    np.testing.assert_array_equal(np.asarray(knn2D(big.astype(np.float32), K)), expected)


def test_knn_needs_enough_spots():
    with pytest.raises(ValueError):
        knn(np.zeros((3, 2)), 4)

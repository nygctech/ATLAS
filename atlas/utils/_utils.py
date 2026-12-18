'''
Authors: Craig Fouts, Eva Knežević, Sanja Vicković
License: MIT license
'''

import numpy as np
import re
import torch
import torch.nn.functional as F
from functools import singledispatch
from inspect import signature
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import mode
from sklearn.metrics import confusion_matrix
from sklearn.utils import check_array
from torch import Generator
from tqdm import tqdm

@singledispatch
def set_seed(seed, return_state=False):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if return_state:
        state = Generator().manual_seed(seed)

        return state

@set_seed.register(np.random.mtrand.RandomState)
def _(seed, return_state=False):
    seed = seed.get_state()[1][0].item()
    state = set_seed(seed, return_state)

    return state

def random_state(seed=None):
    if seed is None:
        return Generator()
    if isinstance(seed, Generator):
        return seed

    state = set_seed(seed, return_state=True)

    return state

@singledispatch
def check_data(x, accept_complex=False, accept_sparse=False, accept_large_sparse=False, dtype='numeric', order=None, ensure_all_finite=True, ensure_2d=True, allow_nd=False, ensure_min_samples=2, ensure_min_features=1, estimator=None, input_name=''):
    check_kwargs = dict(tuple(locals().items())[2:])
    check_array_kwargs = get_kwargs(check_array, **check_kwargs)
    
    if isinstance(x, (tuple, list)):
        x = np.array(x)

    x = check_array(x, **check_array_kwargs)

    if not accept_complex and np.iscomplex(x).any():
        raise ValueError('Complex data not supported.')
    
    return x

@check_data.register(torch.Tensor)
def _(x, accept_complex=False, accept_sparse=False, accept_large_sparse=False, dtype='numeric', order=None, ensure_all_finite=True, ensure_2d=True, allow_nd=False, ensure_min_samples=2, ensure_min_features=1, estimator=None, input_name=''):
    check_kwargs = dict(tuple(locals().items())[2:])
    check_array_kwargs = get_kwargs(check_array, **check_kwargs)
    
    if isinstance(x, (tuple, list)):
        x = np.array(x)

    x = torch.tensor(check_array(x, **check_array_kwargs))

    if not accept_complex and torch.is_complex(x):
        raise ValueError('Complex data not supported.')
    
    return x

def get_methods(cls, prefix='', suffix='', return_callable=False):
    methods = []

    for attr in dir(cls):
        if callable(method := getattr(cls, attr)) and re.search(f'^{prefix}.*{suffix}$', attr):
            methods.append(method if return_callable else attr)

    return methods

def get_kwargs(*func, **kwargs):
    func_kwargs = []

    for f in func:
        keys = signature(f).parameters.keys()
        func_kwargs.append({k: kwargs[k] for k in keys if k in kwargs})

    if len(func_kwargs) == 1:
        return func_kwargs[0]
    return func_kwargs

def to_list(length, *items):
    lists = []

    for i in items:
        if isinstance(i, (tuple, list)):
            lists.append(i[:length] + i[-1:]*(length - len(i)))
        else:
            lists.append([i]*length)

    if len(lists) == 1:
        return lists[0]
    return lists

def to_tensor(*items, dtype=torch.float32):
    tensors = []

    for i in items:
        tensors.append(torch.tensor(i, dtype=dtype))

    if len(tensors) == 1:
        return tensors[0]
    return tensors

@singledispatch
def pad(x, pad):
    '''Pads as torch.nn.functional.pad does: `pad` lists (before, after) widths starting from the last axis, and
    axes it does not reach are left alone (np.pad applied a single pair to every axis in earlier versions, adding
    phantom rows to 2-D coordinates).'''
    widths = [(0, 0)]*np.ndim(x)

    for i in range(len(pad)//2):
        widths[-1 - i] = (pad[2*i], pad[2*i + 1])
    out = np.pad(x, widths)

    return out

@pad.register(torch.Tensor)
def _(x, pad):
    out = F.pad(x, pad)

    return out

@singledispatch
def relabel(labels, target=None):
    if target is None:
        unique, inverse = np.unique_inverse(labels)
        scores = np.eye(inverse.max() + 1)[inverse]  # one-hot (spots x labels); eye(n_spots) needed n^2 memory (1.0.1)
    else:
        unique = np.unique(labels := relabel(labels))
        _, target = np.unique_inverse(target)
        scores = confusion_matrix(target[:len(labels)], labels)

    _, mask = linear_sum_assignment(scores, maximize=True)
    labels = (labels[None] == unique[mask[mask < len(unique)], None]).argmax(0)

    return labels

@relabel.register(torch.Tensor)
def _(labels, target=None):
    if target is None:
        unique, inverse = labels.unique(return_inverse=True)
        scores = torch.eye(int(inverse.max()) + 1)[inverse]  # one-hot (spots x labels); eye(n_spots) needed n^2 memory (1.0.1)
    else:
        unique = (labels := relabel(labels)).unique()
        _, target = target.unique(return_inverse=True)
        scores = confusion_matrix(target[:len(labels)], labels)

    _, mask = linear_sum_assignment(scores, maximize=True)
    labels = (labels[None] == unique[mask[mask < len(unique)], None]).float().argmax(0)

    return labels

TIE_ULPS = 16  # distances closer than this many units of coordinate precision count as equal

def _nearest(X, k, loop):
    '''Indices of the k nearest spots of every spot, nearest first, as an (n, k) array. A KD-tree gives exact
    distances with memory that grows with n*k instead of n*n. With loop=True a spot is its own first neighbour; with
    loop=False it is left out.

    Tie rule: on lattices many spots are equally far away, and which of them a sort returns would otherwise depend
    on rounding in the last digit of the coordinates. Distances that differ by less than TIE_ULPS units of the
    coordinates' own precision (their dtype's epsilon times the largest absolute coordinate) are treated as equal,
    and equal distances are taken in spot-index order. The result is the same on every call and under a shift of the
    coordinates.'''
    X = np.asarray(X)
    eps = np.finfo(X.dtype).eps if np.issubdtype(X.dtype, np.floating) else 0.
    X = X.astype(np.float64)
    n, want = len(X), k if loop else k + 1

    if want > n:
        raise ValueError(f'{k} neighbours per spot (loop={loop}) need at least {want} spots; got {n}')

    tol = TIE_ULPS*eps*np.abs(X).max()
    tree = cKDTree(X)
    m = min(n, want + 8)

    while True:  # the candidates must include every spot tied with the last one kept
        d, i = tree.query(X, k=m)
        d, i = d.reshape(n, m), i.reshape(n, m)

        if m == n or (d[:, -1] - d[:, want - 1] > tol).all():
            break

        m = min(n, 2*m)

    rows = np.arange(n)[:, None]
    group = np.cumsum(np.diff(d, axis=1, prepend=d[:, :1]) > tol, axis=1)
    i = np.take_along_axis(i, np.lexsort((i, i != rows, group), axis=1), 1)  # by distance group, self first, then index

    if not loop:
        i = i[i != rows].reshape(n, m - 1)

    return i[:, :k]

@singledispatch
def knn(X, k=1, loop=True):
    edges = np.vstack((np.arange(len(X)).repeat(k), _nearest(X, k, loop).flatten()))

    return edges

@knn.register(torch.Tensor)
def _(X, k=1, loop=True):
    idx = torch.from_numpy(_nearest(X.detach().cpu().numpy(), k, loop).flatten())
    edges = torch.vstack((torch.arange(len(X)).repeat_interleave(k), idx))

    return edges

@singledispatch
def knn2D(X, k=1, loop=True):
    '''k-nearest-neighbour edges within each section. X holds (x, y) or (section, x, y) per spot; a spot's
    neighbours are found among the spots of its own section only. Edges are returned in global spot indices,
    section by section in sorted section-id order. Section ids can take any values and spots need not be grouped
    by section (both were assumed in earlier versions, and sections after the second were offset by the size of the
    previous section only).'''
    X = np.concat((np.zeros((n := len(X), 3 - X.shape[1])), X), -1)
    edges = np.zeros((2, n*k), dtype=np.int32)
    start = 0

    for s in np.unique(X[:, 0]):
        idx = np.flatnonzero(X[:, 0] == s)
        end = start + len(idx)*k
        edges[:, start:end] = idx[knn(X[idx, 1:], k, loop)]
        start = end

    return edges

@knn2D.register(torch.Tensor)
def _(X, k=1, loop=True):
    X = torch.cat((torch.zeros((n := len(X), 3 - X.shape[1])), X), -1)
    edges = torch.zeros(2, n*k, dtype=torch.int32)
    start = 0

    for s in X[:, 0].unique():
        idx = (X[:, 0] == s).nonzero().flatten()
        end = start + len(idx)*k
        edges[:, start:end] = idx[knn(X[idx, 1:], k, loop)]
        start = end

    return edges


def neighbour_mean(x, edges, max_values=1 << 31):
    '''Mean of x over the edges into each spot: torch_geometric SimpleConv(aggr='mean')(x, edges), as ATLAS builds the neighbourhood
    of every spot. SimpleConv first copies x once per edge (edges x features values; about 100 GB for the 6.3 million 2 um bins of a
    Visium HD section). When that copy would exceed max_values, the same call runs on blocks of target spots, each with its own edges in
    their original order, so every spot gets the same mean (1.0.3). Smaller inputs take the single call unchanged.'''
    from torch_geometric.nn.conv import SimpleConv

    conv = SimpleConv(aggr='mean')
    n, n_edges = x.shape[0], edges.shape[1]

    if n_edges*x.shape[1] <= max_values:
        return conv(x, edges)

    out = torch.empty_like(x)
    target = edges[1]
    per = max(1, int(max_values//(x.shape[1]*max(1, -(-n_edges//n)))))  # target spots per block

    for a in range(0, n, per):
        b = min(a + per, n)
        keep = ((target >= a) & (target < b)).nonzero().flatten()  # ascending: the edges keep their order
        e = edges[:, keep]
        out[a:b] = conv((x, x[a:b]), torch.stack((e[0], e[1] - a)), size=(n, b - a))

    return out

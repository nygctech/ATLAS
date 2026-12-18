'''
Authors: Craig Fouts, Eva Knežević, Sanja Vicković
License: MIT license
'''

import matplotlib.pyplot as plt
import numpy as np
import torch
from functools import singledispatch
from matplotlib import cm, colormaps, colors
from torch.nn import functional as F
from . import to_list

def _format_data(locs, labels=None):
    if locs.shape[1] < 3:
        locs = np.hstack((np.zeros((len(locs), 1)), locs))

    if labels is None:
        labels = np.ones(len(locs), dtype=np.int32)
    
    return locs, labels

def _format_ax(ax, title=None, aspect='equal', show_ax=True):
    if title is not None:
        ax.set_title(title)

    ax.set_aspect(aspect)

    if not show_ax:
        ax.axis('off')

    return ax

def _make_plot(n_plots=1, labels=None, fig_size=5, colormap=None):
    fig_size = to_list(2, n_plots*fig_size)
    fig, ax = plt.subplots(1, n_plots, figsize=fig_size)
    ax = (ax,) if n_plots == 1 else ax

    if colormap is not None:
        cmap = colormaps.get_cmap(colormap)

        if labels is not None:
            norm = colors.Normalize(labels.min(), labels.max())

            return fig, ax, cmap, norm
        return fig, ax, cmap
    return fig, ax

def show_dataset(locs, labels=None, size=15, fig_size=5, colormap='Set3', aspect='equal', show_ax=False, show_colorbar=False, title=None, path=None, return_plot=False):
    locs, labels = _format_data(locs, labels)
    n_sections = len(np.unique(locs[:, 0]))
    title, size = to_list(n_sections, title, size)
    fig, ax, cmap, norm = _make_plot(n_sections, labels, fig_size, colormap)

    for i, a, t, s in zip(range(n_sections), ax, title, size):
        mask = locs[:, 0] == i
        a.scatter(*locs[mask, 1:].T, s=s, c=cmap(norm(labels[mask])))
        _format_ax(a, t, aspect=aspect, show_ax=show_ax)

    if show_colorbar:
        fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm))

    if path is not None:
        fig.savefig(path, bbox_inches='tight', transparent=True)

    if return_plot:
        return fig, ax
    
    plt.show()

@singledispatch
def show_comparison(locs, labels1, labels2, title1='dataset', title2='predictions', path=None, return_plot=False, **kwargs):
    offset = np.pad(np.ones((len(locs), 1)), ((0, 0), (0, locs.shape[1] - 1)))
    locs, labels = np.concat((locs, locs + offset)), np.concat((labels1, labels2))
    fig, ax = show_dataset(locs, labels, return_plot=True, **kwargs)
    ax[0].set_title(title1)
    ax[1].set_title(title2)
    
    if path is not None:
        fig.savefig(path, bbox_inches='tight', transparent=True)

    if return_plot:
        return fig, ax
    
    plt.show()

@show_comparison.register(torch.Tensor)
def _(locs, labels1, labels2, title1='dataset', title2='predictions', path=None, return_plot=False, **kwargs):
    offset = F.pad(torch.ones((len(locs), 1)), (0, locs.shape[1] - 1))
    locs, labels = np.concat((locs, locs + offset)), np.concat((labels1, labels2))
    fig, ax = show_dataset(locs, labels, return_plot=True, **kwargs)
    ax[0].set_title(title1)
    ax[1].set_title(title2)

    if path is not None:
        fig.savefig(path, bbox_inches='tight', transparent=True)

    if return_plot:
        return fig, ax

    plt.show()

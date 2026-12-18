'''
Authors: Craig Fouts, Eva Knežević, Sanja Vicković
License: MIT license
'''

import torch
from torch import nn, optim
from torch.nn import functional as F
from ..utils import get_kwargs, random_state
from ..utils.sugar import attrmethod

ACTS = {'relu': nn.ReLU, 'prelu': nn.PReLU, 'sigmoid': nn.Sigmoid, 'tanh': nn.Tanh, 'softplus': nn.Softplus, 'softmax': nn.Softmax}
NORMS = {'batch': nn.BatchNorm1d, 'layer': nn.LayerNorm}
OPTIMS = {'adam': optim.Adam, 'sgd': optim.SGD}

class MLP(nn.Sequential):
    @attrmethod
    def __init__(self, *channels, bias=True, norm=None, act=None, drop=0., final_bias=True, final_norm=None, final_act=None, final_drop=0., **kwargs):
        modules = []

        for i in range(1, len(channels) - 1):
            modules.append(self.layer(channels[i - 1], channels[i], bias, norm, act, drop, **kwargs))

        modules.append(self.layer(channels[-2%len(channels)], channels[-1], final_bias, final_norm, final_act, final_drop, **kwargs))
        super().__init__(*modules)

    @staticmethod
    def layer(in_channels, out_channels=None, bias=True, norm=None, act=None, drop=0., **kwargs):
        if out_channels is None:
            out_channels = in_channels

        layer_kwargs = dict(tuple(locals().items())[2:-1], **kwargs)
        modules = [nn.Linear(in_channels, out_channels, bias)]

        if norm is not None:
            norm_kwargs = get_kwargs(norm := NORMS[norm], **layer_kwargs)
            modules.append(norm(out_channels, **norm_kwargs))

        if act is not None:
            act_kwargs = get_kwargs(act := ACTS[act], **layer_kwargs)
            modules.append(act(**act_kwargs))

        if drop > 0.:
            modules.append(nn.Dropout(drop))

        module = nn.Sequential(*modules)

        return module

    def reset_parameters(self):
        for layer in self[0]:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()

class RNN(MLP):
    @attrmethod
    def __init__(self, channels, bias=True, norm=None, act='tanh', drop=0., init='rand', seed=None, **kwargs):
        super().__init__(channels, final_bias=bias, final_norm=norm, final_act=act, final_drop=drop, **kwargs)

        self._state = random_state(seed)

        if isinstance(init, str) and init.lower() in ('rand', 'random'):
            self._init = torch.rand(1, channels, generator=self._state)
        elif isinstance(init, int | float):
            self._init = init*torch.ones(1, channels)
        else:
            self._init = init

    def forward(self, x=None, n_layers=1):
        x = super().forward(self._init if x is None else x)

        for i in range(n_layers):
            x = torch.cat((x, super().forward(x[i - 1:i])))

        return x

class Encoder(nn.Module):
    @attrmethod
    def __init__(self, *channels, bias=True, norm='batch', act='relu', drop=.5, seed=None, **kwargs):
        super().__init__()

        self._state = random_state(seed)
        self._channels = channels if len(channels) > 2 else (channels[0], (channels[0] + channels[-1])//2, channels[-1])
        self._q_net = MLP(*self._channels[:-1], norm=norm, act=act, drop=drop, final_norm=norm, final_act=act, final_drop=drop, **kwargs)
        self._m_net = MLP(*self._channels[-2:], final_bias=bias, final_norm=norm, **kwargs)
        self._s_net = MLP(*self._channels[-2:], final_bias=bias, **kwargs)

    def forward(self, x, return_kld=False):
        q = self._q_net(x)
        m, s_log = self._m_net(q), self._s_net(q)
        s = (.5*s_log).exp()
        z = m + s*torch.randn(m.shape, generator=self._state)

        if return_kld:
            kld = (m**2 + s**2 - s_log - .5).sum()

            return z, kld
        return z

    def reset_parameters(self):
        self._q_net.reset_parameters()
        self._m_net.reset_parameters()
        self._s_net.reset_parameters()

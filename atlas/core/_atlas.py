'''
Authors: Craig Fouts, Eva Knežević, Sanja Vicković
License: MIT license
'''

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch_geometric.nn.conv import SimpleConv
from tqdm import tqdm
from ..nets import OPTIMS, Encoder, MLP, RNN
from ..utils import knn2D, neighbour_mean, pad, relabel, random_state
from ..utils.sugar import attrmethod, buildmethod, checkmethod

class ATLAS(ClusterMixin, BaseEstimator, nn.Module):
    @attrmethod
    def __init__(self, n_topics=-1, min_topics=1, max_topics=None, *, channels=(128, 32), doc_size=16, topic_rate=16., kld_scale=.1, optim='adam', desc=None, seed=None):
        super().__init__()

        self._state = random_state(seed)
        self._channels = (channels,) if isinstance(channels, int) else channels
        self._desc = self.__class__.__name__ if desc is None else desc
        self.n_topics_ = n_topics if n_topics > 0 else min_topics

    @attrmethod('_')
    def _build(self, x, locs, learn_rate=1e-2, batch_size=16, shuffle=False):
        if batch_size < 0:
            self._batch_size = x.shape[0]//-batch_size

        locs = pad(locs, ((n := 3 - locs.shape[1])*(n > 0), 0))
        self._data = neighbour_mean(x, knn2D(locs, self.doc_size).long())  # SimpleConv(aggr='mean'), in blocks when large (1.0.3)
        self._loader = DataLoader(self._data, self._batch_size, shuffle)
        self._in_channels, self._out_channels = x.shape[1], self._channels[-1]
        self._encoder = Encoder(self._in_channels, *self._channels, act='prelu', seed=self._state)
        self._dt_net = RNN(self._out_channels, act='prelu', seed=self._state)
        self._tw_net = RNN(self._out_channels, act='prelu', seed=self._state)
        self._decoder = MLP(self._out_channels, self._in_channels, bias=False)
        self._optim = OPTIMS[self.optim](self.parameters(), lr=learn_rate)
        self.loss_log_, self.topic_log_ = [], []

        self.rate_log_ = []

        self.train()

    def _generate(self, z=None, n_topics=-1):
        if n_topics == -1:
            n_topics = self.n_topics_

        w = self._decoder(self._tw_net(n_layers=n_topics))

        if z is not None:
            x = F.softmax(z@self._dt_net(n_layers=n_topics).T, 1)@w

            return x, w
        return w

    def _decrement(self, n_used):
        if self.n_topics_ <= self.min_topics:
            return False
        if self.n_topics_ <= n_used:
            return False
        return True

    def _increment(self, rate):
        if self.max_topics is not None and self.max_topics <= self.n_topics_:
            return False
        if self.topic_rate <= 0 or rate < 1./self.topic_rate:
            return False
        return True

    def _update(self, n_used, rate):
        if self._decrement(n_used):
            # self.n_topics_ -= 1
            pass
        if self._increment(rate):
            self.n_topics_ += 1
            self.reset()

    def _evaluate(self, x, update=False):
        z, kld = self._encoder(x, return_kld=True)
        x_K, _ = self._generate(z, self.n_topics_ + 1)
        loss_K = (x_K - x).square().sum(1)/(n := x.shape[0])
        loss = loss_K.sum() + self.kld_scale*kld

        if update and self.n_topics == -1:
            x_k, w = self._generate(z)
            loss_k = (x_k - x).square().sum(1)/n
            n_used = (x@w.T).argmax(-1).unique().shape[0]
            rate = (loss_k - loss_K).sum()/loss
            self.rate_log_.append(rate.detach())
            self._update(n_used, rate)

        return loss

    def _step(self):
        loss = 0.

        for x in self._loader:
            self._optim.zero_grad()
            x_loss = self._evaluate(x)
            x_loss.backward()
            loss += x_loss.item()
            self._optim.step()

        self._evaluate(self._data, update=True)
        self.topic_log_.append(self.n_topics_)

        return loss

    def _predict(self, train=False):
        if train:
            self.train()
        else:
            self.eval()

        z = self._data@self._generate().T
        topics = z.argmax(1).detach()

        return topics

    def _display(self, step_n=-1):
        assert hasattr(self, 'loss_log_') and len(self.loss_log_) > 0
        assert hasattr(self, 'topic_log_') and len(self.topic_log_) > 0

        if step_n == -1:
            step_n = len(self.loss_log_)

        step_loss, step_topics = self.loss_log_[step_n - 1], self.topic_log_[step_n - 1]
        print(f'{self._desc}:  step={step_n}  loss={step_loss}  topics={step_topics}')

    def reset(self, reset_state=False, reset_logs=False):
        if reset_state:
            self._state = random_state(self.seed)

        if reset_logs:
            self.loss_log_, self.topic_log_ = [], []

        self._loader = DataLoader(self._data, self._batch_size, self._shuffle)
        self._encoder = Encoder(self._in_channels, *self._channels, act='prelu', seed=self._state)
        self._dt_net = RNN(self._out_channels, act='prelu', seed=self._state)
        self._tw_net = RNN(self._out_channels, act='prelu', seed=self._state)
        self._decoder = MLP(self._out_channels, self._in_channels, bias=False)
        self._optim = OPTIMS[self.optim](self.parameters(), lr=self._learn_rate)

    @checkmethod
    @buildmethod
    def fit(self, x, locs, y=None, n_steps=-1, min_steps=500, max_steps=10000, learn_rate=1e-2, batch_size=16, shuffle=False, verbosity=1, display_rate=10):        
        if n_steps == -1:
            n_steps = max_steps
        
        for self._step_n in tqdm(steps := range(n_steps), self._desc) if verbosity == 1 else steps:
            self.loss_log_.append(self._step())

            if verbosity > 1 and self.step_n%display_rate == 0:
                self._display()

            if n_steps == -1 and self._step_n > min_steps and np.unique(self.topic_log_[-min_steps:]).shape[0] == 1:
                break

        self.labels_ = relabel(self._predict(), y)

        return self
    
    def fit_predict(self, x, locs, y=None, n_steps=-1, min_steps=500, max_steps=10000, learn_rate=1e-2, batch_size=16, shuffle=False, verbosity=1, display_rate=10):
        self.fit(x, locs, y, n_steps, min_steps, max_steps, learn_rate, batch_size, shuffle, verbosity, display_rate)

        return self.labels_

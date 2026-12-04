# adapted from https://github.com/david3684/flm (apache-2.0)

import torch
from timm.scheduler import CosineLRScheduler


class CosineDecayWarmupLRScheduler(CosineLRScheduler,
                                   torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_epoch = -1
        self.step(epoch=0)

    def step(self, epoch=None):
        self._last_epoch = self._last_epoch + 1 if epoch is None else epoch
        if self.t_in_epochs:
            super().step(epoch=self._last_epoch)
        else:
            super().step_update(num_updates=self._last_epoch)

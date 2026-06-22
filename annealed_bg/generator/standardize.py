import math

import torch
from bgflow import Flow


class StandardizerFlow(Flow):
    def __init__(self, std: float):
        super().__init__()

        self.std: float = std

    def _forward(self, *zs, **kwargs):  # Sampling
        assert len(zs) == 1
        z = zs[0]

        x = z * self.std
        log_jac_det = torch.full(
            (z.shape[0], 1), math.log(self.std) * z.shape[1], device=z.device
        )

        return x, log_jac_det

    def _inverse(self, *xs, **kwargs):
        assert len(xs) == 1
        x = xs[0]

        z = x / self.std
        log_jac_det = torch.full(
            (x.shape[0], 1), -math.log(self.std) * x.shape[1], device=x.device
        )

        return z, log_jac_det

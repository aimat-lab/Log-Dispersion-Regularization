import torch
import torch.nn as nn


class LambdaModule(nn.Module):
    def __init__(self, lambd: callable):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lambd(x)

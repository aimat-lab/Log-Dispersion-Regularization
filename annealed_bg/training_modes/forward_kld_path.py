import torch
from bgflow import BoltzmannGenerator

from annealed_bg.config.training_modes.forward_kld_path import (
    ForwardKLDPathTrainingModeConfig,
)
from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.training_modes.base import TrainingMode


def forward_kld_path_loss(
    generator: BoltzmannGenerator,
    batch: torch.Tensor,
    main_temp: float,
):
    x1 = batch.detach().clone().requires_grad_()  # Shape (N, D)

    *z1, log_jac = generator._flow.forward(x1, inverse=True)
    logq = (-generator._prior.energy(*z1) + log_jac).view(-1)
    actions = generator._target.energy(x1, temperature=main_temp).view(-1)

    nlwt = logq + actions  # Negative log-weights, Shape (N,)
    grad = torch.autograd.grad(nlwt.mean(), x1)[0]  # Shape (N, D)

    for i in range(len(z1)):
        z1[i] = z1[i].detach().clone().requires_grad_()  # Shape (N, D)

    x_, _ = generator._flow.forward(*z1, inverse=False)  # Shape (N, D)
    gradterm = (x_ * grad.detach()).reshape((batch.shape[0], -1)).sum()

    loss = (-logq.detach() - actions.detach()).mean() + gradterm - gradterm.detach()
    return loss


class ForwardKLDPathTrainingMode(TrainingMode):
    def __init__(
        self,
        config: ForwardKLDPathTrainingModeConfig,
        system: System,
        generator: BoltzmannGenerator,
        main_temp: float,
    ):
        TrainingMode.__init__(self)

        self._config = config
        self._system = system
        self.generator = generator
        self._main_temp = main_temp

    @property
    def config(self) -> ForwardKLDPathTrainingModeConfig:
        """
        Configuration object for the training mode.
        """
        return self._config

    @property
    def main_temp(self) -> float:
        return self._main_temp

    @property
    def energy_calls_counter(self) -> int:
        """
        NO. target energy calls so far.
        """
        return 0

    @property
    def needs_samples(self) -> bool:
        """
        Whether the training mode needs samples from the target distribution to calculate the loss.
        """
        return True

    def calculate_loss(
        self, current_i: int | None = None, batch: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict]:
        """Calculate the loss for the current iteration.

        Args:
            current_i (int): Current training iteration.
            batch (torch.Tensor, optional): Batch of samples. Defaults to None.

        Returns:
            tuple[torch.Tensor, dict]: Loss value and additional metrics.
        """

        # This loss was adapted from the original implementation:
        # https://github.com/lenz3000/unified-path-gradients/blob/to-publish/unified_path/loss.py

        assert batch is not None

        batch = (
            self._system.apply_augmentation(
                batch
            )  # If augmentations are turned off, this will just remove the COM from the batch
            if isinstance(self._system, MolecularSystem)
            else batch
        )

        return (
            forward_kld_path_loss(self.generator, batch, main_temp=self._main_temp),
            {},
        )

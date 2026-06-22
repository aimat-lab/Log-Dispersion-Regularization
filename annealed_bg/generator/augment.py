import math
from typing import Optional

import torch
from scipy.spatial.transform import Rotation as R


class RotationTranslationAugmentation(torch.nn.Module):
    def __init__(
        self,
        sigma: Optional[float] = None,
        rotation_augmentation: bool = True,
        COM_augmentation: bool = True,
    ):
        """
        Args:
            sigma: Standard deviation of COM translation. None means it is set to sigma=1/sqrt(#atoms)
            rotation_augmentation: If True, apply random rotations
            COM_augmentation: If True, apply random COM translation. If False, just set COM to zero.
        """

        super().__init__()
        self._sigma = sigma
        self._rotation_augmentation = rotation_augmentation
        self._COM_augmentation = COM_augmentation

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        """
        Add Gaussian noise to the center-of-mass and apply a random rotation.
        See paper "Scalable Equilibrium Sampling with Sequential Boltzmann Generators" for details.

        Args:
            samples (torch.Tensor): Shape (batch, #atoms * 3)

        Returns:
            torch.Tensor: Augmented samples of shape (batch, #atoms * 3)
        """

        assert len(samples.shape) == 2
        batch, samples_dim = samples.shape

        spatial_dim = 3
        assert (
            samples_dim % spatial_dim == 0
        ), "Dim must factor into #atoms and 3 (spatial dimensions)"

        n_atoms = samples_dim // spatial_dim

        if self._sigma is None:
            sigma = 1 / math.sqrt(n_atoms)
        else:
            sigma = self._sigma
        assert sigma > 0

        samples = samples.reshape((batch, n_atoms, spatial_dim))

        # Center of mass per molecule
        center_of_mass = samples.mean(dim=1)

        # Remove center-of-mass
        samples = samples - center_of_mass.unsqueeze(1)  # (batch, #atoms, 3)

        # Apply rotation if enabled
        if self._rotation_augmentation:
            # Create <batch>-many 3x3 rotation matrices with the same
            # dtype and device as samples. Center-of-mass stays unaffected (stays zero)
            # rotation shape: (batch, 3, 3)
            rotation = torch.tensor(R.random(batch).as_matrix()).to(samples)
            samples = torch.einsum("bij,bki->bkj", rotation, samples)

        # Apply COM translation if enabled
        # If COM_augmentation is False, COM remains at zero (already removed above)
        if self._COM_augmentation:
            # Sample random 3D translation per molecule
            translation = torch.randn((batch, 1, 3)) * sigma
            translation = translation.to(samples)  # move to device of samples

            # Apply random translation
            samples = samples + translation

        samples = samples.flatten(1)  # (batch, #atoms * 3)
        return samples

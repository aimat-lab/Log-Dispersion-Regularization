import os
import numpy as np
import torch
import torch.nn as nn


class ComparableGMM(nn.Module):
    """
    This GMM implementation uses pre-defined means, scales and logits (unnormalized log component weights)
    to make comparison with other benchmark repositories comparable.
    """

    def __init__(
        self,
        means: np.ndarray,
        scales: np.ndarray,
        logits: np.ndarray,
        n_test_set_samples: int = 1000,
        use_gpu=True,
    ):
        """
        Initialize a Gaussian Mixture Model (GMM) distribution with diagonal covariance.

        Args:
            means (np.ndarray): Array of component means with shape
                (num_components, dim), where `num_components` is the number
                of Gaussian components and `dim` is the dimensionality of each component.
            scales (np.ndarray): Array of diagonal standard deviations with shape
                (num_components, dim). Each row corresponds to a component's standard deviations.
            logits (np.ndarray): Array of unnormalized log mixture weights with shape (num_components,).
            n_test_set_samples (int, optional): Number of samples to generate for a test set.
                Defaults to 1000.
            use_gpu (bool, optional): Whether to move tensors to GPU if available. Defaults to True.
        """
        super().__init__()

        self.n_mixes = means.shape[0]
        self.dim = means.shape[1]
        self.n_test_set_samples = n_test_set_samples

        self.cat_probs: torch.Tensor
        self.locs: torch.Tensor
        self.scale_trils: torch.Tensor
        self.register_buffer("cat_probs", torch.from_numpy(logits))
        self.register_buffer("locs", torch.from_numpy(means))
        self.register_buffer("scale_trils", torch.diag_embed(torch.from_numpy(scales)))

        self._scales = scales

        self.device = "cuda" if use_gpu else "cpu"
        self.to(self.device)

    def to(self, device):
        if device == "cuda":
            if torch.cuda.is_available():
                self.cuda()
        else:
            self.cpu()

    @property
    def distribution(self):
        mix = torch.distributions.Categorical(self.cat_probs)
        com = torch.distributions.MultivariateNormal(
            self.locs, scale_tril=self.scale_trils, validate_args=False
        )
        return torch.distributions.MixtureSameFamily(
            mixture_distribution=mix, component_distribution=com, validate_args=False
        )

    def get_distribution_2D(self, dim1: int, dim2: int):
        locs = self.locs[:, (dim1, dim2)]
        scale_trils = torch.diag_embed(
            torch.from_numpy(self._scales[:, (dim1, dim2)]).to(self.device)
        )

        mix = torch.distributions.Categorical(self.cat_probs)
        com = torch.distributions.MultivariateNormal(
            locs, scale_tril=scale_trils, validate_args=False
        )

        return torch.distributions.MixtureSameFamily(
            mixture_distribution=mix, component_distribution=com, validate_args=False
        )

    @property
    def test_set(self) -> torch.Tensor:
        return self.sample((self.n_test_set_samples,))

    def log_prob(self, x: torch.Tensor):
        log_prob = self.distribution.log_prob(x)
        return log_prob

    def sample(self, shape=(1,)):
        return self.distribution.sample(shape)


def load_gmm_initialization(initialization_path: str):
    assert os.path.exists(
        initialization_path
    ), f"GMM initialization path '{initialization_path}' not found"
    data = np.load(initialization_path)
    return data

import itertools

import torch
import torch.nn as nn
import torch.nn.functional as f
from fab.target_distributions.base import TargetDistribution


class GMM(nn.Module, TargetDistribution):
    def __init__(
        self,
        dim,
        n_mixes,
        loc_scaling,
        log_var_scaling=0.1,
        seed=0,
        n_test_set_samples=1000,
        use_gpu=True,
        rel_beta=1.0,
    ):
        super(GMM, self).__init__()

        self.seed = seed
        self.n_mixes = n_mixes
        self.dim = dim
        self.n_test_set_samples = n_test_set_samples
        self._rel_beta = rel_beta
        self.max_log_p = None
        self.loc_scaling = loc_scaling

        mean = (torch.rand((n_mixes, dim)) - 0.5) * 2 * loc_scaling
        log_var = torch.ones((n_mixes, dim)) * log_var_scaling

        self.register_buffer("cat_probs", torch.ones(n_mixes))
        self.register_buffer("locs", mean)
        self.register_buffer("scale_trils", torch.diag_embed(f.softplus(log_var)))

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

    @property
    def test_set(self) -> torch.Tensor:
        return self.sample((self.n_test_set_samples,))

    def log_prob(self, x: torch.Tensor):
        log_prob = self.distribution.log_prob(x)
        # Very low probability samples can cause issues (we turn off validate_args of the
        # distribution object which typically raises an expection related to this.
        # We manually decrease the distributions log prob to prevent them having an effect on
        # the loss/buffer.
        mask = torch.zeros_like(log_prob)
        mask[log_prob < -1e4] = -torch.tensor(float("inf"))
        log_prob = log_prob + mask
        return log_prob * self._rel_beta

    def _get_max_log_p_using_grid(self, N=500):
        # Get min energy (max probability) for use in the rejection sampling

        bounds = (-self.loc_scaling * 1.4, self.loc_scaling * 1.4)
        x_points_dim1 = torch.linspace(bounds[0], bounds[1], N, device=self.device)
        x_points_dim2 = x_points_dim1
        x_points = torch.tensor(
            list(itertools.product(x_points_dim1, x_points_dim2)), device=self.device
        )

        log_p_x = self.log_prob(x_points).detach()
        log_p_x_max = torch.max(log_p_x)

        return log_p_x_max

    def _rejection_sample(self, shape):
        samples = torch.zeros(shape + (self.dim,), device=self.device)
        n_samples = samples.shape[0]
        bounds = (-self.loc_scaling * 1.4, self.loc_scaling * 1.4)
        n_accepted = 0

        if self.max_log_p is None:
            self.max_log_p = self._get_max_log_p_using_grid()

        while n_accepted < n_samples:
            points = (
                torch.rand((n_samples, self.dim), device=self.device)
                * (bounds[1] - bounds[0])
                + bounds[0]
            )

            log_p = self.log_prob(points)
            u = torch.rand(n_samples, device=self.device)
            p = torch.exp(
                log_p - (self.max_log_p + 3.0)
            )  # Add some extra margin to be safe

            accept = u < p

            # Watch out for the case where we have more samples than we need
            if n_accepted + accept.sum() > n_samples:
                samples[n_accepted:n_samples] = points[accept][: n_samples - n_accepted]
                n_accepted = n_samples
            else:
                samples[n_accepted : n_accepted + accept.sum()] = points[accept]

            n_accepted += accept.sum().item()

        return samples

    def sample(self, shape=(1,)):
        if self._rel_beta == 1.0:
            return self.distribution.sample(shape)
        else:
            # Need to use rejection sampling to sample at a different temperature:
            samples = self._rejection_sample(shape)
            return samples

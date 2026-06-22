import math
from typing import Dict, Literal, Optional

import bgflow as bg
import matplotlib.pyplot as plt
import numpy as np
import torch
from fab.utils.plotting import plot_contours, plot_marginal_pair

from annealed_bg.config.system import GMMConfig
from annealed_bg.systems.base import System
from annealed_bg.systems.gmm.gmm import GMM
from annealed_bg.utils.seeding import temporary_seed
from annealed_bg.utils.wandb import log_figure

from .comparable_gmm import ComparableGMM, load_gmm_initialization


def create_FAB_gmm_target(n_test_set_samples: int = 1000, rel_beta: float = 1.0) -> GMM:
    with temporary_seed(0):  # To get the same system as in FAB
        target = GMM(
            dim=2,
            n_mixes=40,
            loc_scaling=40,
            log_var_scaling=1.0,
            n_test_set_samples=n_test_set_samples,
            rel_beta=rel_beta,
        )

    return target


class GMMSystem(System):
    def __init__(
        self,
        system_temp: float,
        config: GMMConfig,
    ):
        self._config = config

        if config.initialization_path is None:
            assert config.dim == 2, "Only 2D FAB GMM supported as default"

            target = create_FAB_gmm_target(rel_beta=1.0 / system_temp)
        else:
            assert system_temp == 1.0, "Only T = 1.0 supported for ComparableGMM"
            init_data = load_gmm_initialization(config.initialization_path)
            target = ComparableGMM(**init_data)

            assert (
                target.dim == config.dim
            ), "Initialization data does not match specified dim"

        print(f"Created GMM system with {target.dim} dimensions")

        target.to("cuda")
        self._target = target

        def wrapped_energy_fn(xs, temperature=None):
            xs_cuda = xs.to("cuda")
            target_log_probs = target.log_prob(xs_cuda)
            target_log_probs = target_log_probs.to(xs.device)

            if temperature is None:
                return -1.0 * target_log_probs.view(-1, 1)
            else:
                return -1.0 * target_log_probs.view(-1, 1) * system_temp / temperature

        super().__init__(
            wrapped_energy_fn,
            torch.Size([target.dim]),
            energy_bridge=None,
            system_name="gmm",
        )

        self._IC_shape_info = bg.ShapeDictionary()
        self._IC_shape_info[bg.TARGET] = (target.dim,)

    def generate_online_dataset(
        self, temperature: float, n_samples: int
    ) -> Optional[torch.Tensor]:
        """
        Samples a dataset online for a given temperature.
        Return None if sampling at a specific temperature is not possible.
        """
        if math.isclose(temperature, 1.0):
            return self._target.sample((n_samples,))
        else:
            return None

    @property
    def IC_shape_info(self) -> bg.ShapeDictionary:
        return self._IC_shape_info

    @property
    def scale_and_shift_after_flow(self) -> tuple[float, float] | None:
        return self._config.scale_and_shift_after_flow

    @property
    def spline_range(self) -> tuple[float, float] | None:
        return [0.0, 1.0]

    def get_prior_type_and_kwargs(
        self, transform_type: Literal["spline", "rnvp"]
    ) -> tuple[dict, dict]:

        prior_type = dict()
        prior_kwargs = dict()

        if self._config.prior_type == "normal":
            if transform_type == "spline":
                assert self._config.prior_normal_mean is not None
                assert self._config.prior_normal_std is not None

                prior_type[bg.TARGET] = bg.TruncatedNormalDistribution
                prior_kwargs[bg.TARGET] = {
                    "mu": self._config.prior_normal_mean,
                    "sigma": self._config.prior_normal_std,
                    "lower_bound": 0.0,
                    "upper_bound": 1.0,
                }
            else:
                assert self._config.prior_normal_mean is not None
                assert self._config.prior_normal_std is not None

                prior_type[bg.TARGET] = bg.NormalDistribution
                prior_kwargs[bg.TARGET] = {
                    "mean": self._config.prior_normal_mean
                    * torch.ones(
                        self._target.dim,
                    ),
                    "cov": self._config.prior_normal_std**2
                    * torch.eye(self._target.dim),
                }
        elif self._config.prior_type == "uniform":
            if transform_type == "spline":
                prior_type[bg.TARGET] = bg.UniformDistribution
                dim = self._target.dim
                prior_kwargs[bg.TARGET] = {
                    "low": torch.zeros((dim,)),
                    "high": torch.ones((dim,)),
                }
            else:
                raise ValueError("Uniform prior only supported with spline transforms")

        return prior_type, prior_kwargs

    def _compute_mode_descriptor(self, samples: torch.Tensor):
        component_counter = torch.zeros(self._target.locs.shape[0])
        for i in range(samples.shape[0]):
            cmp_idx = self._target.distribution.component_distribution.log_prob(
                samples[i]
            ).argmax()
            component_counter[cmp_idx] += 1
        return component_counter

    def _compute_emc(self, model_samples: torch.Tensor):
        component_counts: torch.Tensor = self._compute_mode_descriptor(model_samples)
        component_probs = component_counts / model_samples.shape[0]
        component_probs += 1e-10  # for the case where a mode doesn't get any samples (log(0) is not defined)

        emc = -(
            component_probs
            * (component_probs.log() / math.log(component_probs.shape[0]))
        ).sum()
        return emc

    def evaluate_extra(
        self,
        model_samples: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Additional system-specific metric computation.
        """
        metrics = {}
        metrics["emc"] = self._compute_emc(model_samples.cuda()).item()
        return metrics

    def plot_IC_marginals(
        self,
        flow_data: torch.Tensor | None,
        ground_truth_data: torch.Tensor,
        tag: str,
        current_i: int | None = None,
        flow_data_weights: torch.Tensor | None = None,
        data_range: list | None = None,
        plot_as_free_energy: bool = False,
        marginals_2D: list | None = None,
        marginals_2D_vmax: float = 6.5,
        dpi_marginals=50,
        dpi_2D_marginal=100,
        report_wandb: bool = False,
        output_dir: str | None = None,
        do_calculate_2D_marginal_kld: bool = False,
        is_big_eval: bool = False,
    ):
        if flow_data_weights is not None:
            # Resample the dataset for visualization of the reweighted distribution.

            # Switch to numpy to avoid 2^24 elements limit of torch.multinomial:
            weights_np = np.float64(flow_data_weights.view(-1).numpy())

            weights_np /= np.sum(weights_np)

            indices = np.random.choice(
                np.arange(flow_data_weights.size(0)),
                size=flow_data_weights.size(0),
                replace=True,
                p=weights_np,
            )
            indices = torch.from_numpy(indices)

            flow_data = flow_data[indices]

        alpha = 0.3
        plotting_bounds = self._config.plotting_bounds

        plt.set_cmap("viridis")

        if isinstance(self._target, ComparableGMM):
            dim = self._target.dim
            if dim == 2:
                proj_dims = [(0, 1)]
            elif dim == 3:
                proj_dims = [(0, 1), (1, 2), (0, 2)]
            elif dim == 4:
                proj_dims = [(0, 1), (1, 2), (2, 3), (0, 3)]
            elif dim == 5:
                proj_dims = [(0, 1), (2, 3), (3, 4), (0, 4)]
            else:
                proj_dims = [(0, 1), (2, 3), (3, 4), (4, 5)]
        else:
            proj_dims = [(0, 1)]

        for dim1, dim2 in proj_dims:
            fig, ax = plt.subplots()

            if isinstance(self._target, ComparableGMM):
                proj_dist = self._target.get_distribution_2D(dim1, dim2)
            else:  # 2D FAB GMM
                proj_dist = self._target.distribution

            # Plot ground truth density
            plot_contours(
                lambda x: proj_dist.log_prob(x.cuda()).detach().cpu(),
                bounds=plotting_bounds,
                ax=ax,
                n_contour_levels=50,
                grid_width_n_points=200,
            )

            # Plot samples
            plot_marginal_pair(
                flow_data,
                ax=ax,
                marginal_dims=(dim1, dim2),
                bounds=plotting_bounds,
                alpha=alpha,
            )

            if self._target.dim > 2:
                suffix = f"_marginal_{dim1}_{dim2}"
            else:
                suffix = ""  # no marginal suffix for 2D

            log_figure(
                tag=f"{tag}_scatter{suffix}",
                current_i=current_i,
                fig=plt.gcf(),
                write_pickle=False,
                report_wandb=report_wandb,
                output_dir=output_dir,
                dpi=200,
            )

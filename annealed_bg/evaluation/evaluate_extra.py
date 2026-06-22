import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import wandb
from matplotlib import pyplot as plt

from annealed_bg.evaluation.metrics import (
    calculate_elbo,
    calculate_reverse_ESS_unclipped,
    calculate_target_logZ,
)
from annealed_bg.evaluation.utils import get_resampled_indices_categorical
from annealed_bg.evaluation.wasserstein import (
    compute_energy_wasserstein_metrics,
    compute_torus_wasserstein,
)
from annealed_bg.systems.base import System
from annealed_bg.systems.gmm.system import GMMSystem
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.utils.wandb import log_figure


def evaluate_extra(
    system: System,
    model_samples: torch.Tensor,
    model_log_probs: torch.Tensor,
    weights: torch.Tensor,
    target_log_probs: torch.Tensor,
    gt_samples: torch.Tensor,
    gt_target_log_prob: torch.Tensor,
    current_i: int,
    report_wandb: bool,
    output_dir: str | None = None,
    elbo_clipping_fraction: float = 0.0,
    prefix: str = "extra",
) -> Dict[str, float]:
    """
    Compute additional evaluation metrics for comparing model-generated samples
    against ground-truth samples from a target distribution.

    This function is intended for diagnostics and detailed analysis beyond
    standard loss/likelihood values. Metrics may include:
    - Energy histograms of samples under target and model distributions
    - Wasserstein distances between model and ground-truth sample sets
    - Comparisons of log-probabilities across distributions
    - Other experiment-specific diagnostics

    Args:
        system (System):
            A `System` object providing domain-specific methods
            (e.g., energy computation, distance metrics, or visualization).
        model_samples (torch.Tensor):
            Tensor of shape (N, D) containing samples generated from the model,
            where `N` is the number of samples and `D` the dimensionality.
        model_log_probs (torch.Tensor):
            Tensor of shape (N,) with model log-probabilities of `model_samples`.
        weights (torch.Tensor):
            Tensor of shape (N,) with IS weights of `model_samples`.
            These are used for reweighted torus metrics, and energy histogram plotting and metrics.
            They might have been clipped previously.
        target_log_probs (torch.Tensor):
            Tensor of shape (N,) with log-probabilities of `model_samples`
            under the target distribution.
        gt_samples (torch.Tensor):
            Tensor of shape (M, D) containing reference samples from the
            ground-truth target distribution.
        gt_target_log_prob (torch.Tensor):
            Tensor of shape (M,) with log-probabilities of `gt_samples`
            under the target distribution.
    """

    N_Wasserstein_2D_samples = 10000  # Limit this due to performance reasons
    metrics: Dict[str, float] = {}

    # --------------- Plot energy histogram ---------------
    # Decrease bin-size to make histogram less noisy for small datasets
    bins = max(model_samples.shape[0] / 100, 20)
    bins = min(bins, 100)  # not more than 100 bins
    bins = int(bins)

    plot_range = None
    if isinstance(system, MolecularSystem):
        bins = 100
        if system.system_name == "aldp":
            plot_range = (-70.0, 0.0)
        elif system.system_name == "tetra":
            plot_range = (-35.0, 50.0)
        elif system.system_name == "hexa":
            plot_range = (-35.0, 120)
        elif system.system_name == "ELIL":
            plot_range = (-380.0, -250.0)

    plot_energy_hist(
        key=f"energy_hist",
        weights=weights,
        target_log_probs=target_log_probs,
        gt_target_log_prob=gt_target_log_prob,
        current_i=current_i,
        report_wandb=report_wandb,
        output_dir=output_dir,
        prefix=prefix,
        plot_range=plot_range,
        bins=bins,
    )

    if isinstance(system, GMMSystem):
        gmm_metrics = system.evaluate_extra(
            model_samples=model_samples,
        )
        # Add prefix for logging
        prefixed_gmm_metrics = {
            f"{prefix}/{key}": value for key, value in gmm_metrics.items()
        }
        metrics.update(prefixed_gmm_metrics)

    # ---- Compute Wasserstein distances on Ramachandrans and energy histogram ----:
    if isinstance(system, MolecularSystem):
        # This metric is only defined on molecular systems
        # It is the wasserstein distance between the empirical
        # distributions defined by the model/ground-truth samples
        # on the dihedral and torsion angles.
        # These are periodic, which means that a distance must be defined
        # that respects the periodic boundary conditions (distance on 2d torus).
        t_ws_2, t_ws_2_resampled = estimate_torus_wasserstein_2_ramachandran(
            model_samples=model_samples,
            weights=weights,
            gt_samples=gt_samples,
            n_samples=N_Wasserstein_2D_samples,
            system=system,
        )
        metrics[f"{prefix}/T-Wasserstein-2"] = t_ws_2
        metrics[f"{prefix}/resampled-T-Wasserstein-2"] = t_ws_2_resampled

    start = time.time()
    energy_ws_metrics = compute_energy_wasserstein_metrics(
        weights=weights,
        target_log_prob=target_log_probs,
        gt_target_log_prob=gt_target_log_prob,
        prefix=prefix,
    )
    print("Computing energy Wasserstein metrics took", time.time() - start, "seconds")
    metrics.update(energy_ws_metrics)

    # --------------- Compute other metrics (using non-clipped weights calculated directly from target and model log probs) ---------------

    # Note: In case of COM augmentations (with tarflow), this does not make much sense, since the target_log_probs here are WITHOUT the COM adjustment => very bad ESS etc.
    if not (isinstance(system, MolecularSystem) and system._COM_augmentation):
        log_weights = target_log_probs - model_log_probs
        target_logZ = calculate_target_logZ(log_weights)
        metrics.update({f"{prefix}/target_logZ": target_logZ})

        ELBO, ELBO_clipped = calculate_elbo(
            log_weights=log_weights,
            clipping_fraction=elbo_clipping_fraction,
        )
        metrics.update({f"{prefix}/ELBO": ELBO, f"{prefix}/ELBO_clipped": ELBO_clipped})

        rev_ess_unclipped = calculate_reverse_ESS_unclipped(log_weights)
        metrics.update({f"{prefix}/rev_ess_unclipped": rev_ess_unclipped})

    if report_wandb:
        wandb.log(metrics, step=current_i)

    return metrics


def estimate_torus_wasserstein_2_ramachandran(
    model_samples: torch.Tensor,
    weights: torch.Tensor,
    gt_samples: torch.Tensor,
    n_samples: int,
    system: MolecularSystem,
):
    # Resample model samples categorically according to weights
    indices = get_resampled_indices_categorical(weights, n_samples)
    resampled_model_samples = model_samples[indices].reshape((n_samples, -1, 3))

    model_samples = model_samples[:n_samples].reshape(
        (n_samples, -1, 3)
    )  # Non-resampled
    gt_samples_ws = gt_samples[:n_samples].reshape((n_samples, -1, 3))

    t_wasserstein_2 = compute_torus_wasserstein(
        gt_samples_ws,
        model_samples,
        system.openmm_system.mdtraj_topology,
    )
    t_wasserstein_2_resampled = compute_torus_wasserstein(
        gt_samples_ws,
        resampled_model_samples,
        system.openmm_system.mdtraj_topology,
    )
    return t_wasserstein_2, t_wasserstein_2_resampled


def plot_energy_hist(
    key: str,
    weights: torch.Tensor,
    target_log_probs: torch.Tensor,
    gt_target_log_prob: torch.Tensor,
    current_i: int | None = None,
    report_wandb: bool = False,
    output_dir: str | None = None,
    plot_range: Optional[Tuple[float, float]] = None,
    prefix: str = "extra",
    bins: int = 100,
):
    """
    Args:
        key (str): Identifier for naming outputs.
        weights (torch.Tensor): (N,) weights of model samples.
        target_log_probs (torch.Tensor): (N,) target log-probs of model samples.
        gt_target_log_prob (torch.Tensor | None): (M,) target log-probs of ground-truth samples.
        current_i (int | None): Iteration index for logging.
        report_wandb (bool): Whether to log plots to Weights & Biases.
        output_dir (str | None): Directory to store plots/data if not using W&B.
        plot_range (Tuple[float, float] | None): Plotting range of histogram (everything else is cut off).
        prefix (str): Prefix for logging tags.
        bins (int): The number of bins for the histogram.
    """

    weights: np.ndarray = weights.numpy()
    weights = weights / np.sum(weights)

    target_energies: np.ndarray = -target_log_probs.flatten().detach().cpu().numpy()
    gt_energies: np.ndarray = -gt_target_log_prob.flatten().detach().cpu().numpy()

    # ---- collect all distributions ----
    energy_values: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]] = {
        "target_energies": (target_energies, None),
        "gt_target_energies": (gt_energies, None),
        "reweighted_target_energies": (target_energies, weights),
    }

    if plot_range is None:
        # ---- determine plotting bounds automatically ----
        alpha = 0.5  # 50% extra on each side
        quantile_lowers = []
        quantile_uppers = []

        for values, _ in energy_values.values():
            q_low, q_high = np.quantile(values, [0.01, 0.99])
            span = q_high - q_low
            quantile_lowers.append(q_low - alpha * span)
            quantile_uppers.append(q_high + alpha * span)

        lower = min(quantile_lowers)
        upper = max(quantile_uppers)
    else:
        lower, upper = plot_range

    # ---- plot all distributions together ----
    fig, ax = plt.subplots(figsize=(8, 6))

    figure_data = {}
    for name, (values, weights) in energy_values.items():
        heights, bin_edges = np.histogram(
            values,
            bins=bins,
            range=(lower, upper),
            density=True,
            weights=weights,
        )

        figure_data[name] = {
            "heights": heights,
            "bin_edges": bin_edges,
        }

        ax.step(
            bin_edges[:-1], heights, where="mid", linewidth=2, alpha=0.7, label=name
        )

    # ---- Finish plot for logging ----
    ax.legend()
    ax.set_title(f"Energy histogram", fontsize=16)
    ax.set_xlabel("Energy $k_B T$", fontsize=12)
    ax.set_ylabel("Density")

    # ---- save / log ----
    log_figure(
        tag=f"{prefix}/{key}",
        current_i=current_i,
        fig=fig,
        write_pickle=False,
        report_wandb=report_wandb,
        output_dir=output_dir,
        dpi=150,
        figure_data=figure_data,
    )

    plt.close(fig)

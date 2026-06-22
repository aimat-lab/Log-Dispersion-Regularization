from typing import Optional

import mdtraj as md
import numpy as np
import ot as pot
import torch

from annealed_bg.evaluation.optimal_transport import torus_wasserstein
from annealed_bg.evaluation.utils import get_resampled_indices_categorical


def get_phi_psi_vectors(samples, topology):
    samples = samples.cpu()
    traj_samples = md.Trajectory(samples, topology=topology)
    phis = md.compute_phi(traj_samples)[1]
    psis = md.compute_psi(traj_samples)[1]
    return phis, psis


def compute_torus_wasserstein(
    ground_truth_cart: torch.Tensor,
    flow_samples_cart: torch.Tensor,
    topology: md.Topology,
) -> float:
    phis_true, psis_true = get_phi_psi_vectors(ground_truth_cart, topology)
    x_true = torch.cat(
        [torch.from_numpy(phis_true), torch.from_numpy(psis_true)], dim=1
    )

    phis_pred, psis_pred = get_phi_psi_vectors(flow_samples_cart, topology)
    x_pred = torch.cat(
        [torch.from_numpy(phis_pred), torch.from_numpy(psis_pred)], dim=1
    )

    t_wasserstein_2 = torus_wasserstein(x_true, x_pred)

    return t_wasserstein_2


# From POT library, modified such that we can pass check_marginals down to emd_1d
def emd2_1d(
    x_a,
    x_b,
    a=None,
    b=None,
    metric="sqeuclidean",
    p=1.0,
    dense=True,
    log=False,
    check_marginals=True,
):
    G, log_emd = pot.emd_1d(
        x_a=x_a,
        x_b=x_b,
        a=a,
        b=b,
        metric=metric,
        p=p,
        dense=dense and log,
        log=True,
        check_marginals=check_marginals,
    )
    cost = log_emd["cost"]
    if log:
        log_emd = {"G": G}
        return cost, log_emd
    return cost


def compute_energy_wasserstein_metrics(
    weights: torch.Tensor,
    target_log_prob: torch.Tensor,
    gt_target_log_prob: torch.Tensor,
    prefix: str,
):
    """
    Args:
        weights (torch.Tensor): IS weights of model samples (N,)
        target_log_prob (torch.Tensor): Target log-probs of model samples (N,)
        gt_target_log_prob (torch.Tensor): Target log-probs of ground-truth samples (M,)
        prefix (str): string prefix for returned dictionary keys

    Returns:
        dict: metrics including Wasserstein-1, Wasserstein-2, and distance of means
    """

    weights = weights.detach().cpu().numpy()
    weights = weights / np.sum(weights)

    pred_energy: np.ndarray = -target_log_prob.cpu().numpy()
    gt_energy: np.ndarray = -gt_target_log_prob.cpu().numpy()

    def wasserstein_metrics(
        pred: np.ndarray,
        gt: np.ndarray,
        prefix_suffix: str,
        weights: Optional[np.ndarray] = None,
        resample: bool = False,
    ):
        if resample and weights is not None:
            indices = get_resampled_indices_categorical(
                weights=torch.from_numpy(weights), IS_resample_to=weights.shape[0]
            ).numpy()
            pred = pred[indices]
            weights = None

        # We set check_marginals=False to avoid issues with numerical precision
        # when using weights. We are normalizing weights ourselves above, so no need to check.
        energy_w2 = np.sqrt(emd2_1d(gt, pred, b=weights, check_marginals=False))
        energy_w1 = emd2_1d(
            gt, pred, b=weights, metric="euclidean", check_marginals=False
        )
        pred_mean = np.average(pred, weights=weights)
        dist_means = np.abs(pred_mean - gt.mean())

        return {
            f"{prefix}/{prefix_suffix}-E-Wasserstein-1": energy_w1,
            f"{prefix}/{prefix_suffix}-E-Wasserstein-2": energy_w2,
            f"{prefix}/{prefix_suffix}-E-DistMeans": dist_means,
        }

    metrics_normal = wasserstein_metrics(pred_energy, gt_energy, "normal")
    metrics_reweighted = wasserstein_metrics(
        pred_energy, gt_energy, "reweighted", weights=weights.flatten(), resample=False
    )
    metrics_resampled = wasserstein_metrics(
        pred_energy, gt_energy, "resampled", weights=weights.flatten(), resample=True
    )

    # Clipped versions based on gt_energy range
    gt_min, gt_max = gt_energy.min(), gt_energy.max()
    gt_std = gt_energy.std()

    # Exact clipping to gt range
    pred_clipped = np.clip(pred_energy, gt_min, gt_max)
    metrics_clipped = wasserstein_metrics(pred_clipped, gt_energy, "normal_clipped")

    # Clipping with 2 sigma buffer
    pred_clipped_2sigma = np.clip(pred_energy, gt_min - 2 * gt_std, gt_max + 2 * gt_std)
    metrics_clipped_2sigma = wasserstein_metrics(
        pred_clipped_2sigma, gt_energy, "normal_clipped_2_sigma"
    )

    # Clipping with 4 sigma buffer
    pred_clipped_4sigma = np.clip(pred_energy, gt_min - 4 * gt_std, gt_max + 4 * gt_std)
    metrics_clipped_4sigma = wasserstein_metrics(
        pred_clipped_4sigma, gt_energy, "normal_clipped_4_sigma"
    )

    return {
        **metrics_normal,
        **metrics_reweighted,
        **metrics_resampled,
        **metrics_clipped,
        **metrics_clipped_2sigma,
        **metrics_clipped_4sigma,
    }


def wasserstein_point_clouds(
    X1: torch.Tensor,
    X2: torch.Tensor,
    weights1: torch.Tensor | None = None,
):
    """
    Compute Wasserstein-1 and Wasserstein-2 directly between 2D point clouds.
    """

    # Convert to numpy
    X1 = X1.detach().cpu().numpy()
    X2 = X2.detach().cpu().numpy()

    N, M = X1.shape[0], X2.shape[0]

    # probability weights
    if weights1 is None:
        a = np.ones(N) / N
    else:
        a = weights1.detach().cpu().flatten().numpy()
        a = a / np.sum(a)

    b = np.ones(M) / M

    # cost matrix: pairwise Euclidean distances
    Mmat = pot.dist(X1, X2, metric="euclidean")  # shape (N, M)

    # ---- Wasserstein-2 ----
    # cost = ||x - y||^2
    W2 = np.sqrt(pot.emd2(a, b, Mmat**2, numItermax=int(1e9)))

    # ---- Wasserstein-1 ----
    # cost = ||x - y||
    W1 = pot.emd2(a, b, Mmat, numItermax=int(1e9))

    return W1, W2


def test(n_samples: int = 2000):
    # ---- setup: two 2D Gaussians ----
    # torch.manual_seed(0)
    device = torch.device("cpu")

    # Model / proposal: centered at (0,0)
    mu_model = torch.tensor([0.0, 0.0], device=device)
    cov_model = torch.tensor([[0.5, 0.0], [0.0, 0.5]], device=device)
    model_dist = torch.distributions.MultivariateNormal(
        mu_model, covariance_matrix=cov_model
    )

    # Target: shifted to (2, 0.5)
    mu_target = torch.tensor([2.0, 0.5], device=device)
    cov_target = torch.tensor([[0.3, 0.0], [0.0, 0.3]], device=device)
    target_dist = torch.distributions.MultivariateNormal(
        mu_target, covariance_matrix=cov_target
    )

    # ---- draw samples ----
    N = n_samples  # proposal/model samples
    M = n_samples  # ground-truth/target samples
    x_model = model_dist.sample((N,))  # shape (N, 2)
    x_target = target_dist.sample((M,))  # shape (M, 2) -- ground truth

    # ---- compute log-probs ----
    # log p_model(x) and log p_target(x) for the model samples
    model_log_prob = model_dist.log_prob(x_model)  # (N,)
    target_log_prob = target_dist.log_prob(x_model)  # (N,)

    # also target log probs for ground-truth samples (if needed elsewhere)
    gt_target_log_prob = target_dist.log_prob(x_target)  # (M,)

    # ---- 1) SNIS: self-normalized importance sampling by multinomial resampling ----
    # importance log-weights (unnormalized): w_i \propto p_target(x_i) / p_model(x_i)
    log_w = target_log_prob - model_log_prob  # (N,)
    log_w_norm = log_w - torch.logsumexp(
        log_w, dim=0
    )  # normalized log-weights (sum exp = 1)
    weights = torch.exp(log_w_norm)  # normalized importance weights (sum = 1)

    # Resample indices according to normalized importance weights (multinomial)
    indices = torch.multinomial(weights, num_samples=N, replacement=True)  # (N,)
    x_resampled = x_model[indices]

    # ---- 2) Weighted direct: pass normalized importance-weights into wasserstein_point_clouds ----
    # Note: wasserstein_point_clouds expects weights for X1 to sum to 1 (makes normalization inside).
    # We already have `weights` normalized.
    # call weighted version (X1 = model samples, X2 = ground-truth samples)
    W1_weighted, W2_weighted = wasserstein_point_clouds(
        x_model, x_target, weights1=weights
    )

    # ---- 3) Compute Wasserstein for SNIS-resampled clouds (unweighted since resampled empirical) ----
    W1_resampled, W2_resampled = wasserstein_point_clouds(
        x_resampled, x_target, weights1=None
    )

    # ---- 4) Baseline: plain unweighted empirical (no importance weighting) ----
    W1_unweighted, W2_unweighted = wasserstein_point_clouds(
        x_model, x_target, weights1=None
    )

    # ---- print results ----
    print("Wasserstein comparisons (W1, W2):")
    print(
        f"Weighted (normalized importance-weights) : W1={W1_weighted:.6f}, W2={W2_weighted:.6f}"
    )
    print(
        f"SNIS resampled (multinomial)             : W1={W1_resampled:.6f}, W2={W2_resampled:.6f}"
    )
    print(
        f"Unweighted (raw model samples)           : W1={W1_unweighted:.6f}, W2={W2_unweighted:.6f}"
    )

    # ---- optional diagnostics ----
    # Effective sample size (ESS) for importance weights
    ess = 1.0 / torch.sum(weights**2)
    print(f"Effective sample size (ESS) = {ess:.2f} / {N}")

    # show a few weight statistics
    print(
        f"weights: mean={weights.mean():.4e}, std={weights.std():.4e}, max={weights.max():.4e}"
    )
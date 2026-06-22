from typing import Callable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from scipy.optimize import minimize, minimize_scalar

from annealed_bg.config.training_modes.adaptive_smoothing import PlotConfig

from .constants import WandbConstants


class DualOptimizer:
    def __init__(self, eps_tr: float, eps_ent: float, entropy_constraint: str):
        self._eps_tr = eps_tr
        self._eps_ent = eps_ent
        self._entropy_constraint = entropy_constraint

        self._current_eta_star: float = 0.0
        self._current_lambda_star: float = 0.0

    def find_best_multipliers(
        self,
        target_log_prob: torch.Tensor,
        model_log_prob: torch.Tensor,
        temperature: float,
        alpha: float,
    ):
        kl_constraint = self._eps_tr is not None
        ent_constraint = self._eps_ent is not None

        min_init = 1e-20
        initial_eta = min_init
        initial_lambda = min_init

        if self._current_eta_star is not None:
            initial_eta = min_init  # max(min_init, self._current_eta_star / 2)
        if self._current_lambda_star is not None:
            initial_lambda = min_init  # max(min_init, self._current_lambda_star / 2)

        if alpha != 0.0:
            eta_star, logging_dict = alpha_div_find_best_eta(
                eps_tr=self._eps_tr,
                target_log_prob=target_log_prob / temperature,
                model_log_prob=model_log_prob,
                alpha=alpha,
                min_eta=min_init,
                max_eta=1e20,
            )
            lambda_star = 0.0
        else:
            if kl_constraint and ent_constraint:
                print("Compute kl+entropy multipliers")
                eta_star, lambda_star, logging_dict = find_best_eta_lambda(
                    eps_tr=self._eps_tr,
                    eps_ent=self._eps_ent,
                    target_log_prob=target_log_prob / temperature,
                    model_log_prob=model_log_prob,
                    entropy_constraint=self._entropy_constraint,
                    initial_eta=initial_eta,
                    initial_lambda=initial_lambda,
                )
            elif kl_constraint and not ent_constraint:
                print("Compute kl multiplier")
                with torch.no_grad():
                    eta_star, logging_dict = find_best_eta(
                        self._eps_tr, target_log_prob / temperature, model_log_prob
                    )
                lambda_star = 0.0
            elif not kl_constraint and ent_constraint:
                eta_star = 0.0
                lambda_star, logging_dict = find_best_ent_multiplier(
                    eps_ent=self._eps_ent,
                    target_log_prob=target_log_prob,
                    model_log_prob=model_log_prob,
                    entropy_constraint=self._entropy_constraint,
                )
            else:
                print("No constraints -> set both multipliers to zero")
                eta_star = 0.0
                lambda_star = 0.0
                logging_dict = {}

        self._current_eta_star = eta_star
        self._current_lambda_star = lambda_star

        return eta_star, lambda_star, logging_dict

    def get_current_multipliers(self) -> float:
        return self._current_eta_star, self._current_lambda_star


def log_Z(
    eta: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
    lambda_: float = 0.0,
) -> torch.Tensor:
    """
    When lambda equals zero, this equals the logZ being computed with just the KL-constraint (eps_tr) and no entropy constraint.
    When eta equals zero, this equals the logZ being computed with just an entropy constraint (eps_ent) and no trust-region constraint.
    """
    log_num_samples = torch.tensor(target_log_prob.shape[0]).log()
    log_Z: torch.Tensor = (
        torch.logsumexp(
            (target_log_prob - model_log_prob * (1 + lambda_)) / (1 + eta + lambda_),
            dim=0,
        )
        - log_num_samples
    )
    return log_Z


# ================================================================================================
# ==================== 1D Dual with just the kl trust-region constaint ===========================


def plot_1D_dual(
    f: Callable[[np.ndarray[float]], np.ndarray[float]],
    minimum_point: float,
    cfg: PlotConfig,
):
    x = np.linspace(0, cfg.max_eta, cfg.steps)
    # Compute heights
    Z = f(x)

    fig, ax = plt.subplots()
    ax.plot(x, Z)
    # c = ax.imshow(Z, extent=[x.min(), x.max(), y.min(), y.max()], origin='lower', cmap='terrain')
    # plt.colorbar(c, ax=ax, label='Height')
    # ax.set_title("Negative 1D dual")

    ax.scatter(minimum_point, f(np.array([minimum_point])), marker="x", c="red")

    # Log the matplotlib figure to wandb
    logdict = {f"{WandbConstants.ALGORITHM_INTERNALS}/negative_dual": wandb.Image(fig)}
    plt.close()
    return logdict


def dual_impl(
    eta: float,
    eps_tr: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
):
    """
    1D dual function with just the kl trust-region constraint
    """
    dual = (
        -(1 + eta) * log_Z(eta, target_log_prob, model_log_prob) - eta * eps_tr
    )  # + entropy term but this does not depend on eta
    return dual.item()


def find_best_eta(
    eps_tr: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
    max_eta=1e10,
) -> Tuple[float, dict]:
    # dual is a convex 1D maximization problem -> turn into minization problem
    neg_dual = lambda eta: -dual_impl(eta, eps_tr, target_log_prob, model_log_prob)

    def vectorized_dual(batched_multipliers: np.ndarray[float]):
        batch = batched_multipliers.shape[0]
        output = np.zeros((batch,))
        for i in range(batch):
            output[i] = neg_dual(batched_multipliers[i])
        return output

    res = minimize_scalar(neg_dual, bounds=(0, max_eta), method="Bounded")
    best_eta: float = res.x
    return best_eta, {}


# ================================================================================================
# ============= 1D Dual with just the alpha divergence trust-region constaint ====================


def alpha_div_find_best_eta(
    eps_tr: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
    alpha: float,
    min_eta=1e-20,
    max_eta=1e20,
) -> Tuple[float, dict]:

    def alpha_dual_impl(eta: float):
        log_num_samples: float = np.log(target_log_prob.shape[0])
        lm_factor1 = np.log(eta / (1.0 + eta))
        lm_factor2 = np.log(1.0 / (1.0 + eta))
        interm_unnormalized_log_prob = (
            torch.logaddexp(
                lm_factor1 + model_log_prob * alpha,
                lm_factor2 + target_log_prob * alpha,
            )
            / alpha
        )
        unnormalized_log_importance_weights = (
            interm_unnormalized_log_prob - model_log_prob
        )
        logZ = (
            torch.logsumexp(unnormalized_log_importance_weights, 0).cpu().item()
            - log_num_samples
        )

        # print(
        #    f"Max {(unnormalized_log_importance_weights - logZ).max()} Min {(unnormalized_log_importance_weights - logZ).min()}"
        # )

        # sign = np.sign(alpha - 1)
        # factor = np.abs(alpha * (alpha - 1))
        # dual_p1: float = sign * np.exp(logZ * alpha - np.log(factor))
        # dual_p2: float = eta * (eps_tr + sign * (1 / factor))
        dual_p1: float = np.exp(logZ * alpha) * (1 + eta) / (alpha * (alpha - 1))
        dual_p2: float = eta * (eps_tr + 1 / (alpha * (alpha - 1)))
        # dual_p3 is constant w.r.t. eta -> not important for location of dual maximum
        return dual_p1 - dual_p2

    neg_dual = lambda eta: -alpha_dual_impl(eta)

    res = minimize_scalar(neg_dual, bounds=(min_eta, max_eta), method="Bounded")
    best_eta: float = res.x
    # return best_eta, plot_1D_dual(vectorized_dual, target_log_prob, model_log_prob, alpha, eps_tr)
    return best_eta, {}


# ================================================================================================
# ==================== 1D Dual with just the relative entropy constaint ==========================


def find_best_ent_multiplier(
    eps_ent: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
    entropy_constraint: str,
    multiplier_bounds=[1e-20, 1e20],
):
    if entropy_constraint == "absolute":
        # Relative entropy constraint is H(q_bar) - H(q) <= eps_ent
        # <=> H(q) >= H(q_bar) - eps_ent
        # Setting H(q_bar) = 0 and replacing eps_ent with -eps_ent
        # equals the dual with absolute entropy constraint.
        eps_ent = -eps_ent

    def neg_dual(ent_mul: float):
        if entropy_constraint == "difference":
            prev_entropy = -model_log_prob.mean()
        elif entropy_constraint == "absolute":
            prev_entropy = 0.0
        else:
            raise ValueError(
                f"Unsupported entropy constraint of type '{entropy_constraint}'"
            )

        neg_dual_val = (1 + ent_mul) * log_Z(
            0.0, target_log_prob, model_log_prob, ent_mul
        ) - ent_mul * (prev_entropy - eps_ent)
        return neg_dual_val.cpu().item()

    with torch.no_grad():
        res = minimize_scalar(neg_dual, bounds=multiplier_bounds, method="Bounded")
    best_ent_mul: float = res.x
    return best_ent_mul, {}


# ================================================================================================
# =================== 2D Dual with kl trust-region and entropy multiplier ========================


def minimize_with_grad(
    f: Callable[[torch.Tensor], torch.Tensor],
    x0: np.ndarray = None,
    bounds: list = None,
    method: str = "L-BFGS-B",
    options: dict = None,
) -> Tuple[np.ndarray, float]:
    """
    Minimizes a PyTorch function using SciPy with PyTorch gradients.

    Args:
        f: A function from torch.Tensor -> scalar torch.Tensor (requires_grad=True inside).
        x0: Initial guess as a NumPy array. Defaults to [0.1, 0.1].
        bounds: Optional list of (min, max) bounds for each parameter.
        method: SciPy optimizer method. Default is 'L-BFGS-B'.
        options: Dict of options passed to scipy.optimize.minimize.

    Returns:
        Tuple of (optimal parameters as np.ndarray, optimal value as float)
    """
    if x0 is None:
        x0 = np.array([0.1, 0.1], dtype=np.float32)

    def func_and_grad(x_np: np.ndarray) -> Tuple[float, np.ndarray]:
        x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        y = f(x)
        y.backward()
        grad = x.grad.detach().numpy()
        return y.item(), grad

    result = minimize(
        fun=lambda x: func_and_grad(x)[0],
        x0=x0,
        jac=lambda x: func_and_grad(x)[1],
        method=method,
        bounds=bounds,
        options=options or {"disp": True},
    )

    return result.x


def dual_impl_with_entropy_difference(
    eta: float,
    eps_tr: float,
    lambda_: float,
    eps_ent: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
):
    entropy = -model_log_prob.mean()
    dual = (
        -(1 + eta + lambda_)
        * log_Z(eta, target_log_prob, model_log_prob, lambda_=lambda_)
        - eta * eps_tr
        + lambda_ * (entropy - eps_ent)
    )
    return dual


def dual_impl_with_absolute_entropy(
    eta: float,
    eps_tr: float,
    lambda_: float,
    eps_ent: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
):
    dual = (
        -(1 + eta + lambda_)
        * log_Z(eta, target_log_prob, model_log_prob, lambda_=lambda_)
        - eta * eps_tr
        + lambda_ * eps_ent
    )
    return dual


def plot_2D_dual(
    f: Callable[[np.ndarray[float]], np.ndarray[float]],
    minimum_point: np.ndarray[float],
    cfg: PlotConfig,
):
    x = np.linspace(0, cfg.max_eta, cfg.steps)
    y = np.linspace(0, cfg.max_lambda, cfg.steps)
    X, Y = np.meshgrid(x, y)
    xy_pairs = np.stack([X.ravel(), Y.ravel()], axis=-1)  # shape: (10000, 2)

    # Compute heights
    Z = f(xy_pairs).reshape(X.shape)

    fig, ax = plt.subplots()
    c = ax.imshow(
        Z, extent=[x.min(), x.max(), y.min(), y.max()], origin="lower", cmap="terrain"
    )
    plt.colorbar(c, ax=ax)
    # ax.set_title("2D Height Map")

    ax.scatter(minimum_point[0], minimum_point[1], marker="x", c="red")

    # Log the matplotlib figure to wandb
    logdict = {f"{WandbConstants.ALGORITHM_INTERNALS}/negative_dual": wandb.Image(fig)}
    plt.close()
    return logdict


def find_best_eta_lambda(
    eps_tr: float,
    eps_ent: float,
    target_log_prob: torch.Tensor,
    model_log_prob: torch.Tensor,
    entropy_constraint: str,
    initial_eta: float = 0.0,
    initial_lambda: float = 0.0,
    max_eta=1.0e10,
    max_lambda=1.0e10,
) -> Tuple[float, float, dict]:
    print("device:", target_log_prob.get_device())
    if entropy_constraint == "difference":

        def neg_dual(multipliers: np.ndarray[float]):
            eta = multipliers[0]
            lambda_ = multipliers[1]
            return -dual_impl_with_entropy_difference(
                eta, eps_tr, lambda_, eps_ent, target_log_prob, model_log_prob
            )

    elif entropy_constraint == "absolute":

        def neg_dual(multipliers: np.ndarray[float]):
            eta = multipliers[0]
            lambda_ = multipliers[1]
            return -dual_impl_with_absolute_entropy(
                eta, eps_tr, lambda_, eps_ent, target_log_prob, model_log_prob
            )

    else:
        raise ValueError(f"Unknown entropy-constraint '{entropy_constraint}'")

    bounds = [(0.0, max_eta), (0.0, max_lambda)]
    initial_guess = np.array([initial_eta, initial_lambda])

    res = minimize_with_grad(neg_dual, initial_guess, bounds=bounds, method="L-BFGS-B")
    best_eta, best_lambda = res[0], res[1]

    return best_eta, best_lambda, {}


# ================================================================================================
# ================================================================================================

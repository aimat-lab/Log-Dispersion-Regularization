import os
import pickle
import time
from collections import deque
from copy import deepcopy
from typing import List, Tuple

import torch
import wandb
from bgflow import BoltzmannGenerator

from annealed_bg.config.training_modes.adaptive_smoothing import AdaptiveSmoothingConfig
from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.training_modes._adaptive_smoothing.metric_eval import MetricEval
from annealed_bg.training_modes.base import TrainingMode

from ._adaptive_smoothing.constants import WandbConstants
from ._adaptive_smoothing.dual_optimizer import DualOptimizer
from ._adaptive_smoothing.sample_buffer import SampleBuffer
from ._adaptive_smoothing.temperature_scheduler import setup_temperature_scheduler


class AdaptiveSmoothingTrainingMode(TrainingMode):
    def __init__(
        self,
        config: AdaptiveSmoothingConfig,
        system: System,
        generator: BoltzmannGenerator,
        batch_size: int,
        optimizer: torch.optim.Optimizer,
        main_temp: float,
        cart_dims: int,
        ESS_clipping_fraction: float | None,
        ESS_discard_instead_of_clipping: bool,
    ):
        TrainingMode.__init__(self)

        self._energy_calls_counter = 0

        self.generator = generator
        self.optimizer = optimizer

        self._config = config

        self.batch_size = batch_size
        self.state_dim = cart_dims  # dimensionality of state x

        self._main_temp = main_temp
        self._ESS_clipping_fraction = ESS_clipping_fraction
        self._ESS_discard_instead_of_clipping = ESS_discard_instead_of_clipping

        self._sample_buffer: SampleBuffer = SampleBuffer(
            self.state_dim,
            self.config,
            augmentation_fn=(
                system.apply_augmentation
                if isinstance(system, MolecularSystem)
                else None
            ),
        )
        self._temperature_schedule = setup_temperature_scheduler(
            config.temperature_schedule
        )
        self._dual_optimizer = DualOptimizer(
            eps_tr=self.config.eps_tr,
            eps_ent=self.config.eps_ent,
            entropy_constraint=self.config.entropy_constraint,
        )

        self._metric_eval = MetricEval()

        self._max_NO_old_buffers = (
            len(self.config.old_buffers_fractions)
            if self.config.old_buffers_fractions is not None
            else 0
        )
        self._old_buffers = deque(maxlen=self._max_NO_old_buffers)

    def add_current_buffer_to_old_buffers(self):
        print("Adding current buffer to old buffers...")

        augmentation_fn = self._sample_buffer._augmentation_fn
        self._sample_buffer._augmentation_fn = None

        # Add at the right side of the deque:
        self._old_buffers.append(deepcopy(self._sample_buffer))

        self._sample_buffer._augmentation_fn = augmentation_fn

    def update_old_buffers_model_log_probs(self):
        print("Updating model log-probs for old buffers...")

        with torch.no_grad():
            for i in range(len(self._old_buffers)):
                max_samples_per_batch = int(2**12)
                samples = self._old_buffers[i].get_data()[0]

                for j in range(0, samples.shape[0], max_samples_per_batch):
                    batch_size = min(max_samples_per_batch, samples.shape[0] - j)
                    batch_samples = samples[j : j + batch_size].to("cuda")
                    model_energy: torch.Tensor = self.generator.energy(batch_samples)
                    model_log_prob: torch.Tensor = -model_energy

                    if self._old_buffers[i].additional_log_probs_buffer is None:
                        self._old_buffers[i].additional_log_probs_buffer = torch.empty(
                            (samples.shape[0], 1), device="cpu"
                        )

                    self._old_buffers[i].additional_log_probs_buffer[
                        j : j + batch_size
                    ] = model_log_prob.cpu()

    @property
    def config(self) -> AdaptiveSmoothingConfig:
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
        return self._energy_calls_counter

    @property
    def needs_samples(self):
        """
        Whether the training mode needs samples from the target distribution to calculate the loss.
        """
        return False

    @property
    def eval_sampling_T_pairs(self) -> List[Tuple[float | None, float | None]]:
        """
        Default temperature pairs to evaluate when sampling from the generator.
        List of (temperature to sample at (None means no temperature-conditioning), temperature to reweight to (None means no reweighting)).
        """
        return [
            (None, None),
            (self.config.base_temp, None),
            (None, self.config.base_temp),  # Reweighting to the lowest temperature
        ]

    @property
    def eval_NLL_Ts(self) -> List[float]:
        """
        Temperatures to evaluate the NLL at.
        """
        return list(set([self.main_temp, self.config.base_temp]))

    def save(self, dir_path: str):
        augmentation_fn = self._sample_buffer._augmentation_fn
        self._sample_buffer._augmentation_fn = None
        try:
            main_state = {
                "buffer": self._sample_buffer,
                "temperature_schedule": self._temperature_schedule,
                "dual_optimizer": self._dual_optimizer,
                "metric_eval": self._metric_eval,
                "energy_calls_counter": self._energy_calls_counter,
            }
            with open(os.path.join(dir_path, "main_state.pickle"), "wb") as f:
                pickle.dump(main_state, f)
            print(f"Saved state {set(main_state.keys())}")
        finally:
            # Restore the augmentation function after pickling
            self._sample_buffer._augmentation_fn = augmentation_fn

    def load(self, dir_path: str):
        with open(os.path.join(dir_path, "main_state.pickle"), "rb") as f:
            main_state: dict = pickle.load(f)

        print(f"Loaded state {set(main_state.keys())}")
        augmentation_fn = self._sample_buffer._augmentation_fn

        self._sample_buffer = main_state["buffer"]
        self._temperature_schedule = main_state["temperature_schedule"]
        self._dual_optimizer = main_state["dual_optimizer"]
        self._metric_eval = main_state["metric_eval"]
        self._energy_calls_counter = main_state["energy_calls_counter"]
        print("Finished loading")

        self._sample_buffer._augmentation_fn = augmentation_fn

    def _prepare_for_next_intermediate(self, current_i: int):
        """Samples a new dataset using the generator and updates the multipliers using the dual obtained from the trust region objective."""

        logging_dict = {}

        start_time = time.time()
        total_nan = self._sample_buffer.repopulate(self.generator)
        end_time = time.time()
        sample_buffer_time = end_time - start_time
        logging_dict[f"{WandbConstants.DEBUG}/sample_buffer_time"] = sample_buffer_time
        logging_dict[f"{WandbConstants.ALGORITHM_INTERNALS}/total_NaN"] = total_nan

        _, new_model_log_prob, new_target_log_prob = self._sample_buffer.get_data()

        temperature = self._temperature_schedule.get_current_temperature(current_i)

        start_time = time.time()
        eta_star, lambda_star, dual_logs = self._dual_optimizer.find_best_multipliers(
            new_target_log_prob, new_model_log_prob, temperature, self.config.alpha
        )
        logging_dict.update(dual_logs)
        end_time = time.time()
        dual_opt_time = end_time - start_time
        logging_dict[f"{WandbConstants.DEBUG}/dual_opt_time"] = dual_opt_time

        self._sample_buffer.set_multipliers(
            eta_star=eta_star,
            lambda_star=lambda_star,
            temperature=temperature,
        )

        start_time = time.time()
        unnormalized_log_importance_weights = (
            self._sample_buffer.get_unnormalized_log_importance_weights(
                new_target_log_prob, new_model_log_prob, self.config.alpha
            )
        )

        self._metric_eval.update(
            logging_dict,
            eta_star,
            lambda_star,
            temperature,
            unnormalized_log_importance_weights,
            new_target_log_prob,
            new_model_log_prob,
            self.config.alpha,
            ESS_clipping_fraction=self._ESS_clipping_fraction,
            ESS_discard_instead_of_clipping=self._ESS_discard_instead_of_clipping,
        )
        end_time = time.time()
        metrics_compute_time = end_time - start_time
        logging_dict[f"{WandbConstants.DEBUG}/metrics_compute_time"] = (
            metrics_compute_time
        )

        self._energy_calls_counter += self.config.n_samples_per_step

        self._sample_buffer.apply_importance_weight_strategy()
        self._sample_buffer.permute()

        return logging_dict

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

        additional_metrics = {}

        if current_i % self.config.iterations_per_step == 0:
            # Sample a new dataset and compute temperature (from eta_star)
            start_time = time.time()
            if self._max_NO_old_buffers > 0 and current_i > 0:
                self.add_current_buffer_to_old_buffers()
                self.update_old_buffers_model_log_probs()  # To get the correct new intermediate log-probs
            logging_dict = self._prepare_for_next_intermediate(current_i)
            end_time = time.time()
            total_prepare_time = end_time - start_time
            logging_dict[f"{WandbConstants.DEBUG}/total_prepare_time"] = (
                total_prepare_time
            )
            wandb.log(logging_dict)

        loss_name = self.config.loss_name

        if self._max_NO_old_buffers == 0:
            log_importance_weights, samples, target_log_prob, buffer_log_prob = (
                self._sample_buffer.sample(self.batch_size)
            )
            ER_additional_weighting = torch.ones(self.batch_size, 1, device="cuda")
            fwd_KL_mask = torch.ones(self.batch_size, device="cuda", dtype=torch.bool)
        else:
            assert loss_name == "energy_supervision"
            assert self.config.old_buffers_fractions is not None
            assert self.config.importance_weight_strategy == "batch"

            total_fraction_from_old_buffers = sum(
                self.config.old_buffers_fractions[
                    len(self.config.old_buffers_fractions) - len(self._old_buffers) :
                ]
            )
            NO_samples_current_buffer = int(
                self.batch_size * (1 - total_fraction_from_old_buffers)
            )

            (
                log_importance_weights,
                samples,
                target_log_prob,
                buffer_log_prob,
            ) = self._sample_buffer.sample(NO_samples_current_buffer)

            fwd_KL_mask = torch.ones(self.batch_size, device="cuda", dtype=torch.bool)
            fwd_KL_mask[NO_samples_current_buffer:] = (
                False  # Only use samples from the current buffer for the forward KL part of the loss
            )

            samples_remaining = self.batch_size - NO_samples_current_buffer

            ER_additional_weighting = torch.ones(self.batch_size, 1, device="cuda")
            ER_additional_weighting[0:NO_samples_current_buffer] = (
                1.0 - total_fraction_from_old_buffers
            )  # To ensure correct expectation value calculation in the ER part of the loss

            for i in range(len(self._old_buffers)):
                fraction = self.config.old_buffers_fractions[
                    len(self.config.old_buffers_fractions) - len(self._old_buffers) + i
                ]

                if i == len(self._old_buffers) - 1:
                    NO_samples_from_this_old_buffer = samples_remaining
                else:
                    NO_samples_from_this_old_buffer = int(self.batch_size * fraction)
                samples_remaining -= NO_samples_from_this_old_buffer

                (
                    old_log_importance_weights,
                    old_samples,
                    old_target_log_probs,
                    _,
                    old_buffer_log_prob,
                ) = self._old_buffers[i].sample(
                    NO_samples_from_this_old_buffer, include_additional_log_probs=True
                )

                ER_additional_weighting[
                    log_importance_weights.shape[0] : log_importance_weights.shape[0]
                    + NO_samples_from_this_old_buffer
                ] = fraction

                log_importance_weights = torch.cat(
                    (log_importance_weights, old_log_importance_weights), dim=0
                )
                samples = torch.cat((samples, old_samples), dim=0)
                target_log_prob = torch.cat(
                    (target_log_prob, old_target_log_probs), dim=0
                )
                buffer_log_prob = torch.cat(
                    (buffer_log_prob, old_buffer_log_prob), dim=0
                )

        if loss_name == "forward_kl":
            model_log_prob: torch.Tensor = -self.generator.energy(samples)
            loss = -(log_importance_weights.exp() * model_log_prob).sum()
        elif loss_name == "energy_supervision":

            loss_weight_fwd_KL = self.config.energy_supervision_loss_weight_fwd_KL
            assert loss_weight_fwd_KL is not None

            model_log_prob: torch.Tensor = -self.generator.energy(samples)

            ##### Forward KL #####

            loss_fwd_KL = -(
                log_importance_weights[fwd_KL_mask].exp() * model_log_prob[fwd_KL_mask]
            ).sum()

            ##### ES (L1 or L2 LV) #####

            intermediate_log_prob = self._sample_buffer.get_intermediate_log_prob(
                target_log_prob, buffer_log_prob, self.config.alpha
            )

            prop_ratio = (
                model_log_prob - intermediate_log_prob
            )  # Note: Flipped sign compared to the implementation in energy_supervision training mode.

            mean_prop_ratio = torch.sum(
                log_importance_weights.exp() * ER_additional_weighting * prop_ratio
            )
            if self.config.energy_supervision_detach_mean:
                mean_prop_ratio = mean_prop_ratio.detach()
            additional_metrics["mean_prop_ratio"] = (
                mean_prop_ratio.item()
            )  # Always log it, even if we don't use it in the loss.

            if self.config.energy_supervision_use_buffer_log_Z:
                assert (
                    self._max_NO_old_buffers == 0
                ), "Using buffer logZ is currently not supported with old buffers."
                assert self._metric_eval._current_q_star_logZ is not None
                mean_prop_ratio = (
                    self._metric_eval._current_q_star_logZ.squeeze().detach().cuda()
                )

            error = prop_ratio - mean_prop_ratio
            loss_LV = torch.sum(
                log_importance_weights.exp()
                * ER_additional_weighting
                * (
                    torch.abs(error)
                    if self.config.energy_supervision_abs
                    else torch.square(error)
                )
            )

            additional_metrics["fwd_KL_loss"] = loss_fwd_KL.item()
            additional_metrics["LV_loss"] = loss_LV.item()

            loss = loss_LV + loss_weight_fwd_KL * loss_fwd_KL

        elif loss_name == "forward_kl_path":

            weights = log_importance_weights.view(-1).exp()  # Normalized! => sum to 1

            x1 = samples.detach().clone().requires_grad_()  # Shape (N, D)

            *z1, log_jac = self.generator._flow.forward(x1, inverse=True)
            logq = (-self.generator._prior.energy(*z1) + log_jac).view(-1)
            actions = self.generator._target.energy(
                x1, temperature=self._main_temp
            ).view(-1)

            nlwt = logq + actions  # Negative log-weights, Shape (N,)
            grad = torch.autograd.grad(nlwt.mean(), x1)[0]  # Shape (N, D)

            for i in range(len(z1)):
                z1[i] = z1[i].detach().clone().requires_grad_()  # Shape (N, D)

            x_, _ = self.generator._flow.forward(*z1, inverse=False)  # Shape (N, D)
            gradterm = (
                weights
                * (x_ * grad.detach()).reshape((samples.shape[0], -1)).sum(dim=-1)
            ).sum() * x_.shape[
                0
            ]  # Necessary scaling since weights sum to 1

            return (
                (weights * (-logq.detach() - actions.detach())).sum()
                + gradterm
                - gradterm.detach(),
                {},
            )
        else:
            raise RuntimeError(f"Unsupported loss-name '{loss_name}'")

        return loss, additional_metrics

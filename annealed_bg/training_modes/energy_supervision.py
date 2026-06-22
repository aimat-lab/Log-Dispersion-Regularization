import gc
import math
import os
from time import time
from typing import Literal

import torch
from bgflow import BoltzmannGenerator

from annealed_bg.config.training_modes.energy_supervision import (
    EnergySupervisionTrainingModeConfig,
)
from annealed_bg.evaluation.metrics import calculate_reverse_ESS
from annealed_bg.evaluation.utils import get_resampled_indices_categorical
from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem, com_energy_adjustment
from annealed_bg.training_modes.base import TrainingMode
from annealed_bg.training_modes.forward_kld_path import forward_kld_path_loss
from annealed_bg.utils.dataloading import FastTensorDataLoader, load_trajectory


def resample_categorical(
    generator: BoltzmannGenerator,
    IS_NO_samples: int,
    IS_resample_to: int,
    IS_clip_top_k_weights_fraction: float | None,
    main_temp: float,
    repeat_IS_N_times: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, float, int]:
    """
    Generate and resample importance samples from the generator.

    Args:
        generator: BoltzmannGenerator to sample from
        IS_NO_samples: Number of samples to generate
        IS_resample_to: Number of samples to resample to
        IS_clip_top_k_weights_fraction: Fraction of top weights to clip (or None)
        main_temp: Temperature for target energy evaluation
        repeat_IS_N_times: Number of times to repeat the IS process (results are concatenated).

    Returns:
        tuple containing:
            - proposal_samples: Resampled samples
            - log_ps: Log probabilities of resampled samples
            - ESS: Average effective sample size across repetitions
            - NO_unique_samples: Total number of unique samples after resampling
    """

    all_samples = []
    all_log_ps = []
    all_ESS = []
    all_NO_unique_samples = 0

    for _ in range(repeat_IS_N_times):
        proposal_samples = None
        log_weights = torch.empty((IS_NO_samples, 1))
        log_ps = torch.empty((IS_NO_samples, 1))

        with torch.no_grad():
            batch_size_filling = int(2**12)
            for i in range(0, IS_NO_samples, batch_size_filling):
                n_samples_batch = min(batch_size_filling, IS_NO_samples - i)

                samples, bg_energies = generator.sample(
                    n_samples_batch, with_energy=True, context=None
                )
                log_qs = -bg_energies

                target_energies = generator._target.energy(
                    samples, temperature=main_temp
                )

                # Initialize proposal_samples on first batch when we know the dimensionality
                if proposal_samples is None:
                    proposal_samples = torch.empty((IS_NO_samples, samples.shape[1]))

                log_ps[i : i + n_samples_batch] = (-target_energies).cpu()
                proposal_samples[i : i + n_samples_batch] = samples.cpu()
                log_weights[i : i + n_samples_batch] = (-log_qs - target_energies).cpu()

        # Filter potential NaNs from log_weights:
        nan_mask = torch.isnan(log_weights.view(-1))
        if torch.any(nan_mask):
            print(
                "Warning: Found NaNs in log_weights. Number of NaNs:",
                torch.sum(nan_mask),
            )
            log_ps = log_ps[~nan_mask]
            proposal_samples = proposal_samples[~nan_mask]
            log_weights = log_weights[~nan_mask]

        # Calculate the ESS of the IS dataset:
        ESS = calculate_reverse_ESS(
            log_weights=log_weights.view(-1),
            clipping_fraction=IS_clip_top_k_weights_fraction,
            discard_instead_of_clipping=False,
        )

        if (
            IS_clip_top_k_weights_fraction is not None
            and IS_clip_top_k_weights_fraction > 0.0
        ):
            clip_top_k_weights = int(
                IS_clip_top_k_weights_fraction * log_weights.size(0)
            )
            clip_value = torch.min(
                torch.topk(log_weights.view(-1), clip_top_k_weights).values
            )
            log_weights[log_weights > clip_value] = clip_value

        max_of_log_weights = torch.max(log_weights)
        weights = torch.exp(log_weights - max_of_log_weights)
        weights /= torch.sum(weights)

        assert len(weights.shape) == 2
        assert weights.shape[1] == 1

        indices = get_resampled_indices_categorical(weights, IS_resample_to)

        NO_unique_samples = len(torch.unique(indices))

        log_ps_resampled = log_ps[indices]
        samples_resampled = proposal_samples[indices]

        # Collect results from this repetition
        all_samples.append(samples_resampled)
        all_log_ps.append(log_ps_resampled)
        all_ESS.append(ESS)
        all_NO_unique_samples += NO_unique_samples

        gc.collect()
        torch.cuda.empty_cache()

    # Concatenate results from all repetitions
    all_samples = torch.cat(all_samples, dim=0)
    all_log_ps = torch.cat(all_log_ps, dim=0)
    avg_ESS = sum(all_ESS) / len(all_ESS)

    return all_samples, all_log_ps, avg_ESS, all_NO_unique_samples


def LV_loss(
    f_all: torch.Tensor,
    mean_f: torch.Tensor,
    loss_weights: torch.Tensor,
    huber_delta: float | None,
    huber_estimate_delta_percentile: float | None,
    p: float,
    LV_normalization: Literal["LV", "sqrt_LV", "L1_LV"] | None,
    LV_onesided: bool,
) -> torch.Tensor:
    """
    Calculate the log-variance (LV) loss for energy supervision.

    Args:
        f_all: log_p - log_q for all samples
        mean_f:
        loss_weights: Weights for energy supervision
        huber_delta: Delta parameter for Huber loss (None for standard loss)
        huber_estimate_delta_percentile: If not None, determines huber_delta based on the percentile of the deltas in the batch.
        p: Power of the LD objective.
        LV_normalization: Normalization for the LV loss
        LV_onesided: If True, only consider positive residuals.

    Returns:
        LV_loss: The computed log-variance loss
    """

    residuals = f_all - mean_f

    if huber_delta is None and huber_estimate_delta_percentile is None:
        loss_values = torch.abs(residuals) ** p
    else:
        if huber_estimate_delta_percentile is not None:
            huber_delta = torch.quantile(
                torch.abs(residuals), huber_estimate_delta_percentile
            ).item()

        # Huber loss with linear tails, smooth transition at huber_delta
        abs_residuals = torch.abs(residuals)
        loss_values = torch.where(
            abs_residuals <= huber_delta,
            residuals**2,
            2 * huber_delta * abs_residuals - huber_delta**2,
        )

    if LV_onesided:
        onesided_mask = (residuals > 0.0).float()
    else:
        onesided_mask = torch.ones((residuals.size(0),), device=residuals.device)
    loss = torch.mean(loss_values * loss_weights * onesided_mask)

    if LV_normalization is None:
        normalization = 1.0
    elif LV_normalization == "LV":
        normalization = torch.mean(loss_weights * residuals**2).detach()
    elif LV_normalization == "sqrt_LV":
        normalization = torch.sqrt(torch.mean(loss_weights * residuals**2)).detach()
    elif LV_normalization == "L1_LV":
        normalization = torch.mean(loss_weights * torch.abs(residuals)).detach()
    else:
        raise ValueError(f"Unknown LV_normalization: {LV_normalization}")

    loss = loss / normalization

    return loss


class EnergySupervisionTrainingMode(TrainingMode):
    def __init__(
        self,
        config: EnergySupervisionTrainingModeConfig,
        generator: BoltzmannGenerator,
        batch_size: int,
        main_temp: float,
        max_iter: int,
        system: System,
    ):
        TrainingMode.__init__(self)

        self._config = config
        self.generator = generator
        self._main_temp = main_temp
        self._max_iter = max_iter
        self._system = system

        self.batch_size = batch_size
        self.batch_size_on_policy = int(
            self.config.fraction_on_policy * self.batch_size
        )
        self.batch_size_off_policy = self.batch_size - self.batch_size_on_policy

        self.p_hat_dataloader = None
        self.p_hat_iter = None
        self.p_dataloader = None
        self.p_iter = None

        self.validation_data_p_hat = None
        self.validation_data_p = None

        self._energy_calls_counter = 0

        self._mean_f_EMA = None

        # Check for incompatible config options
        if self.config.energy_supervision_loss_type != "LV":
            raise ValueError(
                "energy_supervision_loss_type must be 'LV'. "
                f"Got {self.config.energy_supervision_loss_type}."
            )
        if self.config.mean_f_EMA_beta is not None:
            if self.config.fixed_mean_f is not None:
                raise ValueError(
                    "mean_f_EMA_beta cannot be used together with fixed_mean_f. "
                    "Please set fixed_mean_f to None when using mean_f_EMA_beta."
                )
            if not self.config.detach_mean:
                raise ValueError(
                    "mean_f_EMA_beta requires detach_mean=True. "
                    "EMA tracking is incompatible with gradient propagation through mean_f."
                )

    @property
    def config(self) -> EnergySupervisionTrainingModeConfig:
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
    def needs_samples(self) -> bool:
        """
        Whether the training mode needs samples from the target distribution to calculate the loss.
        """
        return True

    def save(self, dir_path: str):
        others = {
            "energy_calls_counter": self._energy_calls_counter,
            "mean_f_EMA": self._mean_f_EMA,
        }
        torch.save(others, os.path.join(dir_path, "others.pickle"))

    def load(self, dir_path: str):
        others = torch.load(os.path.join(dir_path, "others.pickle"))
        self._energy_calls_counter = others["energy_calls_counter"]
        self._mean_f_EMA = others.get(
            "mean_f_EMA", None
        )  # .get() for backward compatibility

    def _get_ES_loss_weight_multiplier(self, current_i: int) -> float:
        """
        Calculate the energy supervision loss weight multiplier based on the scheduler configuration.

        Args:
            current_i: Current training iteration.

        Returns:
            float: Multiplier for the energy supervision loss weight.
        """

        if self.config.loss_weight_energy_supervision_scheduler is None:
            return 1.0
        elif self.config.loss_weight_energy_supervision_scheduler == "cosine":
            if self.config.loss_weight_energy_supervision_scheduler_T_max is None:
                T_max = self._max_iter
            else:
                T_max = self.config.loss_weight_energy_supervision_scheduler_T_max

            progress = current_i / T_max

            if progress >= 1.0:
                return 1.0
            else:
                return 0.5 * (1.0 - math.cos(math.pi * progress))
        else:
            raise ValueError(
                f"Unknown loss_weight_energy_supervision_scheduler: {self.config.loss_weight_energy_supervision_scheduler}"
            )

    def _prepare_train_dataloaders(self):
        print("Pre-computing log_p_xs_p_hat for samples from p_hat...")
        start_precompute = time()

        # Note: "self._samples_from_p" is actually "from p_hat" for the energy_supervision training mode. p_hat can be equal to p, but it can also be a biased dataset.
        self._energy_calls_counter += self._samples_from_p.shape[0]

        # Here, we only precompute the actual target log probs. The COM augmentation correction is added later when the augmentation is applied.
        if isinstance(self._system, MolecularSystem):
            self._system.disable_augmented_target_density()
        log_p_xs_p_hat = (
            -1.0
            * self.generator._target.energy(
                self._samples_from_p, temperature=self.main_temp
            )
            .view(-1)
            .detach()
        )
        if isinstance(self._system, MolecularSystem):
            self._system.enable_augmented_target_density()
            # Target density augmentation will only be actually used if system._COM_augmentation is also
            # true. So enabling it here is safe.

        # Prepare validation data from p_hat
        if self.config.validation_every is not None:
            validation_samples_p_hat = self.get_validation_data()

            assert validation_samples_p_hat is not None, "Validation samples not set."

            log_p_val_p_hat = (
                -1.0
                * self.generator._target.energy(
                    validation_samples_p_hat, temperature=self.main_temp
                )
                .view(-1)
                .detach()
            )
            self.validation_data_p_hat = (validation_samples_p_hat, log_p_val_p_hat)

        if self.config.p_data_source == "p_hat":
            self.batch_size_p_hat = (
                self.batch_size_off_policy
            )  # All data comes from p_hat in this case
            forward_kl_weights_xs_p_hat = torch.ones_like(log_p_xs_p_hat)
        elif (
            self.config.p_data_source == "IS_resampled"
            or self.config.p_data_source == "path"
        ):
            self.batch_size_p_hat = int(
                self.batch_size_off_policy * self.config.train_fraction_from_p_hat
            )
            forward_kl_weights_xs_p_hat = torch.zeros_like(
                log_p_xs_p_hat
            )  # In this case p_hat != p, so we don't want to use these samples for the forward KL loss
        energy_supervision_weights_xs_p_hat = (
            torch.ones_like(log_p_xs_p_hat)
            * self.config.p_hat_energy_supervision_rel_weight
        )

        if self.batch_size_p_hat > 0:
            self.p_hat_dataloader = FastTensorDataLoader(
                self._samples_from_p,
                log_p_xs_p_hat,
                energy_supervision_weights_xs_p_hat,
                forward_kl_weights_xs_p_hat,
                batch_size=self.batch_size_p_hat,
                shuffle=True,
                drop_last=True,
            )
            self.p_hat_iter = iter(self.p_hat_dataloader)
        else:  # This happens if train_fraction_from_p_hat=0.0
            self.p_hat_dataloader = None
            self.p_hat_iter = None

        print(
            f"Finished pre-computing log_p_xs_p_hat for samples from p_hat in {time()-start_precompute:.2f}s."
        )

        if self.config.p_data_source == "IS_resampled":
            print("Preparing IS dataset...")
            start_IS = time()

            assert (self.config.IS_NO_samples is not None) and (
                self.config.IS_resample_to is not None
            ), "IS_NO_samples and IS_resample_to must be specified if p_data_source is IS_resampled"

            proposal_samples, log_ps, ESS, NO_unique_samples = resample_categorical(
                generator=self.generator,
                IS_NO_samples=self.config.IS_NO_samples,
                IS_resample_to=self.config.IS_resample_to,
                IS_clip_top_k_weights_fraction=self.config.IS_clip_top_k_weights_fraction,
                main_temp=self.main_temp,
                repeat_IS_N_times=self.config.repeat_IS_N_times,
            )

            # Update energy calls counter for the samples generated in the function
            self._energy_calls_counter += (
                self.config.IS_NO_samples * self.config.repeat_IS_N_times
            )

            print(
                f"Finished preparing IS dataset with ESS {ESS} with {NO_unique_samples} unique samples (resampled to {self.config.IS_resample_to} samples) in {time()-start_IS:.2f}s."
            )

            batch_size_p = self.batch_size_off_policy - self.batch_size_p_hat
            forward_kl_weights_xs_p = torch.ones((proposal_samples.size(0),))
            energy_supervision_weights_xs_p = (
                torch.ones((proposal_samples.size(0),))
                * self.config.p_energy_supervision_rel_weight
            )

            self.p_dataloader = FastTensorDataLoader(
                proposal_samples,
                log_ps.view(-1),
                energy_supervision_weights_xs_p,
                forward_kl_weights_xs_p,
                batch_size=batch_size_p,
                shuffle=True,
                drop_last=True,
            )
            self.p_iter = iter(self.p_dataloader)

            if self.config.validation_every is not None:
                print("Preparing IS validation dataset...")
                start_IS_val = time()

                assert (self.config.IS_validation_NO_samples is not None) and (
                    self.config.IS_validation_resample_to is not None
                ), "IS_validation_NO_samples and IS_validation_resample_to must be specified if p_data_source is IS_resampled"

                val_proposal_samples, val_log_ps, _, _ = resample_categorical(
                    generator=self.generator,
                    IS_NO_samples=self.config.IS_validation_NO_samples,
                    IS_resample_to=self.config.IS_validation_resample_to,
                    IS_clip_top_k_weights_fraction=self.config.IS_clip_top_k_weights_fraction,
                    main_temp=self.main_temp,
                    repeat_IS_N_times=1,  # Only one repetition for validation
                )

                self.validation_data_p = (val_proposal_samples, val_log_ps.view(-1))

                print(
                    f"Finished preparing IS validation dataset in {time()-start_IS_val:.2f}s."
                )

        elif self.config.p_data_source == "path":
            assert (
                self.config.p_data_source_dataset_path is not None
            ), "p_data_source_dataset_path must be specified if p_data_source is path"
            assert isinstance(
                self._system, MolecularSystem
            ), "Path data source is only implemented for MolecularSystem."
            assert self._system._COM_augmentation == False
            assert self._system._rotation_augmentation == False

            p_samples = load_trajectory(
                self.config.p_data_source_dataset_path,
                data_type="openmm",
            )

            self._energy_calls_counter += p_samples.shape[0]

            log_ps = (
                -1.0
                * self.generator._target.energy(p_samples, temperature=self.main_temp)
                .view(-1)
                .detach()
            )

            batch_size_p = self.batch_size_off_policy - self.batch_size_p_hat
            forward_kl_weights_xs_p = torch.ones((p_samples.size(0),))
            energy_supervision_weights_xs_p = (
                torch.ones((p_samples.size(0),))
                * self.config.p_energy_supervision_rel_weight
            )

            self.p_dataloader = FastTensorDataLoader(
                p_samples,
                log_ps,
                energy_supervision_weights_xs_p,
                forward_kl_weights_xs_p,
                batch_size=batch_size_p,
                shuffle=True,
                drop_last=True,
            )
            self.p_iter = iter(self.p_dataloader)

    def sample_batch_off_policy(self) -> torch.Tensor:
        if self.p_hat_dataloader is None and self.p_dataloader is None:
            self._prepare_train_dataloaders()

        if self.batch_size_p_hat > 0:
            try:
                batch_p_hat = next(self.p_hat_iter)
            except StopIteration:
                self.p_hat_iter = iter(self.p_hat_dataloader)  # Shuffle again
                batch_p_hat = next(self.p_hat_iter)
        else:  # This happens if train_fraction_from_p_hat=0.0
            batch_p_hat = [
                torch.empty((0, self._samples_from_p.shape[1])),
                torch.empty((0,)),
                torch.empty((0,)),
                torch.empty((0,)),
            ]

        if self.config.p_data_source == "p_hat":
            return batch_p_hat
        elif (
            self.config.p_data_source == "IS_resampled"
            or self.config.p_data_source == "path"
        ):
            try:
                batch_p = next(self.p_iter)
            except StopIteration:
                self.p_iter = iter(self.p_dataloader)  # Shuffle again
                batch_p = next(self.p_iter)

            combined_batch = [
                torch.concat([a, b], dim=0) for a, b in zip(batch_p_hat, batch_p)
            ]
            return combined_batch

    def _calculate_validation_metrics(self) -> dict:
        """
        Calculate validation metrics on validation datasets.

        Returns:
            dict: Dictionary containing validation metrics.
        """

        validation_metrics = {}

        with torch.no_grad():
            if self.validation_data_p_hat is not None:
                val_xs_p_hat, val_log_p_xs_p_hat = self.validation_data_p_hat

                batch_size_validation = int(2**12)
                val_log_q_xs_p_hat = torch.empty_like(val_log_p_xs_p_hat)
                for i in range(0, val_xs_p_hat.shape[0], batch_size_validation):
                    end_idx = min(i + batch_size_validation, val_xs_p_hat.shape[0])
                    val_log_q_xs_p_hat[i:end_idx] = (
                        -1.0
                        * self.generator.energy(
                            val_xs_p_hat[i:end_idx].cuda(), context=None
                        )
                        .view(-1)
                        .cpu()
                    )

                ##### Energy supervision loss on p_hat #####

                val_f_p_hat = val_log_p_xs_p_hat - val_log_q_xs_p_hat

                if not self.config.use_median:
                    val_mean_f_p_hat = torch.mean(val_f_p_hat)
                else:
                    val_mean_f_p_hat = torch.median(val_f_p_hat)
                val_max_f_p_hat = torch.max(val_f_p_hat)

                validation_metrics["val_mean_f_p_hat"] = val_mean_f_p_hat.item()
                validation_metrics["val_max_f_p_hat"] = val_max_f_p_hat.item()

                if self.config.fixed_mean_f is not None:
                    val_mean_f_p_hat = torch.tensor(self.config.fixed_mean_f).to(
                        val_mean_f_p_hat.device
                    )

                val_energy_supervision_weights_p_hat = torch.ones_like(
                    val_log_q_xs_p_hat
                )

                val_lv_loss_p_hat = LV_loss(
                    f_all=val_f_p_hat,
                    mean_f=val_mean_f_p_hat,
                    loss_weights=val_energy_supervision_weights_p_hat,
                    huber_delta=self.config.huber_delta,
                    huber_estimate_delta_percentile=self.config.huber_estimate_delta_percentile,
                    p=self.config.p,
                    LV_normalization=self.config.LV_normalization,
                    LV_onesided=self.config.LV_onesided,
                )
                validation_metrics["val_LV_loss_p_hat"] = val_lv_loss_p_hat.item()

                ##### Forward KL loss on p_hat (only if p_data_source == "p_hat") #####

                if self.config.p_data_source == "p_hat":
                    val_loss_fwd_KL_p_hat = torch.mean(-val_log_q_xs_p_hat)
                    validation_metrics["val_fwd_KL_loss_p_hat"] = (
                        val_loss_fwd_KL_p_hat.item()
                    )

            if (
                self.config.p_data_source == "IS_resampled"
                and self.validation_data_p is not None
            ):
                val_xs_p, val_log_p_xs_p = self.validation_data_p

                batch_size_validation = int(2**12)
                val_log_q_xs_p = torch.empty_like(val_log_p_xs_p)
                for i in range(0, val_xs_p.shape[0], batch_size_validation):
                    end_idx = min(i + batch_size_validation, val_xs_p.shape[0])
                    val_log_q_xs_p[i:end_idx] = (
                        -1.0
                        * self.generator.energy(
                            val_xs_p[i:end_idx].cuda(), context=None
                        )
                        .view(-1)
                        .cpu()
                    )

                ##### Forward KL loss on p #####
                val_loss_fwd_KL_p = torch.mean(-val_log_q_xs_p)
                validation_metrics["val_fwd_KL_loss_p"] = val_loss_fwd_KL_p.item()

                ##### Energy supervision loss on p #####
                val_f_p = val_log_p_xs_p - val_log_q_xs_p

                if not self.config.use_median:
                    val_mean_f_p = torch.mean(val_f_p)
                else:
                    val_mean_f_p = torch.median(val_f_p)
                val_max_f_p = torch.max(val_f_p)

                validation_metrics["val_mean_f_p"] = val_mean_f_p.item()
                validation_metrics["val_max_f_p"] = val_max_f_p.item()

                if self.config.fixed_mean_f is not None:
                    val_mean_f_p = torch.tensor(self.config.fixed_mean_f).to(
                        val_mean_f_p.device
                    )

                val_energy_supervision_weights_p = torch.ones_like(val_log_q_xs_p)

                val_lv_loss_p = LV_loss(
                    f_all=val_f_p,
                    mean_f=val_mean_f_p,
                    loss_weights=val_energy_supervision_weights_p,
                    huber_delta=self.config.huber_delta,
                    huber_estimate_delta_percentile=self.config.huber_estimate_delta_percentile,
                    p=self.config.p,
                    LV_normalization=self.config.LV_normalization,
                    LV_onesided=self.config.LV_onesided,
                )
                validation_metrics["val_LV_loss_p"] = val_lv_loss_p.item()

        return validation_metrics

    def calculate_loss(
        self, current_i: int | None = None, batch: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict, dict]:
        """Calculate the loss for the current iteration.

        Args:
            current_i (int): Current training iteration.
            batch (torch.Tensor, optional): Batch of samples. Defaults to None.

        Returns:
            tuple[torch.Tensor, dict, dict]: Loss value, additional metrics, and
                loss_components dict with individual (weighted) loss tensors for
                gradient norm computation.
        """

        additional_metrics = {}
        loss_components = {}  # Individual loss tensors for gradient norm logging

        (
            xs_off_policy,
            log_p_xs_off_policy,
            energy_supervision_weights_xs_off_policy,
            forward_kl_weights_xs_off_policy,
        ) = self.sample_batch_off_policy()

        if (
            isinstance(self._system, MolecularSystem) and self._system.cartesian
        ):  # Potentially apply augmentation for cart. tarflow
            xs_off_policy = self._system.apply_augmentation(
                xs_off_policy
            )  # If augmentations are turned off, this will just remove the COM from the batch
            assert (
                self.batch_size_on_policy == 0
            ), "On-policy samples currently not supported with cartesian molecular systems."

            if self._system._COM_augmentation:
                log_p_xs_off_policy -= com_energy_adjustment(
                    xs_off_policy,
                    sigma=(
                        self._system.sigma_COM_augmentation
                        if not self._system._COM_augmentation_target_adjustment_use_flow_sigma
                        else None
                    ),
                    use_chi3=self._system._COM_augmentation_use_chi3,
                )

        (
            xs_off_policy,
            log_p_xs_off_policy,
            energy_supervision_weights_xs_off_policy,
            forward_kl_weights_xs_off_policy,
        ) = (
            xs_off_policy.cuda(),
            log_p_xs_off_policy.cuda(),
            energy_supervision_weights_xs_off_policy.cuda(),
            forward_kl_weights_xs_off_policy.cuda(),
        )

        log_q_xs_off_policy = -1.0 * self.generator.energy(
            xs_off_policy, context=None
        ).view(-1)

        assert log_q_xs_off_policy.shape == log_p_xs_off_policy.shape

        loss = torch.tensor(0.0).to(xs_off_policy.device)

        if self.config.loss_weight_energy_supervision > 0.0:
            ES_loss_weight_multiplier = self._get_ES_loss_weight_multiplier(current_i)
            additional_metrics["ES_loss_weight_multiplier"] = ES_loss_weight_multiplier

            energy_supervision_mask = energy_supervision_weights_xs_off_policy > 0.0
            f_filtered = (log_p_xs_off_policy - log_q_xs_off_policy)[
                energy_supervision_mask
            ]
            log_q_xs_off_policy_filtered = log_q_xs_off_policy[energy_supervision_mask]
            energy_supervision_weights_filtered = (
                energy_supervision_weights_xs_off_policy[energy_supervision_mask]
            )

            if not self.config.use_median:
                mean_f_batch = torch.mean(f_filtered)
            else:
                mean_f_batch = torch.median(f_filtered)

            if self.config.detach_mean:
                mean_f_batch = mean_f_batch.detach()
            max_f = torch.max(f_filtered).detach()

            # Use EMA for mean_f if configured:
            if self.config.mean_f_EMA_beta is not None:
                if self._mean_f_EMA is None:
                    # Initialize EMA with the first batch
                    self._mean_f_EMA = mean_f_batch.detach().clone()
                else:
                    # Update EMA: EMA = beta * EMA + (1 - beta) * current_value
                    self._mean_f_EMA = (
                        self.config.mean_f_EMA_beta * self._mean_f_EMA
                        + (1 - self.config.mean_f_EMA_beta) * mean_f_batch.detach()
                    )
                mean_f = self._mean_f_EMA
                additional_metrics["mean_f_batch"] = mean_f_batch.item()
                additional_metrics["mean_f_EMA"] = self._mean_f_EMA.item()
            else:
                mean_f = mean_f_batch

            additional_metrics["mean_f"] = mean_f.item()
            additional_metrics["max_f"] = max_f.item()

            if self.config.fixed_mean_f is not None:
                mean_f = torch.tensor(self.config.fixed_mean_f).to(mean_f.device)

            ##### Feed in additional samples from q #####

            if self.batch_size_on_policy > 0:
                with torch.no_grad():
                    xs_q = self.generator.sample(self.batch_size_on_policy)
                xs_q = xs_q.detach()
                log_q_xs_q = -1.0 * self.generator.energy(xs_q).view(-1)

                log_p_xs_q = -1.0 * self.generator._target.energy(
                    xs_q, temperature=self.main_temp
                ).view(-1)
                self._energy_calls_counter += self.batch_size_on_policy

                assert log_q_xs_q.shape == log_p_xs_q.shape
                f_xs_q = log_p_xs_q - log_q_xs_q

                f_all = torch.cat([f_filtered, f_xs_q], dim=0)
                energy_supervision_weights_filtered = torch.cat(
                    [
                        energy_supervision_weights_filtered,
                        torch.ones_like(log_q_xs_q),
                    ],  # We always want to energy-supervise the on-policy samples, otherwise there is no point in obtaining them
                    dim=0,
                )
            else:
                f_all = f_filtered

            lv_loss = LV_loss(
                f_all=f_all,
                mean_f=mean_f,
                loss_weights=energy_supervision_weights_filtered,
                huber_delta=self.config.huber_delta,
                huber_estimate_delta_percentile=self.config.huber_estimate_delta_percentile,
                p=self.config.p,
                LV_normalization=self.config.LV_normalization,
                LV_onesided=self.config.LV_onesided,
            )
            additional_metrics["LV_loss"] = lv_loss.item()
            weighted_lv_loss = (
                self.config.loss_weight_energy_supervision
                * ES_loss_weight_multiplier
                * lv_loss
            )
            loss += weighted_lv_loss
            loss_components["LV"] = weighted_lv_loss

        if self.config.loss_weight_fwd_KL_p > 0.0:
            if not self.config.use_fwd_KL_path:  # Use standard forward KL
                log_q_xs_off_policy_filtered = log_q_xs_off_policy[
                    forward_kl_weights_xs_off_policy > 0.0
                ]
                forward_kl_weights_xs_off_policy_filtered = (
                    forward_kl_weights_xs_off_policy[
                        forward_kl_weights_xs_off_policy > 0.0
                    ]
                )

                loss_fwd_KL = torch.mean(
                    -log_q_xs_off_policy_filtered
                    * forward_kl_weights_xs_off_policy_filtered
                )
            else:
                assert torch.allclose(
                    forward_kl_weights_xs_off_policy[
                        forward_kl_weights_xs_off_policy > 0.0
                    ],
                    torch.ones_like(
                        forward_kl_weights_xs_off_policy[
                            forward_kl_weights_xs_off_policy > 0.0
                        ]
                    ),
                )

                loss_fwd_KL = forward_kld_path_loss(
                    generator=self.generator,
                    batch=xs_off_policy[forward_kl_weights_xs_off_policy > 0.0],
                    main_temp=self.main_temp,
                )

            additional_metrics["fwd_KL_loss_p"] = loss_fwd_KL.item()
            weighted_fwd_KL_loss = self.config.loss_weight_fwd_KL_p * loss_fwd_KL
            loss += weighted_fwd_KL_loss
            loss_components["fwd_KL"] = weighted_fwd_KL_loss

        # Validation loss calculation
        if (
            self.config.validation_every is not None
            and current_i is not None
            and (current_i + 1) % self.config.validation_every == 0
        ):
            validation_metrics = self._calculate_validation_metrics()
            additional_metrics.update(validation_metrics)

        return loss, additional_metrics, loss_components

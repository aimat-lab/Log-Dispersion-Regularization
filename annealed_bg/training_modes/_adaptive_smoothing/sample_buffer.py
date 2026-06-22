import gc
from typing import Callable, Optional

import numpy as np
import torch
from bgflow import BoltzmannGenerator

from annealed_bg.config.training_modes.adaptive_smoothing import AdaptiveSmoothingConfig


class SampleBuffer:
    def __init__(
        self,
        dim: int,
        config: AdaptiveSmoothingConfig,
        augmentation_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self._dim = dim
        self._config = config
        self._augmentation_fn = augmentation_fn
        self._call_counter = 0

        max_n_samples = config.n_samples_per_step

        self._model_sample_buffer: torch.Tensor = torch.empty(
            (max_n_samples, dim), device="cpu"
        )
        self._target_log_prob_buffer: torch.Tensor = torch.empty(
            (max_n_samples, 1), device="cpu"
        )
        self._model_log_prob_buffer: torch.Tensor = torch.empty(
            (max_n_samples, 1), device="cpu"
        )
        self.additional_log_probs_buffer: torch.Tensor | None = (
            None  # Allows us to store additional log-probabilities if needed.
        )

        self._n_total_samples: int = 0  # Current number of valid samples in the buffer

        self._eta_star: Optional[float] = None
        self._lambda_star: Optional[float] = None
        self._temperature: Optional[float] = None
        self._logZ_intermediate: Optional[float] = None

        # Determines the current position for mini-batch sampling
        self._current_index = 0

    def _populate_buffer_batchwise(self, generator: BoltzmannGenerator):
        assert (
            self.additional_log_probs_buffer is None
        ), "Repopulating buffer while additional log-probabilities are stored is likely unintended. Set additional_log_probs_buffer to None before repopulating."

        n_samples = self._config.n_samples_per_step
        max_samples_per_batch = int(2**12)

        model_samples: torch.Tensor
        model_energy: torch.Tensor

        model_sample_buffer_view = self._model_sample_buffer[0:]
        target_log_prob_buffer_view = self._target_log_prob_buffer[0:]
        model_log_prob_buffer_view = self._model_log_prob_buffer[0:]

        total_nan = 0
        num_valid_samples = 0
        with torch.no_grad():
            for i in range(0, n_samples, max_samples_per_batch):
                # batch_size takes max_samples except potentially in the
                # last iteration to not over-fill the buffer.
                batch_size = min(max_samples_per_batch, n_samples - num_valid_samples)

                model_samples, model_energy = generator.sample(
                    batch_size, with_energy=True
                )
                model_log_prob = -model_energy

                target_energy: torch.Tensor = generator._target.energy(
                    model_samples, temperature=self._config.base_temp
                )
                target_log_prob = -target_energy

                # Move batch to buffer
                nan_mask = target_log_prob.isnan().squeeze(1)
                num_nan = int(nan_mask.sum().item())

                if num_nan == batch_size:
                    continue  # skip bad batch entirely

                valid_mask = ~nan_mask

                # Filter out nan
                model_samples = model_samples[valid_mask].cpu()
                model_log_prob = model_log_prob[valid_mask].cpu()
                target_log_prob = target_log_prob[valid_mask].cpu()

                # Adjust actual batch-size (filtered out NaNs)
                batch_size = batch_size - num_nan

                # Write to large buffer
                model_sample_buffer_view[
                    num_valid_samples : num_valid_samples + batch_size
                ] = model_samples
                model_log_prob_buffer_view[
                    num_valid_samples : num_valid_samples + batch_size
                ] = model_log_prob
                target_log_prob_buffer_view[
                    num_valid_samples : num_valid_samples + batch_size
                ] = target_log_prob

                total_nan += num_nan
                num_valid_samples += batch_size

        self._n_total_samples = num_valid_samples
        return total_nan

    def _estimate_logZ_intermediate(self):
        with torch.no_grad():
            _, model_log_prob, target_log_prob = self.get_data()
            unnormalized_log_iw = self.get_unnormalized_log_importance_weights(
                target_log_prob=target_log_prob, model_log_prob=model_log_prob
            )
            logN = torch.tensor(model_log_prob.shape[0]).log()
            return unnormalized_log_iw.logsumexp(dim=0) - logN

    def repopulate(self, generator: BoltzmannGenerator):
        """Populate buffer with new samples."""

        self._call_counter += 1

        total_nan = self._populate_buffer_batchwise(generator)

        if (self._call_counter % 10) == 0:
            gc.collect()
            torch.cuda.empty_cache()

        return total_nan

    def set_multipliers(self, eta_star: float, lambda_star: float, temperature: float):
        """
        Arguments:
            - eta_star: The KL/trust-region multiplier
            - lambda_star: The entropy multiplier
            - target_temperature: The temperature of the target (p^{1/T})
        """
        self._eta_star = eta_star
        self._lambda_star = lambda_star
        self._temperature = temperature

    def _resample_data_categorical(self):
        with torch.no_grad():
            model_samples, model_log_prob, target_log_prob = self.get_data()
            unnormalized_log_iw = self.get_unnormalized_log_importance_weights(
                target_log_prob=target_log_prob, model_log_prob=model_log_prob
            )
            log_importance_weights = (
                unnormalized_log_iw - unnormalized_log_iw.logsumexp(dim=0)
            )
            probs = log_importance_weights.exp().flatten()

            resample_to = log_importance_weights.shape[0]

            # Switch to numpy to avoid 2^24 elements limit of torch.multinomial
            indices = np.random.choice(
                np.arange(probs.shape[0]),
                size=resample_to,
                replace=True,
                p=probs.cpu().numpy(),
            )
            indices = torch.from_numpy(indices)

            unique_samples: int = torch.unique(indices).numel()
            print(
                f"Downsample current buffer of size {probs.shape[0]} to {resample_to} samples with {unique_samples} unique samples"
            )

            # Only keep the resampled data
            model_samples[:] = model_samples[indices]
            model_log_prob[:] = model_log_prob[indices]
            target_log_prob[:] = target_log_prob[indices]

            # For some reason, gpu memory increases without this,
            # probably due to cuda not freeing memory properly
            torch.cuda.empty_cache()

    def apply_importance_weight_strategy(self):
        if self._config.importance_weight_strategy in ["buffer", "resample"]:
            self._logZ_intermediate = self._estimate_logZ_intermediate()
            print("logZ intermediate estimate", self._logZ_intermediate)

        if self._config.importance_weight_strategy == "resample":
            self._resample_data_categorical()

    def get_data(self, include_additional_log_probs: bool = False):
        """
        Returns a view of the model-samples, model-log-prob and target-log-prob.
        """
        model_samples = self._model_sample_buffer[
            0 : self.size()
        ]  # Only return valid samples
        model_log_prob = self._model_log_prob_buffer[0 : self.size()]
        target_log_prob = self._target_log_prob_buffer[0 : self.size()]

        if include_additional_log_probs:
            assert (
                self.additional_log_probs_buffer is not None
            ), "No additional log-probabilities stored in the buffer."

            additional_log_probs = self.additional_log_probs_buffer[0 : self.size()]
            return model_samples, model_log_prob, target_log_prob, additional_log_probs
        else:
            return model_samples, model_log_prob, target_log_prob

    def size(self):
        return self._n_total_samples

    def capacity(self):
        return self._model_sample_buffer.shape[0]

    def permute(self):
        permutation = torch.randperm(self.size())

        model_samples, model_log_prob, target_log_prob = self.get_data()

        new_model_samples = model_samples[permutation]
        new_target_log_prob = target_log_prob[permutation]
        new_model_log_prob = model_log_prob[permutation]

        size = model_samples.shape[0]
        self._model_sample_buffer[:size] = new_model_samples
        self._target_log_prob_buffer[:size] = new_target_log_prob
        self._model_log_prob_buffer[:size] = new_model_log_prob
        self._current_index = 0

        if (
            self.additional_log_probs_buffer is not None
        ):  # Also permute additional log-probs if they exist
            additional_log_probs = self.additional_log_probs_buffer[0 : self.size()]
            new_additional_log_probs = additional_log_probs[permutation]
            self.additional_log_probs_buffer[0:size] = new_additional_log_probs

    def get_unnormalized_log_importance_weights(
        self, target_log_prob: torch.Tensor, model_log_prob: torch.Tensor, alpha: float
    ):
        if alpha == 0.0:
            return (
                target_log_prob / self._temperature
                - model_log_prob * (1 + self._lambda_star)
            ) / (1 + self._eta_star + self._lambda_star)
        else:
            lm_factor1 = np.log(self._eta_star / (1.0 + self._eta_star))
            lm_factor2 = np.log(1.0 / (1.0 + self._eta_star))
            interm_unnormalized_log_prob = (
                torch.logaddexp(
                    lm_factor1 + model_log_prob * alpha,
                    lm_factor2 + target_log_prob * alpha / self._temperature,
                )
                / alpha
            )

            unnormalized_log_importance_weights = (
                interm_unnormalized_log_prob - model_log_prob
            )
            return unnormalized_log_importance_weights

    def get_intermediate_log_prob(
        self, target_log_prob: torch.Tensor, model_log_prob: torch.Tensor, alpha: float
    ) -> torch.Tensor:
        if alpha == 0.0:
            eta_star = self._eta_star
            lam_star = self._lambda_star

            model_scale = eta_star / (1 + eta_star + lam_star)
            target_scale = 1 / (self._temperature * (1 + eta_star + lam_star))
            intermediate_log_prob = (
                model_scale * model_log_prob + target_scale * target_log_prob
            )
            return intermediate_log_prob
        else:
            lm_factor = np.log(self._eta_star) - np.log(self._eta_star + 1)

            interm_unnormalized_log_prob = (
                torch.logaddexp(
                    lm_factor + np.log(self._eta_star) + model_log_prob * alpha,
                    lm_factor + target_log_prob * alpha / self._temperature,
                )
                / alpha
            )
            return interm_unnormalized_log_prob

    def sample(self, n_samples: int, include_additional_log_probs: bool = False):
        assert (
            n_samples <= self.size()
        ), f"Requested {n_samples} samples, but only {self.size()} available in buffer."

        if n_samples + self._current_index > self.size():
            self.permute()

        data = self.get_data(include_additional_log_probs=include_additional_log_probs)
        model_samples = data[0][
            self._current_index : self._current_index + n_samples
        ].cuda()
        target_log_prob = data[2][
            self._current_index : self._current_index + n_samples
        ].cuda()
        model_log_prob = data[1][
            self._current_index : self._current_index + n_samples
        ].cuda()
        if include_additional_log_probs:
            additional_log_probs = data[3][
                self._current_index : self._current_index + n_samples
            ].cuda()

        self._current_index += n_samples

        require_importance_weights = self._config.importance_weight_strategy in [
            "batch",
            "buffer",
        ]

        if require_importance_weights:
            unnormalized_log_importance_weights = (
                self.get_unnormalized_log_importance_weights(
                    target_log_prob, model_log_prob, self._config.alpha
                )
            )

            if self._config.importance_weight_strategy == "batch":
                log_importance_weights = (
                    unnormalized_log_importance_weights
                    - torch.logsumexp(unnormalized_log_importance_weights, 0)
                )
            elif self._config.importance_weight_strategy == "buffer":
                # E[w(x)/{Z(eta)} \log q(x)] \approx 1/{Z(eta)} 1/{batchsize} \sum_i[w(x_i) \log q(x_i)]
                log_batch = torch.tensor(n_samples, device="cuda").log()
                log_importance_weights = (
                    unnormalized_log_importance_weights
                    - self._logZ_intermediate
                    - log_batch
                )
            else:
                raise RuntimeError(
                    f"importance_weight_normalization of type '{self._config.importance_weight_strategy}' not supported"
                )
        else:
            # Divide by batch so that the importance weights sum to 1.
            log_batch = torch.tensor(n_samples, device="cuda").log()
            log_importance_weights = (
                torch.zeros((n_samples, 1), device="cuda") - log_batch
            )

        if self._augmentation_fn is not None:
            model_samples = (
                # If augmentations are turned off, this will just remove the COM from the batch
                self._augmentation_fn(model_samples)
            )

        if include_additional_log_probs:
            return (
                log_importance_weights.detach(),
                model_samples.detach(),
                target_log_prob.detach(),
                model_log_prob.detach(),
                additional_log_probs.detach(),
            )
        else:
            return (
                log_importance_weights.detach(),
                model_samples.detach(),
                target_log_prob.detach(),
                model_log_prob.detach(),
            )

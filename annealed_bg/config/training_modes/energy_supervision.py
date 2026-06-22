from typing import Literal

from annealed_bg.config.training_modes.base import TrainingModeConfig


class EnergySupervisionTrainingModeConfig(TrainingModeConfig):
    mode_name: Literal["energy_supervision"]

    fixed_mean_f: float | None
    detach_mean: bool
    use_median: bool
    mean_f_EMA_beta: float | None

    fraction_on_policy: float

    loss_weight_energy_supervision: float
    loss_weight_energy_supervision_scheduler: Literal["cosine"] | None
    loss_weight_energy_supervision_scheduler_T_max: int | None
    energy_supervision_loss_type: Literal["LV"]

    use_fwd_KL_path: bool
    loss_weight_fwd_KL_p: float
    p_data_source: Literal["p_hat", "IS_resampled", "path"]
    p_data_source_dataset_path: str | None  # Only used if p_data_source is "path".
    train_fraction_from_p_hat: float  # p_hat is the potentially biased data. Determines how much of a batch is from p_hat (instead of p). Only relevant if p_data_source is not "p_hat", since in this case all data is from p_hat.
    p_hat_energy_supervision_rel_weight: float  # Allows one to turn off energy supervision on p_hat, and only use energy supervision on IS samples.

    IS_NO_samples: int | None  # Only used if p_data_source is IS_resampled
    IS_resample_to: int | None  # Only used if p_data_source is IS_resampled
    repeat_IS_N_times: (
        int  # Number of times to repeat IS (to avoid OOM with large IS_NO_samples)
    )
    IS_clip_top_k_weights_fraction: float | None

    p_energy_supervision_rel_weight: float  # Additional weighting to be applied to the samples from p in the off-policy loss. Only used if p_data_source is IS_resampled or path.

    # LV options:
    huber_delta: (
        float | None
    )  # If this is not None, p will be ignored and the huber loss will be used
    huber_estimate_delta_percentile: (
        float | None
    )  # If this is not None, it determines the huber_delta based on the percentile of the deltas in each batch.
    p: float
    LV_onesided: bool
    LV_normalization: Literal["LV", "sqrt_LV", "L1_LV"] | None

    # Validation options:
    validation_every: int | None
    IS_validation_NO_samples: int | None  # Only used if p_data_source is IS_resampled
    IS_validation_resample_to: int | None  # Only used if p_data_source is IS_resampled

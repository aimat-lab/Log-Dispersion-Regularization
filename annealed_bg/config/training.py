from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from annealed_bg.config.lr_schedulers import (
    CosineAnnealingLRSchedulerConfig,
    CosineAnnealingWarmRestartsLRSchedulerConfig,
    StepLRSchedulerConfig,
)
from annealed_bg.config.training_modes.adaptive_smoothing import AdaptiveSmoothingConfig
from annealed_bg.config.training_modes.energy_supervision import (
    EnergySupervisionTrainingModeConfig,
)
from annealed_bg.config.training_modes.fab import FabTrainingModeConfig
from annealed_bg.config.training_modes.forward_kld import ForwardKLDTrainingModeConfig
from annealed_bg.config.training_modes.forward_kld_path import (
    ForwardKLDPathTrainingModeConfig,
)
from annealed_bg.config.training_modes.reverse_kld import ReverseKLDTrainingModeConfig
from annealed_bg.config.training_modes.reweighting import ReweightingTrainingModeConfig


class EnergyRegularizerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    energy_high: float | None
    energy_max: float | None


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: PositiveInt
    max_iter: NonNegativeInt

    training_mode: (
        FabTrainingModeConfig
        | ForwardKLDTrainingModeConfig
        | ReverseKLDTrainingModeConfig
        | ReweightingTrainingModeConfig
        | AdaptiveSmoothingConfig
        | EnergySupervisionTrainingModeConfig
        | ForwardKLDPathTrainingModeConfig
    ) = Field(discriminator="mode_name")

    train_dataset_max_samples: (
        PositiveInt | None
    )  # Only applies to training modes that use data. If set, we take the first N samples from the dataset for training.

    max_grad_norm: float | None  # Gradient norm clipping
    warmup_iters: NonNegativeInt | None  # Linear lr warmup iterations
    log_component_grad_norms: bool  # Log gradient norms for individual loss components (only on logging steps)

    # Optimizer settings:
    optimizer: Literal["adam", "adamw"]
    lr: float
    weight_decay: float | None
    betas: tuple[float, float]

    energy_regularizer: (
        EnergyRegularizerConfig | None
    )  # Ignored for non-OpenMM type systems!

    lr_scheduler: (
        CosineAnnealingWarmRestartsLRSchedulerConfig
        | CosineAnnealingLRSchedulerConfig
        | StepLRSchedulerConfig
        | None
    ) = Field(discriminator="scheduler_type")

    # Checkpoint to be loaded into generator before starting training. If "default", the default checkpoint from the system config is used.
    # This can be used to initialize the generator with a pretrained model.
    checkpoint_path: str | None

    standardize_input: bool  # Only allowed for cartesian molecular systems

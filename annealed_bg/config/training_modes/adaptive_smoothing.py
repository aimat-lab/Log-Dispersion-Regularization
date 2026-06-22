from typing import Annotated, Literal, Optional, Union

from pydantic import ConfigDict, Field, PositiveFloat, PositiveInt

from annealed_bg.config.training_modes.base import TrainingModeConfig


class CosineTemperatureScheduleConfig(TrainingModeConfig):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["cosine"]  # cosine temperature schedule

    initial_temperature: Annotated[float, Field(ge=1.0)]
    max_iter: PositiveInt

    # ratio \in [0, 1] which controls the relative number of iterations,
    # compared to the total number of iterations,
    # after which the schedule outputs a temperature of 1:
    one_after_ratio: Annotated[float, Field(ge=0.0, le=1.0)]


class GeometricTemperatureScheduleConfig(TrainingModeConfig):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["geometric"]

    initial_temperature: Annotated[float, Field(ge=1.0)]
    max_iter: PositiveInt
    start_tempering: Annotated[float, Field(ge=0.0, le=1.0)]
    one_after_ratio: Annotated[float, Field(ge=0.0, le=1.0)]


class LinearTemperatureScheduleConfig(TrainingModeConfig):
    model_config = ConfigDict(extra="forbid")
    strategy: Literal["linear"]

    initial_temperature: Annotated[float, Field(ge=1.0)]
    max_iter: PositiveInt
    start_tempering: Annotated[float, Field(ge=0.0, le=1.0)]
    one_after_ratio: Annotated[float, Field(ge=0.0, le=1.0)]


TemperatureScheduleConfig = Union[
    CosineTemperatureScheduleConfig,
    GeometricTemperatureScheduleConfig,
    LinearTemperatureScheduleConfig,
]


class PlotConfig(TrainingModeConfig):
    model_config = ConfigDict(extra="forbid")

    plot: bool = False
    max_eta: float = 25
    max_lambda: float = 25
    steps: int = 200


class AdaptiveSmoothingConfig(TrainingModeConfig):
    mode_name: Literal["adaptive_smoothing"]
    iterations_per_step: PositiveInt
    n_samples_per_step: PositiveInt

    loss_name: Literal["forward_kl", "energy_supervision", "forward_kl_path"] = (
        "forward_kl"
    )

    energy_supervision_loss_weight_fwd_KL: float | None
    energy_supervision_abs: bool
    energy_supervision_detach_mean: bool
    energy_supervision_use_buffer_log_Z: bool
    old_buffers_fractions: (
        list[float] | None
    )  # Specify how much of the data in each batch should come from old buffers.

    eps_tr: Optional[PositiveFloat]
    alpha: float = 0.0
    base_temp: PositiveFloat

    eps_ent: Optional[float] = None

    entropy_constraint: Literal["difference", "absolute"] = "difference"

    importance_weight_strategy: Literal["batch", "buffer", "resample"] = "batch"
    """
    Possible values:
        batch: logZ is estimated per batch -> standard normalized importance weighting
        buffer: logZ is estimated once for every buffer. This yields more accurate importance 
                weights but noisier gradient norms, which might be harmful in combination with certain optimizers.
        resample: The normalized importance weights are computed for the entire buffer, which gets resampled.
    """

    dual_plot_cfg: PlotConfig = PlotConfig()

    temperature_schedule: TemperatureScheduleConfig = Field(discriminator="strategy")

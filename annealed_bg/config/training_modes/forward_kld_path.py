from typing import Literal

from annealed_bg.config.training_modes.base import TrainingModeConfig


class ForwardKLDPathTrainingModeConfig(TrainingModeConfig):
    mode_name: Literal["forward_kld_path"]

from annealed_bg.config.system import GMMConfig, MolecularConfig, SystemConfig
from annealed_bg.config.training import EnergyRegularizerConfig
from annealed_bg.systems.base import System
from annealed_bg.systems.gmm.system import GMMSystem
from annealed_bg.systems.molecular.system import MolecularSystem


def create_system(
    system_cfg: SystemConfig,
    energy_regularizer_cfg: EnergyRegularizerConfig | None,
    n_workers: int,
    system_temp: float,
    hydrogen_bond_length_constraints: bool,
    standardizer_std: float | None = None,
) -> System:
    if system_cfg.system_specifics.system_type == "molecular":
        assert isinstance(system_cfg.system_specifics, MolecularConfig)

        system = MolecularSystem(
            system_cfg.name,
            energy_regularizer_cfg,
            n_workers,
            system_temp,
            cartesian=system_cfg.system_specifics.cartesian,
            hydrogen_bond_length_constraints=hydrogen_bond_length_constraints,
            rotation_augmentation=system_cfg.system_specifics.rotation_augmentation,
            COM_augmentation=system_cfg.system_specifics.COM_augmentation,
            COM_augmentation_target_adjustment_use_flow_sigma=system_cfg.system_specifics.COM_augmentation_target_adjustment_use_flow_sigma,
            COM_augmentation_use_chi3=system_cfg.system_specifics.COM_augmentation_use_chi3,
            COM_augmentation_sqrt=system_cfg.system_specifics.COM_augmentation_sqrt,
            standardizer_std=standardizer_std,
        )
    elif system_cfg.system_specifics.system_type == "gmm":
        assert isinstance(system_cfg.system_specifics, GMMConfig)

        system = GMMSystem(system_temp, config=system_cfg.system_specifics)
    else:
        raise ValueError(
            f"Unknown system {system_cfg.name} of type {system_cfg.system_specifics.system_type}"
        )

    return system

import bgflow as bg
import torch
from bgflow import BoltzmannGenerator
from bgflow.nn import InverseFlow
from bgflow.nn.flow.sequential import SequentialFlow
from bgflow.nn.flow.torchtransform import TorchTransform

from annealed_bg.config.main import Config
from annealed_bg.generator.layers import (
    add_IC_constraint_layers,
    add_learnable_layers,
    create_IC_trafo,
)
from annealed_bg.generator.standardize import StandardizerFlow
from annealed_bg.systems.base import System
from annealed_bg.systems.factory import create_system
from annealed_bg.systems.molecular.system import MolecularSystem


def create_generator(cfg: Config, standardizer_std: float | None = None) -> tuple[
    BoltzmannGenerator,
    BoltzmannGenerator,
    SequentialFlow,
    System,
]:
    """
    Create a Boltzmann generator according to the given configuration.

    Returns:
    - generator:
        Outputs Cartesian samples (either by modeling Cartesian coordinates directly or by appended IC->Cartesian trafo)
    - generator_IC:
        Outputs internal coordinate samples (either by modeling them directly or by appending Cartesian->IC trafo)
    - IC_trafo:
        IC->Cartesian trafo
    - system: System object
    """

    system = create_system(
        cfg.system,
        energy_regularizer_cfg=cfg.training.energy_regularizer,
        n_workers=cfg.general.n_workers,
        system_temp=cfg.main_temp,
        hydrogen_bond_length_constraints=(
            cfg.system.system_specifics.hydrogen_bond_length_constraints
            if cfg.system.system_specifics.system_type == "molecular"
            else False
        ),
        standardizer_std=standardizer_std,
    )

    prior_type, prior_kwargs = system.get_prior_type_and_kwargs(cfg.flow.transform_type)

    cartesian_molecular = isinstance(system, MolecularSystem) and system.cartesian

    if cartesian_molecular:
        # Cartesian prior:
        prior_shape_info = bg.ShapeDictionary()
        cart_dim = (
            system.IC_shape_info.dim_all() + 6
        )  # 3 DOF rotation + 3 DOF translation
        prior_shape_info[bg.TARGET] = (cart_dim,)
    else:  # If molecular IC or non-molecular system; for non-molecular systems, the IC trafo is just the identity
        prior_shape_info = system.IC_shape_info

    ##### Build generator #####
    builder = bg.BoltzmannGeneratorBuilder(
        prior_dims=prior_shape_info,
        prior_type=prior_type,
        prior_kwargs=prior_kwargs,
        device="cuda",
        dtype=torch.float32,
    )

    ##### Add flow layers #####

    if (
        not isinstance(system, MolecularSystem) and prior_shape_info[bg.TARGET][0] == 2
    ):  # This makes expressing the architecture for the GMM system much easier, as we can use "X1" and "X2" to implement swaps
        X1 = bg.TensorInfo("X1", False, True)
        X2 = bg.TensorInfo("X2", False, True)
        builder.add_split(bg.TARGET, (X1, X2), ([0], [1]))

    add_learnable_layers(
        cfg.flow, builder, system
    )  # Adds either coupling layers or tarflow

    if (
        not isinstance(system, MolecularSystem) and prior_shape_info[bg.TARGET][0] == 2
    ):  # Merge back
        builder.add_merge((X1, X2), bg.TARGET, sizes_or_indices=([0], [1]))

    ##### Add optional scaling and shifting layer (used for GMM) #####
    if system.scale_and_shift_after_flow is not None:
        scale, shift = system.scale_and_shift_after_flow

        loc = torch.ones(*builder.current_dims[bg.TARGET], **builder.ctx) * shift
        scale = torch.ones(*builder.current_dims[bg.TARGET], **builder.ctx) * scale
        affine = TorchTransform(
            torch.distributions.AffineTransform(loc=loc, scale=scale), 1
        )
        builder.add_layer(affine, what=(bg.TARGET,))

    ##### Add constraint layers (only for molecular IC flows) #####

    # This includes chirality constraints and permutation constraints
    min_energy_structure = add_IC_constraint_layers(cfg, builder, system)

    ##### Add standardization layer (only for cartesian flows) #####

    if cfg.training.standardize_input:
        assert (
            cartesian_molecular
        ), "Standardization only allowed for cartesian molecular systems"
        assert (
            standardizer_std is not None
        ), "Standardization std must be provided if standardization is enabled"

        standardizer = StandardizerFlow(std=standardizer_std)
        builder.add_layer(standardizer)

    ##### Build the generator up to here #####

    _built_generator = builder.build_generator(check_target=False)
    _built_generator._target = system

    if isinstance(system, MolecularSystem):
        if system.cartesian:
            generator_cart = _built_generator
            generator_IC = None  # To be built below
        else:  # IC
            generator_IC = _built_generator
            generator_cart = None  # To be built below
    else:
        generator_IC = _built_generator
        generator_cart = _built_generator

    ##### Build the IC trafo #####
    # If cartesian coordinates are used, the IC trafo is later only used for evaluation.

    if isinstance(system, MolecularSystem):
        IC_trafo = create_IC_trafo(cfg.flow, system, min_energy_structure)
    else:
        IC_trafo = SequentialFlow([])  # Identity trafo

    ##### Combine the IC trafo with the generator #####

    if isinstance(system, MolecularSystem):
        if system.cartesian:
            inv_IC_trafo = InverseFlow(IC_trafo)  # Cartesian -> IC
            cart_flow_plus_inverse_IC_trafo = generator_cart.flow._blocks + [
                inv_IC_trafo
            ]
            generator_IC = BoltzmannGenerator(
                prior=generator_cart._prior,
                flow=SequentialFlow(
                    cart_flow_plus_inverse_IC_trafo,
                ),
                target=generator_cart._target,
            )
        else:
            IC_flow_plus_IC_trafo = generator_IC.flow._blocks + IC_trafo._blocks
            generator_cart = BoltzmannGenerator(
                prior=generator_IC._prior,
                flow=SequentialFlow(
                    IC_flow_plus_IC_trafo,
                ),
                target=generator_IC._target,
            )

    print(
        "Total number of parameters in the generator",
        sum(p.numel() for p in generator_cart.parameters()),
    )

    return generator_cart, generator_IC, IC_trafo, system

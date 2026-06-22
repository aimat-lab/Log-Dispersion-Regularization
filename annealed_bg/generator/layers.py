import os

import bgflow as bg
import bgmol
import numpy as np
import torch
from bgmol import bond_constraints
from openmm import Platform
from openmm.unit import nanometer

from annealed_bg.config.flow import CouplingConfig, FlowConfig, TarflowConfig
from annealed_bg.config.main import Config
from annealed_bg.generator.conditioners.dense import _make_dense_conditioner
from annealed_bg.generator.IC_scaler import ICScaler
from annealed_bg.generator.tarflow import TarFlowWrapper
from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.utils.architecture_parsing import parse_architecture_layer_str
from annealed_bg.utils.permutations import (
    get_torsion_indices_for_permutation_constraints,
)


def add_learnable_layers(
    flow_cfg: FlowConfig, builder: bg.BoltzmannGeneratorBuilder, system: System
):
    if isinstance(flow_cfg.architecture, CouplingConfig):
        if flow_cfg.transform_type == "rnvp":
            transformer_type = bg.AffineTransformer
        elif flow_cfg.transform_type == "spline":
            transformer_type = bg.ConditionalSplineTransformer
        else:
            raise ValueError("Invalid transform_type")

        transformer_kwargs = dict()
        if flow_cfg.transform_type == "spline":
            transformer_kwargs["spline_disable_identity_transform"] = True
            # Note: Settings this to True does not actually disable the identity transform, rather it makes the spline
            # an identity transform if the conditioner network outputs np.log(np.exp(1 - DEFAULT_MIN_DERIVATIVE) - 1),
            # which is what we use for initialization of the bias of the conditioner network.

        if flow_cfg.transform_type == "spline":
            if system.spline_range is not None:
                transformer_kwargs["bottom"] = system.spline_range[0]
                transformer_kwargs["left"] = system.spline_range[0]
                transformer_kwargs["right"] = system.spline_range[1]
                transformer_kwargs["top"] = system.spline_range[1]

        conditioner_factory = _make_dense_conditioner
        conditioner_kwargs = {}
        conditioner_kwargs["hidden"] = flow_cfg.architecture.hidden
        if flow_cfg.architecture.use_silu_activation:
            conditioner_kwargs["activation"] = torch.nn.SiLU()
        conditioner_kwargs["add_skip_connection"] = (
            flow_cfg.architecture.add_skip_connection
        )
        if flow_cfg.transform_type == "rnvp":
            conditioner_kwargs["init_spline_identity"] = False
            conditioner_kwargs["init_zeros"] = True
        elif flow_cfg.transform_type == "spline":
            conditioner_kwargs["num_bins"] = flow_cfg.spline_num_bins

        shift_gen = torch.Generator().manual_seed(123)
        mask_gen = np.random.default_rng(seed=321)

        for item in flow_cfg.architecture.layers:
            if len(item) == 4:
                what_str, on_str, add_reverse, temp_aware = item
            else:
                what_str, on_str, add_reverse = item
                temp_aware = False

            what, on = parse_architecture_layer_str(
                what_str, on_str, builder.current_dims
            )

            builder.add_condition(
                what,
                on=on,
                add_reverse=add_reverse,
                rng=mask_gen,
                conditioner_type="dense",
                transformer_type=transformer_type,
                transformer_kwargs=transformer_kwargs,
                context_dims=1 if temp_aware else 0,
                conditioner_factory=conditioner_factory,
                **conditioner_kwargs,
            )
            if (
                flow_cfg.architecture.torsion_shifts
                and isinstance(system, MolecularSystem)
                and not system.cartesian
            ):
                builder.add_torsion_shifts(torch.rand((), generator=shift_gen))
    elif isinstance(flow_cfg.architecture, TarflowConfig):
        tarflow_wrapper = TarFlowWrapper(
            cart_dim=builder.current_dims[bg.TARGET][0],
            tarflow_cfg=flow_cfg.architecture,
        )
        builder.add_layer(tarflow_wrapper)
    else:
        raise ValueError("Invalid flow architecture")


def add_IC_constraint_layers(
    cfg: Config,
    builder: bg.BoltzmannGeneratorBuilder,
    system: System,
):
    ##### Add chirality constraint layers #####
    if (
        isinstance(system, MolecularSystem)
        and cfg.system.system_specifics.constrain_chirality
        and not system.cartesian
    ):
        assert isinstance(
            system, MolecularSystem
        ), "Chirality constraints are only supported for molecular systems"

        chiral_torsions = bgmol.is_chiral_torsion(
            system.coordinate_trafo_openmm.torsion_indices,
            system.openmm_system.mdtraj_topology,
        )
        builder.add_constrain_chirality(chiral_torsions)
        system._NO_constraint_layers += 1

        chiral_torsions_indices = np.argwhere(chiral_torsions).flatten()
        print("Added constraint for chirality of torsions:", chiral_torsions_indices)

    ##### Prepare minimum energy structure #####
    if cfg.flow.min_energy_structure_path is None and isinstance(
        system, MolecularSystem
    ):
        print(
            "No path to minimum energy structure given, performing energy minimization..."
        )
        sim = system.openmm_system.create_openmm_simulation(
            platform=Platform.getPlatformByName("CUDA"),
            temperature=cfg.main_temp,
        )
        sim.minimizeEnergy()
        state = sim.context.getState(getPositions=True)
        position = state.getPositions(True).value_in_unit(nanometer)
        min_energy_structure_path = os.path.join(
            "./input_files/", cfg.system.name, "position_min_energy.pt"
        )
        torch.save(
            torch.tensor(
                position.reshape(
                    1, 3 * system.openmm_system.system.getNumParticles()
                ).astype(np.float64)
            ),
            min_energy_structure_path,
        )
        print("New minimum energy structure saved to", min_energy_structure_path)

        del sim
    else:
        min_energy_structure_path = cfg.flow.min_energy_structure_path

    if isinstance(system, MolecularSystem):
        min_energy_structure = torch.load(min_energy_structure_path).to(
            dtype=torch.get_default_dtype()
        )
    else:
        min_energy_structure = None

    ##### Potentially add layers for constraining permutations #####

    if (
        isinstance(system, MolecularSystem)
        and cfg.system.system_specifics.constrain_permutations
        and not system.cartesian
    ):
        constrain_right, constrain_left = (
            get_torsion_indices_for_permutation_constraints(
                system=system,
                reference_minimum_energy_structure_cart=min_energy_structure,
            )
        )

        if (
            cfg.system.system_specifics.additional_torsions_constrained_right
            is not None
        ):
            constrain_right = (
                constrain_right
                + cfg.system.system_specifics.additional_torsions_constrained_right
            )
        if cfg.system.system_specifics.additional_torsions_constrained_left is not None:
            constrain_left = (
                constrain_left
                + cfg.system.system_specifics.additional_torsions_constrained_left
            )

        # Let's "abuse" "add_constrain_chirality", because it does exactly what we want:
        builder.add_constrain_chirality(constrain_right, right_handed=False)
        builder.add_constrain_chirality(constrain_left, right_handed=True)
        system._NO_constraint_layers += 2

    return min_energy_structure


def create_IC_trafo(
    flow_cfg: FlowConfig, system: MolecularSystem, min_energy_structure: torch.Tensor
):
    IC_prior_type, IC_prior_kwargs = system.get_IC_prior_type_and_kwargs(
        flow_cfg.transform_type
    )
    builder_IC_trafo = bg.BoltzmannGeneratorBuilder(
        prior_dims=system.IC_shape_info,
        prior_type=IC_prior_type,
        prior_kwargs=IC_prior_kwargs,
        target=system,
        device="cuda",
        dtype=torch.float32,
    )

    constraints = bond_constraints(
        system.openmm_system.system, system.coordinate_trafo_openmm
    )
    ic_scaler = ICScaler(
        min_energy_structure,
        ic_trafo=system.coordinate_trafo_openmm,
        constrained_bond_indices=constraints[0],
    )
    ic_scaler = ic_scaler.to("cuda")
    builder_IC_trafo.add_layer(ic_scaler)

    ##### Add hydrogen bond length constraints #####

    if len(constraints[0]) > 0:
        builder_IC_trafo.add_merge_constraints(*constraints)

    #########

    builder_IC_trafo.add_map_to_cartesian(
        coordinate_transform=system.coordinate_trafo_openmm
    )

    IC_trafo = builder_IC_trafo.build_flow()

    print("Number of created internal coordinate layers:", len(builder_IC_trafo.layers))

    return IC_trafo

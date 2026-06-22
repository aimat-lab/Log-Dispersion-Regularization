import argparse
import pickle
import time

import hydra
import omegaconf

from annealed_bg.config.main import Config
from annealed_bg.evaluation.plot import plot_IC_marginals, plot_tica
from annealed_bg.generator.create_generator import create_generator
from annealed_bg.systems.molecular.system import MolecularSystem
from annealed_bg.utils.dataloading import convert_to_IC, load_trajectory
from annealed_bg.utils.mpl import setup_matplotlib_defaults
from annealed_bg.utils.tica import process_tica_in_batches_new, to_tics_original

##### Script to plot ground truth 1D marginals, 2D marginals, and TICAs #####


def run() -> None:

    setup_matplotlib_defaults()

    ####################

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("-o", "--overwrites", nargs="*", default=[])

    parser.add_argument("--trajs", type=str, nargs="+", required=True)

    parser.add_argument("-f", "--free_energy", action="store_true", default=False)

    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to load from each trajectory",
    )

    args = parser.parse_args()

    assert len(args.trajs) == 1 or len(args.trajs) == 2, "Only one or two trajs allowed"

    with hydra.initialize(config_path="../configs"):
        cfg = hydra.compose(config_name=args.config, overrides=args.overwrites)
        cfg_dict = omegaconf.OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=True
        )
        cfg: Config = Config(**cfg_dict)

        _, _, IC_trafo, system = create_generator(
            cfg=cfg,
        )

        datasets_IC = []
        datasets_cart = []

        for traj in args.trajs:
            print("Loading trajectory:", traj)
            dataset = load_trajectory(
                traj, data_type="openmm", max_samples=args.max_samples
            )
            datasets_cart.append(dataset)
            print("Done.")

            print("Converting to IC...")
            dataset_IC = convert_to_IC(dataset, IC_trafo=IC_trafo)
            datasets_IC.append(dataset_IC)
            print("Done.")

        for i, tag in enumerate(system.IC_shape_info.names()):
            plot_IC_marginals(
                flow_data=datasets_IC[1][i] if len(args.trajs) == 2 else None,
                ground_truth_data=datasets_IC[0][i],
                tag=tag,
                current_i=0,
                data_range=[0.0, 1.0],
                plot_as_free_energy=args.free_energy,
                marginals_2D=(
                    cfg.system.marginals_2D[tag]
                    if tag in cfg.system.marginals_2D
                    else None
                ),
                marginals_2D_vmax=cfg.system.marginals_2D_vmax,
                output_dir="./",
                dpi_marginals=300,
                dpi_2D_marginal=300,
                do_calculate_2D_marginal_kld=False,
                report_wandb=False,
            )

        if (
            isinstance(system, MolecularSystem)
            and cfg.system.system_specifics.tica_path_and_selection is not None
        ):  # Original implementation
            if isinstance(cfg.system.system_specifics.tica_path_and_selection[1], str):
                ticas_0 = to_tics_original(
                    datasets_cart[0],
                    system.openmm_system.mdtraj_topology,
                    cfg.system.system_specifics.tica_path_and_selection[0],
                    selection=cfg.system.system_specifics.tica_path_and_selection[1],
                    eigs_kept=2,
                )
                if len(args.trajs) == 2:
                    ticas_1 = to_tics_original(
                        datasets_cart[1],
                        system.openmm_system.mdtraj_topology,
                        cfg.system.system_specifics.tica_path_and_selection[0],
                        selection=cfg.system.system_specifics.tica_path_and_selection[
                            1
                        ],
                        eigs_kept=2,
                    )
            else:  # Use new implementation from timewarp codebase
                with open(
                    cfg.system.system_specifics.tica_path_and_selection[0], "rb"
                ) as f:
                    tica_model = pickle.load(f)

                start_time_tica = time.time()

                ticas_0 = process_tica_in_batches_new(
                    datasets_cart[0], system.openmm_system.mdtraj_topology, tica_model
                )
                if len(args.trajs) == 2:
                    ticas_1 = process_tica_in_batches_new(
                        datasets_cart[1],
                        system.openmm_system.mdtraj_topology,
                        tica_model,
                    )

                end_time_tica = time.time()
                print(
                    f"TICA transformation took {end_time_tica - start_time_tica:.2f} seconds"
                )

            plot_tica(
                ticas_1 if len(args.trajs) == 2 else None,
                ticas_0,
                flow_data_weights=None,
                dpi=300,
                report_wandb=False,
                output_dir="./",
                vmax=cfg.system.system_specifics.tica_vmax,
            )


if __name__ == "__main__":
    run()

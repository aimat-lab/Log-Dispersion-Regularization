import gc
import pickle
import traceback
from time import time
from typing import List, Tuple

import torch
import wandb
from bgflow import BoltzmannGenerator
from bgflow.nn.flow.sequential import SequentialFlow

from annealed_bg.config.system import SystemConfig
from annealed_bg.evaluation.evaluate_extra import evaluate_extra
from annealed_bg.evaluation.metrics import (
    calculate_2D_grid_metrics,
    calculate_reverse_ESS,
)
from annealed_bg.evaluation.plot import plot_tica
from annealed_bg.evaluation.utils import get_resampled_indices_categorical
from annealed_bg.systems.base import System
from annealed_bg.systems.molecular.system import MolecularSystem, com_energy_adjustment
from annealed_bg.utils.tica import (
    process_tica_in_batches_new,
    process_tica_in_batches_original,
)

from .wasserstein import wasserstein_point_clouds


def evaluate_sampling(
    generator: BoltzmannGenerator,
    IC_trafo: SequentialFlow,
    n_samples: int,
    test_datasets_IC: dict,
    test_datasets_cart: dict,
    eval_sampling_T_pairs: list[Tuple[float | None, float | None]],
    main_temp: float,
    current_i: int,
    system: System,
    system_cfg: SystemConfig,
    report_wandb: bool = True,
    output_dir: str | None = None,
    do_calculate_2D_marginal_kld: bool = True,
    do_calculate_ESS: bool = True,
    ESS_report_additional: List[tuple[float, bool]] | None = None,
    is_big_eval: bool = False,
):
    """Evaluate the sampling of a generator: Generate plots (1D marginals + 2D marginals + TICA) and calculate reverse ESS + 2Dmarginal KLD.

    Args:
        generator: The generator to evaluate.
        IC_trafo: IC trafo.
        n_samples: The number of samples to use for evaluation per temperature.
        test_datasets_IC: The test datasets (IC space).
        test_datasets_cart: The test datasets (cartesian space).
        eval_sampling_T_pairs: The temperatures to evaluate at. Same structure as in config.py:
            List of (temperature to sample at (None means boundary temperature), temperature to reweight to (None means no reweighting)).
        main_temp: The boundary temperature.
        current_i: The current iteration in the training loop.
        system: The system object.
        system_cfg: The system config object.
        report_wandb: Whether to report to W&B. If False, we print the metrics to the stdout.
        output_dir: The output directory. If None, no output is saved to disk.
        do_calculate_2D_marginal_kld: Whether to calculate the 2D marginal KLD.
        do_calculate_ESS: Whether to calculate the reverse ESS.
        ESS_report_additional: Additional ESS values to report, using notation (clipping_fraction, discard_instead_of_clipping).
        is_big_eval: Whether this is a big evaluation. If true, we also plot 1D marginals for the molecular systems.
    """

    reweighting_Ts_per_sampling_T = {}  # {T_sample: [ ... ]}
    for sampling_T, reweighting_T in eval_sampling_T_pairs:
        if sampling_T not in reweighting_Ts_per_sampling_T:
            reweighting_Ts_per_sampling_T[sampling_T] = []
        reweighting_Ts_per_sampling_T[sampling_T].append(reweighting_T)

    for sampling_T in reweighting_Ts_per_sampling_T:
        start = time()
        print(
            "Starting sampling evaluation at T =",
            sampling_T,
            "using",
            n_samples,
            "samples",
            "reweighting to temperatures",
            reweighting_Ts_per_sampling_T[sampling_T],
        )

        eval_batch_size = int(2**12)

        flow_samples_ICs = []
        for i in range(len(test_datasets_IC[main_temp])):
            flow_samples_ICs.append(
                torch.empty((n_samples, test_datasets_IC[main_temp][i].shape[1]))
            )
        flow_samples_cart = torch.empty(
            (n_samples, test_datasets_cart[main_temp].shape[1])
        )
        log_weights_per_reweighting_T = {
            T: torch.empty((n_samples, 1))
            for T in reweighting_Ts_per_sampling_T[sampling_T]
        }

        # Target log probs (without COM density adjustment) for flow samples
        target_log_prob_T_unadjusted = {
            T: torch.empty((n_samples, 1))
            for T in reweighting_Ts_per_sampling_T[sampling_T]
            if T is not None
        }
        # Flow log probs for flow samples
        flow_log_probs = torch.empty((n_samples, 1))

        with torch.no_grad():
            for i in range(0, n_samples, eval_batch_size):
                n_samples_batch = min(eval_batch_size, n_samples - i)

                samples = None
                log_qs = None
                for _ in range(10):
                    try:
                        if sampling_T is None:
                            context = None
                        else:
                            context = (
                                torch.ones(n_samples_batch, 1, device="cuda")
                                * sampling_T
                            )

                        samples, bg_energies = generator.sample(
                            n_samples_batch, with_energy=True, context=context
                        )
                        log_qs = -bg_energies

                        if torch.any(~torch.isfinite(samples)) or torch.any(
                            ~torch.isfinite(log_qs)
                        ):
                            samples = None
                            log_qs = None
                            raise ValueError(
                                "Non-finite values in generator samples or log_qs."
                            )

                        break
                    except Exception as e:
                        print(
                            f"Exception caught in sample generation while evaluating flow:"
                        )
                        # Print the full stacktrace:
                        print(traceback.format_exc())
                        print("Trying again...")

                if samples is None:
                    print(
                        "Failed to generate samples 10 times. Cancelling sampling evaluation."
                    )
                    return

                samples_IC = IC_trafo.forward(samples, inverse=True)
                samples_IC = [s.cpu() for s in samples_IC[:-1]]  # exclude log_det

                samples_cpu = samples.cpu()

                flow_samples_cart[i : i + n_samples_batch] = samples_cpu
                for j in range(len(flow_samples_ICs)):
                    flow_samples_ICs[j][i : i + n_samples_batch] = samples_IC[j]

                del samples_cpu, samples_IC

                flow_log_probs[i : i + n_samples_batch] = log_qs.cpu()

                for reweighting_T in reweighting_Ts_per_sampling_T[sampling_T]:
                    if reweighting_T is None:
                        log_weights_per_reweighting_T[reweighting_T][
                            i : i + n_samples_batch
                        ] = torch.zeros(n_samples_batch, 1)
                    else:
                        if isinstance(system, MolecularSystem):
                            system.enable_augmented_target_density()
                        energies_reweighting_T = system.energy(
                            samples,
                            temperature=(
                                reweighting_T
                                if reweighting_T is not None
                                else main_temp
                            ),
                        )
                        log_weights_per_reweighting_T[reweighting_T][
                            i : i + n_samples_batch
                        ] = (-log_qs - energies_reweighting_T).cpu()
                        target_log_prob_T_unadjusted[reweighting_T][
                            i : i + n_samples_batch
                        ] = -energies_reweighting_T.cpu()
                        if (
                            isinstance(system, MolecularSystem)
                            and system._COM_augmentation
                        ):
                            # target_log_prob_T_unadjusted is only used for energy histograms and extra evaluations, where we want the unadjusted target log probs.
                            # => Undo the adjustment here.
                            # For calculation of the importance weights (above), we want to keep the COM adjustment.
                            target_log_prob_T_unadjusted[reweighting_T][
                                i : i + n_samples_batch
                            ] = target_log_prob_T_unadjusted[reweighting_T][
                                i : i + n_samples_batch
                            ] + (
                                com_energy_adjustment(
                                    samples,
                                    sigma=(
                                        system.sigma_COM_augmentation
                                        if not system._COM_augmentation_target_adjustment_use_flow_sigma
                                        else None
                                    ),
                                    use_chi3=system._COM_augmentation_use_chi3,
                                )
                                .view(-1, 1)
                                .cpu()
                            )

                del samples
                if i % 500000 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()

        ##### Generate all plots for this sampling temperature #####

        for reweighting_T in reweighting_Ts_per_sampling_T[sampling_T]:
            ground_truth_T = reweighting_T if reweighting_T is not None else sampling_T
            if sampling_T is None and reweighting_T is None:
                ground_truth_T = main_temp

            log_weights = log_weights_per_reweighting_T[reweighting_T]
            assert log_weights.shape[0] == n_samples
            assert log_weights.shape[1] == 1
            log_weights = log_weights.view(-1)

            if do_calculate_ESS and reweighting_T is not None:
                print(f"Calculate reverse ESS using {log_weights.shape[0]} samples")

                # Calculate the main ESS:
                ESS = calculate_reverse_ESS(
                    log_weights=log_weights,
                    clipping_fraction=system_cfg.eval_IS_clipping_fraction,
                    discard_instead_of_clipping=system_cfg.ESS_discard_instead_of_clipping,
                )
                if report_wandb:
                    wandb.log(
                        {
                            (
                                f"ESS_"
                                + (
                                    f"{float(sampling_T)}K"
                                    if sampling_T is not None
                                    else "None"
                                )
                                + f"_{float(reweighting_T)}K"
                            ): ESS,
                        },
                        step=current_i,
                    )
                else:
                    print(
                        f"ESS_"
                        + (
                            f"{float(sampling_T)}K"
                            if sampling_T is not None
                            else "None"
                        )
                        + f"_{float(reweighting_T)}K"
                        + ":",
                        ESS,
                    )

                if ESS_report_additional is not None:
                    for (
                        clipping_fraction,
                        discard_instead_of_clipping,
                    ) in ESS_report_additional:
                        ESS_additional = calculate_reverse_ESS(
                            log_weights=log_weights,
                            clipping_fraction=clipping_fraction,
                            discard_instead_of_clipping=discard_instead_of_clipping,
                        )
                        key = (
                            f"ESS_"
                            + (
                                f"{float(sampling_T)}K"
                                if sampling_T is not None
                                else "None"
                            )
                            + f"_{float(reweighting_T)}K"
                            + f"_{'clip' if not discard_instead_of_clipping else 'discard'}_{clipping_fraction}"
                        )
                        if report_wandb:
                            wandb.log({key: ESS_additional}, step=current_i)
                        else:
                            print(key + ":", ESS_additional)

            # Apply clipping to weights for all downstream plots and metrics on marginals + TICAs:
            if system_cfg.eval_IS_clipping_fraction is not None:
                k = int(log_weights.shape[0] * system_cfg.eval_IS_clipping_fraction)
                if k < 2:
                    print("Warning: k < 2, no weight clipping is performed.")
                else:
                    clip_value = torch.min(torch.topk(log_weights, k).values)
                    log_weights[log_weights > clip_value] = clip_value

            log_weights = log_weights - torch.max(log_weights)
            weights = torch.exp(log_weights)

            # Get the ground truth data:
            ground_truth_ICs = test_datasets_IC[ground_truth_T]
            downsampled_ground_truth_ICs = []
            for i in range(len(ground_truth_ICs)):
                downsampled_ground_truth_ICs.append(ground_truth_ICs[i][:n_samples])

            print(
                "Using",
                downsampled_ground_truth_ICs[0].shape[0],
                "of",
                test_datasets_IC[ground_truth_T][0].shape[0],
                "ground truth samples for evaluation at T =",
                f"{ground_truth_T}K",
                (
                    (f", reweighting to T = {reweighting_T}K")
                    if reweighting_T is not None
                    else ""
                ),
            )

            reweighting_temps_tag = (
                f"{float(sampling_T)}K" if sampling_T is not None else "None"
            ) + (f"_{float(reweighting_T)}K" if reweighting_T is not None else "")

            ##### Plot 1D marginals and 2D marginals #####
            for plot_as_free_energy in (
                [False, True] if isinstance(system, MolecularSystem) else [False]
            ):
                for flow_data, ground_truth_data, tag, current_marginals_2D in zip(
                    flow_samples_ICs,
                    downsampled_ground_truth_ICs,
                    [
                        reweighting_temps_tag + "_" + channel_name
                        for channel_name in system.IC_shape_info.names()
                    ],
                    [
                        (
                            system_cfg.marginals_2D[channel_name]
                            if channel_name in system_cfg.marginals_2D
                            else None
                        )
                        for channel_name in system.IC_shape_info.names()
                    ],
                ):
                    system.plot_IC_marginals(
                        flow_data=flow_data,
                        ground_truth_data=ground_truth_data,
                        tag=tag if not plot_as_free_energy else f"{tag}_F",
                        current_i=current_i,
                        flow_data_weights=(
                            weights if reweighting_T is not None else None
                        ),
                        plot_as_free_energy=plot_as_free_energy,
                        marginals_2D=(
                            current_marginals_2D if plot_as_free_energy else None
                        ),  # Only plot 2D marginals once as free energies.
                        marginals_2D_vmax=system_cfg.marginals_2D_vmax,
                        report_wandb=report_wandb,
                        output_dir=output_dir,
                        do_calculate_2D_marginal_kld=do_calculate_2D_marginal_kld,
                        is_big_eval=is_big_eval,
                    )

            ##### Perform extra evaluations #####
            if (
                reweighting_T is not None and is_big_eval
            ):  # Only perform extra eval for big evals
                gt_samples: torch.Tensor = test_datasets_cart[reweighting_T]
                gt_target_log_prob = system.gt_target_log_probs[reweighting_T].view(
                    -1
                )  # Target log probs of ground truth samples
                target_log_probs_unadjusted = target_log_prob_T_unadjusted[
                    reweighting_T
                ].view(
                    -1
                )  # Target log probs of flow samples

                with torch.no_grad():
                    evaluate_extra(
                        system=system,
                        model_samples=flow_samples_cart,
                        model_log_probs=flow_log_probs.view(-1),
                        weights=weights,
                        target_log_probs=target_log_probs_unadjusted,
                        gt_samples=gt_samples[:n_samples],
                        gt_target_log_prob=gt_target_log_prob[:n_samples],
                        current_i=current_i,
                        report_wandb=report_wandb,
                        output_dir=output_dir,
                        elbo_clipping_fraction=system_cfg.eval_IS_clipping_fraction,
                        prefix=f"extra_{sampling_T}_{reweighting_T}",
                    )

            ##### Plot TICA #####
            if (
                isinstance(system, MolecularSystem)
                and system_cfg.system_specifics.tica_path_and_selection is not None
            ):
                ground_truth_cart = test_datasets_cart[ground_truth_T][:n_samples]

                if isinstance(
                    system_cfg.system_specifics.tica_path_and_selection[1], str
                ):  # Original implementation
                    ticas_ground_truth = process_tica_in_batches_original(
                        ground_truth_cart,
                        system.openmm_system.mdtraj_topology,
                        system_cfg.system_specifics.tica_path_and_selection[0],
                        selection=system_cfg.system_specifics.tica_path_and_selection[
                            1
                        ],
                        eigs_kept=2,
                    )
                    ticas_flow = process_tica_in_batches_original(
                        flow_samples_cart,
                        system.openmm_system.mdtraj_topology,
                        system_cfg.system_specifics.tica_path_and_selection[0],
                        selection=system_cfg.system_specifics.tica_path_and_selection[
                            1
                        ],
                        eigs_kept=2,
                    )
                else:  # Use new implementation from timewarp codebase
                    with open(
                        system_cfg.system_specifics.tica_path_and_selection[0], "rb"
                    ) as f:
                        tica_model = pickle.load(f)

                    ticas_ground_truth = process_tica_in_batches_new(
                        ground_truth_cart,
                        system.openmm_system.mdtraj_topology,
                        tica_model,
                    )
                    ticas_flow = process_tica_in_batches_new(
                        flow_samples_cart,
                        system.openmm_system.mdtraj_topology,
                        tica_model,
                    )

                n_tica_wasserstein_samples = 10000  # Due to performance reasons
                if reweighting_T is not None:
                    # Resample TICA flow samples according to weights
                    indices = get_resampled_indices_categorical(
                        weights, n_tica_wasserstein_samples
                    )
                    ticas_flow_wasserstein = ticas_flow[indices]
                else:
                    ticas_flow_wasserstein = ticas_flow[:n_tica_wasserstein_samples]

                W1, W2 = wasserstein_point_clouds(
                    ticas_flow_wasserstein,
                    ticas_ground_truth[:n_tica_wasserstein_samples],
                    weights1=None,
                )

                # Calculate TICA forward KLD and TV on grid using all samples
                tica_kld, tica_tv = calculate_2D_grid_metrics(
                    flow_data=ticas_flow,
                    ground_truth_data=ticas_ground_truth,
                    flow_data_weights=(weights if reweighting_T is not None else None),
                )

                tica_W_key = f"tica_{sampling_T}{'K' if sampling_T is not None else ''}"
                if reweighting_T is not None:
                    tica_W_key += f"_{reweighting_T}K"
                if report_wandb:
                    tica_W = {
                        f"{tica_W_key}_W1": W1,
                        f"{tica_W_key}_W2": W2,
                        f"{tica_W_key}_KLD": tica_kld,
                        f"{tica_W_key}_TV": tica_tv,
                    }
                    wandb.log(tica_W, step=current_i)
                else:
                    print(f"{tica_W_key}_W1:", W1)
                    print(f"{tica_W_key}_W2:", W2)
                    print(f"{tica_W_key}_KLD:", tica_kld)
                    print(f"{tica_W_key}_TV:", tica_tv)

                plot_tica(
                    ticas_flow=ticas_flow,
                    ticas_ground_truth=ticas_ground_truth,
                    flow_data_weights=weights,
                    tag=(f"{float(sampling_T)}K" if sampling_T is not None else "None")
                    + (
                        f"_{float(reweighting_T)}K" if reweighting_T is not None else ""
                    ),
                    current_i=current_i,
                    dpi=100,
                    report_wandb=report_wandb,
                    output_dir=output_dir,
                    vmax=system_cfg.system_specifics.tica_vmax,
                )

            del log_weights, weights
        del (flow_samples_cart,)

        for i in reversed(range(len(flow_samples_ICs))):
            del flow_samples_ICs[i]

        print(
            "Evaluation at T =",
            sampling_T,
            "took",
            time() - start,
            "s",
        )

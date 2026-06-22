import os
import time
import traceback
import warnings
from copy import deepcopy
from typing import List

import hydra
import numpy as np
import torch
import wandb
from auto_slurm.helpers import start_run, write_resume_file
from omegaconf import DictConfig

from annealed_bg.evaluation.core import run_evaluation
from annealed_bg.generator.create_generator import create_generator
from annealed_bg.systems.base import OnlineSamplingSystem
from annealed_bg.training_modes.factory import create_training_mode
from annealed_bg.utils.build_config import build_config
from annealed_bg.utils.checkpointing import load_checkpoint, save_checkpoint
from annealed_bg.utils.dataloading import (
    FastTensorDataLoader,
    convert_to_IC,
    load_trajectory,
)
from annealed_bg.utils.general import build_resume_python_command, set_precision
from annealed_bg.utils.mpl import setup_matplotlib_defaults
from annealed_bg.utils.newline_tqdm import NewlineTqdm as tqdm
from annealed_bg.utils.permutations import apply_permutation
from annealed_bg.utils.wandb import (
    add_experiment_to_sync_list,
    initialize_wandb,
    mark_experiment_as_finished_in_sync_list,
)


@hydra.main(version_base=None, config_path="configs", config_name="reverse_kl.yaml")
def run(cfg_dict: DictConfig) -> None:

    setup_matplotlib_defaults()

    cfg, cfg_dict = build_config(cfg_dict=cfg_dict)

    if cfg.general.suppress_user_warnings:
        warnings.filterwarnings("ignore", category=UserWarning)

    set_precision(cfg.general.precision)

    if cfg.experiment.resume_after_in_h is not None:
        experiment_timer = start_run(
            time_limit=cfg.experiment.resume_after_in_h,
        )
    else:
        experiment_timer = None

    initialize_wandb(
        cfg.experiment,
        cfg_dict=(
            cfg_dict
            if not (
                cfg.experiment.only_run_eval
                and cfg.experiment.resume_wandb_id is not None
            )
            else None
        ),
    )

    if cfg.experiment.wandb_offline:
        to_be_synced_file = add_experiment_to_sync_list()
    else:
        to_be_synced_file = None

    try:
        ##### Load training data #####

        train_data_needed = cfg.training.standardize_input or (
            cfg.training.training_mode.mode_name
            in ["forward_kld", "forward_kld_path", "energy_supervision"]
        )
        if train_data_needed:
            train_data = load_trajectory(
                cfg.system.train_data[str(float(cfg.main_temp))],
                data_type=cfg.system.system_specifics.data_type,
            )
            if cfg.training.train_dataset_max_samples is not None:
                assert (
                    cfg.training.train_dataset_max_samples <= train_data.shape[0]
                ), "train_dataset_max_samples is larger than the dataset size!"  # Note: In principle this could be fine, but we better throw an error to avoid unexpected behavior
                train_data = train_data[: cfg.training.train_dataset_max_samples]
        else:
            train_data = None

        if cfg.training.standardize_input:
            # Calculate standardizer based on training data:
            standardizer_std = (
                (
                    train_data.view(train_data.shape[0], -1, 3)
                    - train_data.view(train_data.shape[0], -1, 3).mean(
                        dim=1, keepdim=True
                    )
                )
                .std()
                .item()
            )
        else:
            standardizer_std = None

        ##### Create model (generator) #####

        generator, generator_IC, IC_trafo, system = create_generator(
            cfg=cfg,
            standardizer_std=standardizer_std,
        )

        if cfg.training.checkpoint_path == "default":
            if cfg.system.default_checkpoint_paths is None:
                raise ValueError(
                    "training.checkpoint_path is set to 'default', but this system "
                    "does not define default_checkpoint_paths. Provide an explicit "
                    "checkpoint path or set training.checkpoint_path=null."
                )
            checkpoint_path = cfg.system.default_checkpoint_paths[
                str(float(cfg.main_temp))
            ]
        else:
            checkpoint_path = cfg.training.checkpoint_path
        if checkpoint_path is not None:
            generator.load_state_dict(torch.load(checkpoint_path)["model"])

        ##### Create optimizer and lr schedulers #####

        if cfg.training.optimizer == "adam":
            optimizer_type = torch.optim.Adam
        elif cfg.training.optimizer == "adamw":
            optimizer_type = torch.optim.AdamW
        else:
            raise ValueError(
                f"Unknown optimizer {cfg.training.optimizer}, only 'adam' and 'adamw' are supported."
            )
        optimizer = optimizer_type(
            generator.parameters(),
            lr=cfg.training.lr,
            weight_decay=(
                cfg.training.weight_decay
                if cfg.training.weight_decay is not None
                else 0
            ),
            betas=cfg.training.betas,
        )

        if cfg.training.lr_scheduler is not None:
            lr_scheduler = cfg.training.lr_scheduler.create_scheduler(optimizer)
        else:
            lr_scheduler = None

        if cfg.training.warmup_iters is not None:
            warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda s: min(1.0, s / cfg.training.warmup_iters)
            )
        else:
            warmup_scheduler = None

        ##### Store initial generator and optimizer state #####

        # This is needed later, since the reweighting training mode with sequence temp-sampling allows resetting the
        # generator (and optimizer) to its initial state at the beginning of a sequence step.
        generator_initial_state = {
            k: v.cpu() for k, v in generator.state_dict().items()
        }
        generator_initial_state = deepcopy(generator_initial_state)
        optimizer_initial_state = {k: v for k, v in optimizer.state_dict().items()}
        optimizer_initial_state = deepcopy(optimizer_initial_state)

        ##### Create training mode object #####

        def reinit_fn():
            generator.load_state_dict(generator_initial_state)
            optimizer.load_state_dict(optimizer_initial_state)

        training_mode = create_training_mode(
            training_mode_config=cfg.training.training_mode,
            generator=generator,
            generator_IC=generator_IC,
            IC_trafo=IC_trafo,
            system=system,
            system_cfg=cfg.system,
            batch_size=cfg.training.batch_size,
            reinit_fn=reinit_fn,
            optimizer=optimizer,
            main_temp=cfg.main_temp,
            max_iter=cfg.training.max_iter,
        )

        ##### Convert test datasets to IC space #####
        eval_sampling_T_pairs = (
            training_mode.eval_sampling_T_pairs
            if cfg.evaluation.overwrite_eval_sampling_T_pairs is None
            else cfg.evaluation.overwrite_eval_sampling_T_pairs
        )
        eval_sampling_T_pairs = [tuple(item) for item in eval_sampling_T_pairs]
        eval_sampling_T_pairs = list(set(eval_sampling_T_pairs))  # Only unique tuples

        test_data_needed = [cfg.main_temp]
        for item in eval_sampling_T_pairs:
            if item[1] is not None:
                test_data_needed.append(item[1])
            elif item[0] is not None:
                test_data_needed.append(item[0])
            else:
                # If they are both None, we compare with main_temp:
                test_data_needed.append(cfg.main_temp)
        test_data_needed = list(set(test_data_needed))

        test_datasets_cart = {}
        test_datasets_IC = {}
        for T in test_data_needed:
            if cfg.evaluation.try_sample_online and isinstance(
                system, OnlineSamplingSystem
            ):
                # It does not make sense to generate offline datasets for some toy targets
                # like GMMs for all dimensions, number of components, etc of interest.
                # For many toy targets (like GMMs) samples can easily be generated online.
                print(f"Sample test dataset for temperature {float(T)} online")
                test_set_size = cfg.evaluation.big_eval_samples
                test_set_T = system.generate_online_dataset(T, test_set_size)
            else:
                test_set_T = None

            # Only load offline dataset if no online dataset can be generated
            if test_set_T is None:
                path = cfg.system.test_data[str(float(T))]
                test_set_T = load_trajectory(
                    path, data_type=cfg.system.system_specifics.data_type
                )
            test_datasets_cart[T] = test_set_T

        if not cfg.evaluation.apply_cart_permutation_to_ground_truth_datasets:
            for T in test_datasets_cart.keys():
                test_datasets_IC[T] = convert_to_IC(
                    test_datasets_cart[T], IC_trafo=IC_trafo
                )
            # Otherwise, we first apply the permutation to the cartesian datasets and only then
            # convert to IC space - but we do this later.

        ##### Load additional validation data #####
        # Also store the validation data in the training mode, so that it can be (potentially) used there

        val_dataset_path = cfg.system.val_data.get(str(float(cfg.main_temp)), None)
        if val_dataset_path is not None:
            val_dataset = load_trajectory(
                val_dataset_path, data_type=cfg.system.system_specifics.data_type
            )
            if cfg.system.max_NO_val_samples is not None:
                val_dataset = val_dataset[: cfg.system.max_NO_val_samples]
            training_mode.store_validation_data(val_dataset)
        else:
            val_dataset = None

        ##### Create training data loader if necessary #####
        if training_mode.needs_samples:
            train_loader = FastTensorDataLoader(
                train_data,
                batch_size=cfg.training.batch_size,
                shuffle=True,
                drop_last=True,
            )
            train_iter = iter(train_loader)
            training_mode.store_samples_from_p(train_data)

        ##### If necessary, load checkpoint #####
        if cfg.experiment.resume_wandb_id is not None:
            starting_i, checkpoint_path = load_checkpoint(
                cfg=cfg.experiment,
                generator=generator,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                warmup_scheduler=warmup_scheduler,
            )
            if not cfg.experiment.only_run_eval:  # Otherwise we don't need this
                training_mode.load(dir_path=os.path.dirname(checkpoint_path))
        else:
            starting_i = 0
            checkpoint_path = None

        ##### If in "only_run_eval" mode, run evaluation and exit #####

        if cfg.experiment.only_run_eval:
            if cfg.experiment.eval_outdir is None:
                print("Writing eval to wandb step", wandb.run.step)

            run_evaluation(
                cfg=cfg,
                training_mode=training_mode,
                generator=generator,
                IC_trafo=IC_trafo,
                test_datasets_IC=test_datasets_IC,
                test_datasets_cart=test_datasets_cart,
                val_dataset=val_dataset,
                apply_cart_permutation_to_ground_truth_datasets=cfg.evaluation.apply_cart_permutation_to_ground_truth_datasets,
                eval_sampling_T_pairs=eval_sampling_T_pairs,
                n_samples=cfg.evaluation.big_eval_samples,  # Do a "big" evaluation
                system=system,
                eval_outdir=cfg.experiment.eval_outdir,
                current_i=(
                    wandb.run.step if cfg.experiment.eval_outdir is None else None
                ),
                do_evaluate_sampling=cfg.experiment.only_run_eval_include_sampling,
                do_evaluate_additional_sampling=cfg.experiment.only_run_eval_include_additional_sampling,
                do_evaluate_NLL=cfg.experiment.only_run_eval_include_NLL,
                do_evaluate_forward_ESS=cfg.experiment.only_run_eval_include_forward_ESS,
                is_initial_eval=False,
                is_big_eval=True,
            )

            try:
                if generator._target._bridge is not None:
                    generator._target._bridge.context_wrapper.terminate()
            except:
                pass

            return

        ##### Run initial evaluation to show the initial flow distribution #####
        if (
            cfg.experiment.resume_wandb_id is None
            and not cfg.evaluation.skip_initial_eval
        ):  # Only do this if we are not resuming
            run_evaluation(
                cfg=cfg,
                training_mode=training_mode,
                generator=generator,
                IC_trafo=IC_trafo,
                test_datasets_IC=test_datasets_IC,
                test_datasets_cart=test_datasets_cart,
                val_dataset=None,
                apply_cart_permutation_to_ground_truth_datasets=cfg.evaluation.apply_cart_permutation_to_ground_truth_datasets,
                eval_sampling_T_pairs=[
                    item for item in eval_sampling_T_pairs if item[1] is None
                ],  # Skip the evals where we would be reweighting
                n_samples=cfg.evaluation.eval_samples,  # For this initial eval, do a "small" evaluation
                system=system,
                eval_outdir=None,  # Log to wandb, not to disk
                current_i=0,
                do_evaluate_sampling=True,
                do_evaluate_additional_sampling=True,
                do_evaluate_NLL=False,  # Does not make much sense for a randomly initialized model
                do_evaluate_forward_ESS=False,  # Does not make much sense for a randomly initialized model
                is_initial_eval=True,
                is_big_eval=False,
            )

        ##########

        summed_metrics = {}
        counters = {}
        time_limit_reached = False
        training_times: List[float] = []

        exception_counter = 0
        NaN_inf_counter = 0

        for i in tqdm(
            range(
                starting_i,
                cfg.training.max_iter,
            ),
            mininterval=30.0,
        ):
            current_metrics = {}

            if (
                cfg.experiment.measure_wallclock_time
                and i >= cfg.experiment.wallclock_time_start_step
            ):
                # Measure training time for a specific number of steps
                wallclock_start_time = time.perf_counter()

            optimizer.zero_grad()

            if training_mode.needs_samples:
                try:
                    batch = next(train_iter)[0]
                except StopIteration:
                    train_iter = iter(train_loader)  # Also shuffles the data
                    batch = next(train_iter)[0]
                batch = batch.to("cuda")
            else:
                batch = None

            ##### Calculate loss #####

            # Check if we should compute separate gradient norms for loss components in this step
            compute_component_grad_norms = (
                (i + 1) % cfg.general.wandb_log_every == 0
                and cfg.training.log_component_grad_norms
            )

            try:
                loss_result = training_mode.calculate_loss(current_i=i, batch=batch)

                if len(loss_result) == 3:
                    loss, additional_metrics, loss_components = loss_result
                else:
                    loss, additional_metrics = loss_result
                    loss_components = {}

                exception_counter = 0  # reset exception counter
            except Exception as e:
                print("Exception caught in loss calculation in step", i)
                # Print the full stacktrace:
                print(traceback.format_exc())
                print("Skipping iteration.")

                exception_counter += 1
                if exception_counter >= 10:
                    print(f"{exception_counter} exceptions in a row -> stop training")
                    break
                continue

            ####################

            current_metrics["train_loss"] = loss.item()
            current_metrics.update(additional_metrics)

            ##### Compute gradient norms for individual loss components (only on logging steps) #####
            if compute_component_grad_norms and loss_components:
                params = [p for p in generator.parameters() if p.requires_grad]
                for component_name, component_loss in loss_components.items():
                    if component_loss.requires_grad:
                        component_grads = torch.autograd.grad(
                            component_loss,
                            params,
                            retain_graph=True,
                            allow_unused=True,
                        )
                        # Compute L2 norm of gradients
                        component_grad_norm = torch.norm(
                            torch.stack(
                                [
                                    torch.norm(g.detach(), 2.0).to("cuda")
                                    for g in component_grads
                                    if g is not None
                                ]
                            ),
                            2.0,
                        )
                        current_metrics[f"grad_norm_{component_name}"] = (
                            component_grad_norm.item()
                        )

            loss.backward()

            ##### Gradient clipping #####
            if cfg.training.max_grad_norm is not None:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    generator.parameters(), cfg.training.max_grad_norm
                )
                current_metrics["grad_norm"] = grad_norm.item()
            else:
                # Only for logging:
                grads = [p.grad for p in generator.parameters() if p.grad is not None]
                grad_norm = torch.norm(
                    torch.stack(
                        [torch.norm(g.detach(), 2.0).to("cuda") for g in grads]
                    ),
                    2.0,
                )
                current_metrics["grad_norm"] = grad_norm.item()

            ####################

            # Only apply the update if there are no NaNs or INFs in the gradients / loss:
            if (
                not all(
                    torch.all(torch.isfinite(p.grad))
                    for p in generator.parameters()
                    if p.grad is not None
                )
            ) or (not torch.all(torch.isfinite(loss))):
                print(
                    "Found NaN or INF in gradient or loss, skipping optimization step."
                )
                NaN_inf_counter += 1
                if NaN_inf_counter >= 500:
                    print(
                        f"{NaN_inf_counter} NaN/INF occurrences in a row -> stop training"
                    )
                    break
            else:
                optimizer.step()
                NaN_inf_counter = 0  # reset

            if lr_scheduler is not None:
                lr_scheduler.step()

            if warmup_scheduler is not None and i <= cfg.training.warmup_iters:
                warmup_scheduler.step()

            if (
                cfg.experiment.measure_wallclock_time
                and i >= cfg.experiment.wallclock_time_start_step
            ):
                # Measure training time for a specific number of steps
                wallclock_end_time = time.perf_counter()
                training_update_time = wallclock_end_time - wallclock_start_time
                training_times.append(training_update_time)

                end_step = (
                    cfg.experiment.wallclock_time_start_step
                    + cfg.experiment.wallclock_time_num_steps
                )
                if i + 1 >= end_step:
                    # End measuring time -> break training loop
                    break

            for key, value in current_metrics.items():
                if key not in summed_metrics:
                    summed_metrics[key] = 0
                summed_metrics[key] += value
                if key not in counters:
                    counters[key] = 0
                counters[key] += 1

            ##### Wandb log step #####
            if (i + 1) % cfg.general.wandb_log_every == 0:
                wandb.log(
                    {
                        "lr": optimizer.param_groups[0]["lr"],
                        "energy_calls_counter": training_mode.energy_calls_counter,
                    },
                    step=i,
                )

                if training_mode.state_to_log != {}:
                    wandb.log(
                        training_mode.state_to_log,
                        step=i,
                    )

                for key, value in summed_metrics.items():
                    summed_metrics[key] = value / counters[key]
                wandb.log(summed_metrics, step=i)

                summed_metrics = {}
                counters = {}

            ##### Write checkpoint #####

            time_limit_reached = (
                experiment_timer is not None and experiment_timer.time_limit_reached()
            )

            if (
                (i + 1) % cfg.checkpointing.write_checkpoint_every == 0
                or ((i + 1) == cfg.training.max_iter)
                or time_limit_reached
            ):
                save_dir = save_checkpoint(
                    current_i=i,
                    generator=generator,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    warmup_scheduler=warmup_scheduler,
                )
                training_mode.save(dir_path=save_dir)

            ##### Run evaluation #####

            if cfg.evaluation.apply_cart_permutation_to_ground_truth_datasets:
                # Determine the best permutation of hydrogens in CH_X groups and apply it to the test datasets:

                if (i == starting_i) or (
                    (not training_mode.only_determine_permutation_once)
                    and (
                        (i + 1) % cfg.evaluation.eval_every == 0
                        or (i + 1) % cfg.evaluation.big_eval_every == 0
                        or (i + 1) % cfg.evaluation.NLL_every == 0
                    )
                ):
                    apply_permutation(
                        test_datasets_IC=test_datasets_IC,
                        test_datasets_cart=test_datasets_cart,
                        generator=generator,
                        IC_trafo=IC_trafo,
                        system=system,
                        main_temp=cfg.main_temp,
                    )

            if (
                (i + 1) % cfg.evaluation.eval_every == 0
                or (i + 1) % cfg.evaluation.big_eval_every == 0
                or (i + 1) % cfg.evaluation.NLL_every == 0
                or (i + 1) % cfg.evaluation.additional_sampling_eval_every == 0
            ):
                try:
                    run_evaluation(
                        cfg=cfg,
                        training_mode=training_mode,
                        generator=generator,
                        IC_trafo=IC_trafo,
                        test_datasets_IC=test_datasets_IC,
                        test_datasets_cart=test_datasets_cart,
                        val_dataset=val_dataset,
                        apply_cart_permutation_to_ground_truth_datasets=False,  # Already applied above, so we can skip it here
                        eval_sampling_T_pairs=eval_sampling_T_pairs,
                        n_samples=(
                            cfg.evaluation.big_eval_samples
                            if (i + 1) % cfg.evaluation.big_eval_every == 0
                            else cfg.evaluation.eval_samples
                        ),
                        system=system,
                        eval_outdir=None,  # Log to wandb
                        current_i=i,
                        do_evaluate_sampling=(i + 1) % cfg.evaluation.eval_every == 0
                        or (i + 1) % cfg.evaluation.big_eval_every == 0,
                        do_evaluate_additional_sampling=(i + 1)
                        % cfg.evaluation.additional_sampling_eval_every
                        == 0
                        or (i + 1) % cfg.evaluation.big_eval_every == 0,
                        do_evaluate_NLL=(i + 1) % cfg.evaluation.NLL_every == 0,
                        do_evaluate_forward_ESS=(i + 1) % cfg.evaluation.big_eval_every
                        == 0,  # Only calculate forward ESS for big evals
                        is_initial_eval=False,
                        is_big_eval=((i + 1) % cfg.evaluation.big_eval_every == 0),
                    )
                except Exception as e:
                    print("Exception caught in evaluation in step", i)
                    # Print the full stacktrace:
                    print(traceback.format_exc())
                    print("Skipping evaluation step.")

            if time_limit_reached:
                print(
                    f"Reached {cfg.experiment.resume_after_in_h} hours. Stopping training, to be resumed in the next job."
                )
                break

        ####### Write resume file to pick up remaining work #######

        if time_limit_reached and i < cfg.training.max_iter - 1:  # Work not done
            assert (
                not cfg.experiment.measure_wallclock_time
            ), "Measuring wall-clock time doesn't support resuming"

            command = build_resume_python_command(
                is_offline=cfg.experiment.wandb_offline
            )
            write_resume_file(command)

            print(
                "Wrote resume file to be picked up by next job at iteration",
                i + 1,
            )

        ##### Time measurement finished -> Compute statistics #####

        if cfg.experiment.measure_wallclock_time:
            assert len(training_times) > 0
            assert len(training_times) == cfg.experiment.wallclock_time_num_steps

            # Compute average training time:
            # standard deviation makes no sense here since annealing steps
            # artificially increase the standard deviation of training times
            # per step. To get a reliable estimate on the standard deviation
            # of the total training time, multiple runs have to be performed.
            training_times_np = np.array(training_times, dtype=np.float64)
            step_time_mean: float = training_times_np.mean()
            max_iter = cfg.training.max_iter

            total_training_time_mean = step_time_mean * max_iter

            print(f"Per-step time: {step_time_mean:.4e} s")
            print(f"Total training time: {total_training_time_mean/3600:.4f} h")
        ###########################################################

    finally:
        try:
            wandb.finish()

            if generator._target._bridge is not None:
                generator._target._bridge.context_wrapper.terminate()

            if cfg.experiment.wandb_offline:
                mark_experiment_as_finished_in_sync_list(to_be_synced_file)

        except:
            pass


if __name__ == "__main__":
    run()

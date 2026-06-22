import warnings
from typing import Callable, List

import numpy as np
import torch
from bgflow import BoltzmannGenerator

from annealed_bg.evaluation.metrics import calculate_forward_ESS


def get_resampled_indices_categorical(
    weights: torch.Tensor, IS_resample_to: int
) -> torch.Tensor:
    # Switch to numpy to avoid 2^24 elements limit of torch.multinomial:
    weights_np = np.float64(weights.view(-1).numpy())
    weights_np /= np.sum(weights_np)
    indices = np.random.choice(
        np.arange(weights.size(0)),
        size=IS_resample_to,
        replace=True,
        p=weights_np,
    )
    indices = torch.from_numpy(indices)
    return indices


def evaluate_metric_batched(
    metric_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    data: torch.Tensor,
    context_temp: float | None = None,
    filter_invalid: bool = False,
) -> float:
    batch_size_eval = int(2**13)
    n_samples = data.shape[0]
    metric_sum = 0.0

    if context_temp is None:
        context = None
    else:
        context = torch.ones(batch_size_eval, 1, device="cuda") * context_temp

    num_total_invalid = 0
    num_total_valid = 0

    for i in range(0, n_samples, batch_size_eval):
        n_samples_batch = min(batch_size_eval, n_samples - i)
        batch = data[i : i + n_samples_batch]
        batch = batch.cuda()

        with torch.no_grad():
            if context is not None:
                assert batch.shape[0] == context[:n_samples_batch, ...].shape[0]

            metric_values = metric_fn(
                batch,
                context=(
                    context[:n_samples_batch, ...] if context is not None else None
                ),
            )

            if filter_invalid:
                invalid_mask = (
                    torch.isnan(metric_values)
                    | torch.isinf(metric_values)
                    | torch.isneginf(metric_values)
                )
                num_invalid = invalid_mask.sum()
                num_total_invalid += num_invalid

                metric_values = torch.nan_to_num(
                    metric_values, nan=0.0, posinf=0.0, neginf=0.0
                )
            else:
                num_invalid = 0

            num_valid = metric_values.shape[0] - num_invalid
            num_total_valid += num_valid

            metric_sum += metric_values.mean().cpu().item() * num_valid

    if num_total_invalid > 0 and filter_invalid:
        warnings.warn(
            f"{num_total_invalid}/{n_samples} were invalid (nan, -inf, +inf) and filtered out from metric computation"
        )
    metric_sum /= num_total_valid
    return metric_sum


def evaluate_forward_ESS_batched(
    generator: BoltzmannGenerator,
    temp: float,
    test_data_cart: torch.Tensor,
    clip_fractions: List[float | None] = [None, 1e-3, 1e-4],
) -> dict[float | None, float]:
    eval_batch_size = int(2**12)
    context = torch.ones(eval_batch_size, 1, device="cuda") * temp

    log_ws = torch.empty((test_data_cart.shape[0],))

    for i in range(0, test_data_cart.shape[0], eval_batch_size):
        n_samples_batch = min(eval_batch_size, test_data_cart.shape[0] - i)
        batch = test_data_cart[i : i + n_samples_batch]
        batch = batch.cuda()

        with torch.no_grad():
            log_q = -generator.energy(batch, context=context[:n_samples_batch, ...])
            log_p = -generator._target.energy(batch, temperature=temp)

            log_ws[i : i + n_samples_batch] = (log_p - log_q).cpu().squeeze()

    all_ESS = {}
    for clip_fraction in clip_fractions:

        current_log_ws = log_ws.clone()
        if clip_fraction is not None:
            k = int(clip_fraction * test_data_cart.shape[0])
            clip_value = torch.min(torch.topk(current_log_ws, k).values)
            current_log_ws[current_log_ws > clip_value] = clip_value

        forward_ESS = calculate_forward_ESS(current_log_ws).item()

        all_ESS[clip_fraction] = forward_ESS

    return all_ESS


if __name__ == "__main__":
    get_resampled_indices_categorical(
        torch.abs(torch.randn(int(1e7))), IS_resample_to=int(1e7)
    )
    print("Done")

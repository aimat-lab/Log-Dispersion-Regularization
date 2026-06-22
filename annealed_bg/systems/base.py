import hashlib
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Literal, Optional, Protocol, runtime_checkable

import bgflow as bg
import torch
from tqdm import tqdm

from annealed_bg.utils.rounded_dict import RoundedKeyDict


@runtime_checkable
class OnlineSamplingSystem(Protocol):
    def generate_online_dataset(
        self, temperature: float, n_samples: int
    ) -> Optional[torch.Tensor]:
        """
        Samples a dataset online for a given temperature.
        Return None if sampling at a specific temperature is not possible.
        """
        ...


class System(ABC):
    def __init__(
        self,
        energy_fn: Callable,
        event_shapes: torch.Size,
        energy_bridge=None,
        system_name: str = None,
    ):
        self._energy_fn = energy_fn
        self.event_shapes = event_shapes
        self._bridge = energy_bridge

        self.system_name = system_name
        self.gt_target_log_probs = None

    def _get_cache_path(self) -> Path:
        """Get the path for caching gt_target_log_probs."""
        return Path("./input_files") / self.system_name / "gt_target_log_probs_cache.pt"

    def _compute_dataset_hash(self, dataset: torch.Tensor) -> str:
        """Compute a fast hash of a dataset tensor for verification."""
        # Use a combination of shape, dtype, and sampled values for fast hashing
        shape_str = str(dataset.shape)
        dtype_str = str(dataset.dtype)
        # Sample first, last, and middle elements for a quick fingerprint
        n = dataset.shape[0]
        sample_indices = (
            [0, n // 4, n // 2, 3 * n // 4, n - 1] if n >= 5 else list(range(n))
        )
        samples = dataset[sample_indices].flatten().cpu().numpy().tobytes()

        hash_input = f"{shape_str}_{dtype_str}".encode() + samples
        return hashlib.sha256(hash_input).hexdigest()[:16]

    def _load_cache(self) -> dict | None:
        """Load cached gt_target_log_probs if available."""
        cache_path = self._get_cache_path()
        if cache_path.exists():
            try:
                return torch.load(cache_path)
            except Exception as e:
                print(f"Warning: Could not load cache from {cache_path}: {e}.")
        return None

    def _save_cache(self, cache_data: dict):
        """Save gt_target_log_probs cache to disk."""
        cache_path = self._get_cache_path()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache_data, cache_path)
        print(f"Saved gt_target_log_probs cache to {cache_path}.")

    def precompute_gt_target_log_probs(
        self,
        test_datasets_cart: dict,
    ):
        batch_size = int(2**13)

        self.gt_target_log_probs = RoundedKeyDict(digits=4)

        # Load existing cache if available
        cache = self._load_cache()
        if cache is None:
            cache = {}

        temperatures_to_compute = []

        for T in test_datasets_cart.keys():
            T_rounded = round(float(T), 4)
            dataset_hash = self._compute_dataset_hash(test_datasets_cart[T])
            cache_key = (T_rounded, dataset_hash)

            # Check if we have a valid cached entry for this temperature and hash
            if cache_key in cache:
                # Use cached value
                self.gt_target_log_probs[T] = cache[cache_key]
                print(f"Loaded cached gt_target_log_probs for T={T}")
            else:
                temperatures_to_compute.append((T, T_rounded, dataset_hash))

        if not temperatures_to_compute:
            print("All gt_target_log_probs loaded from cache.")
            return

        print(
            f"Computing gt_target_log_probs for temperatures: {[t[0] for t in temperatures_to_compute]}"
        )
        start = time.time()
        for T, T_rounded, dataset_hash in temperatures_to_compute:
            cache_key = (T_rounded, dataset_hash)

            self.gt_target_log_probs[T] = torch.empty(
                (test_datasets_cart[T].shape[0], 1)
            )

            for i in tqdm(range(0, test_datasets_cart[T].shape[0], batch_size)):
                n_samples_batch = min(batch_size, test_datasets_cart[T].shape[0] - i)
                batch = test_datasets_cart[T][i : i + n_samples_batch]
                batch = batch.cuda()

                with torch.no_grad():
                    log_probs = -1.0 * self.energy(
                        batch,
                        temperature=T,
                    )
                self.gt_target_log_probs[T][i : i + n_samples_batch] = log_probs.cpu()

            # Update cache with new computation
            cache[cache_key] = self.gt_target_log_probs[T]

            invalid_mask = (
                torch.isnan(self.gt_target_log_probs[T])
                | torch.isinf(self.gt_target_log_probs[T])
                | torch.isneginf(self.gt_target_log_probs[T])
            )
            if invalid_mask.any():
                num_invalid = invalid_mask.sum().item()
                print(
                    f"Warning: {num_invalid}/{self.gt_target_log_probs[T].shape[0]} invalid (nan, -inf, +inf) gt target log-probs computed at T={T}"
                )

        print(f"Computing gt_target_log_probs took {time.time() - start:.2f} seconds.")

        # Save updated cache to disk
        self._save_cache(cache)

    def energy(self, xs: torch.Tensor, temperature: float | None = None):
        return self._energy_fn(xs, temperature)

    @property
    def scale_and_shift_after_flow(self) -> tuple[float, float] | None:
        """Optional scale and shift to be applied after the flow.
        Only applied to the "TARGET" channel.

        Returns:
            tuple[float, float] | None: (scale, shift) or None if no scaling should be applied.
        """

        return None

    @property
    @abstractmethod
    def IC_shape_info(self) -> bg.ShapeDictionary:
        pass

    @property
    @abstractmethod
    def spline_range(self) -> tuple[float, float] | None:
        pass

    @abstractmethod
    def get_prior_type_and_kwargs(
        self, transform_type: Literal["spline", "rnvp"]
    ) -> tuple[dict, dict]:
        pass

    @property
    def scale_and_shift_after_flow(self) -> tuple[float, float] | None:
        return None

    @abstractmethod
    def plot_IC_marginals(
        flow_data: torch.Tensor | None,
        ground_truth_data: torch.Tensor,
        tag: str,
        current_i: int | None = None,
        flow_data_weights: torch.Tensor | None = None,
        data_range: list | None = None,
        plot_as_free_energy: bool = False,
        marginals_2D: list | None = None,
        marginals_2D_vmax: float = 6.5,
        dpi_marginals=50,
        dpi_2D_marginal=100,
        report_wandb: bool = False,
        output_dir: str | None = None,
        do_calculate_2D_marginal_kld: bool = False,
        is_big_eval: bool = False,
    ):
        pass

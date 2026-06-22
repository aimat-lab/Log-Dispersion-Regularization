from typing import Dict, List, Literal, Tuple

from pydantic import BaseModel, ConfigDict, Field


class GMMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_type: Literal["gmm"]

    dim: int

    initialization_path: (
        str | None
    )  # If None, use default 2D FAB GMM. Otherwise, load from this path.

    scale_and_shift_after_flow: Tuple[float, float] | None

    # Prior config:
    # Uniform only allowed with splines, in which case we use [0,1] for the uniform prior.
    # If normal is used with splines, we use a truncated normal truncated to [0,1].
    prior_type: Literal["uniform", "normal"]
    prior_normal_mean: float | None = None  # Only used if prior_type=="normal"
    prior_normal_std: float | None = None  # Only used if prior_type=="normal"

    plotting_bounds: Tuple[float, float]  # Used for evaluation plots.

    data_type: Literal["raw"] = "raw"


class MolecularConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_type: Literal["molecular"]

    tica_path_and_selection: (
        Tuple[str, str | None] | None
    )  # "None" for selection means we use the code from the timewarp codebase to determine TICA features ("new implementation").
    # Otherwise, the original implementation using the specified selection is used.
    tica_vmax: float | None

    cartesian: bool

    # Options only used for flow.coordinate_representation=="cart":
    rotation_augmentation: bool
    COM_augmentation: bool
    COM_augmentation_target_adjustment_use_flow_sigma: bool
    COM_augmentation_sqrt: bool  # If True, sigma = 1/sqrt(N_particles), else sigma = 1
    COM_augmentation_use_chi3: bool  # If True, use Chi3 distribution for COM energy adjustment (as done in SBG paper), else use simple 3D Gaussian.
    eval_COM_augmented_NLL: bool  # Additionally evaluate NLL with COM augmentation applied to test samples (not just COM-centered samples).

    # Config options only used if flow.coordinate_representation=="IC", otherwise we can't enforce these constraints:
    constrain_chirality: bool
    constrain_permutations: bool
    additional_torsions_constrained_left: (
        List[int] | None
    )  # Only used if constrain_permutations==True
    additional_torsions_constrained_right: (
        List[int] | None
    )  # Only used if constrain_permutations==True

    # If flow.coordinate_representation=="cart", this option only affects the IC trafo for evaluation:
    hydrogen_bond_length_constraints: bool

    data_type: Literal["openmm"] = "openmm"


class SystemConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    system_specifics: GMMConfig | MolecularConfig = Field(discriminator="system_type")

    # Dataset paths per temperature (str(float(T)):
    train_data: Dict[str, str] | None
    test_data: Dict[str, str]
    val_data: Dict[str, str]
    max_NO_val_samples: int | None

    marginals_2D: Dict[
        str, List[Tuple[int, int]]
    ]  # This option is not used for GMM targets. For each channel: List of 2D marginals used for evaluation (pairs of indices).
    marginals_2D_vmax: float | None

    # Main ESS evaluation options (also used for IS evaluation, reweighted plots, etc.):
    eval_IS_clipping_fraction: float | None
    ESS_discard_instead_of_clipping: (
        bool  # Used by SBG paper, option exist to be able to compare
    )
    ESS_report_additional: (
        List[tuple[float | None, bool]] | None
    )  # Allows to specify additional ESS values to be reported, using notation (clipping_fraction, discard_instead_of_clipping)

    # Default checkpoint to use if "checkpoint_path" is set to "default".
    # Specified per boundary temperature (str(float(T))):
    default_checkpoint_paths: Dict[str, str] | None

from typing import List, Literal, Tuple

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class CouplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    architecture_name: Literal["coupling"]

    layers: List[
        Tuple[str, str, bool, bool]
    ]  # Syntax per list element (layer): ["What to transform", "What to condition on", Also add the reverse?, temperature-aware?]

    # kwargs for the dense conditioner network:
    hidden: List[PositiveInt]
    use_silu_activation: bool  # Instead of relu
    add_skip_connection: bool

    torsion_shifts: bool  # Only used for molecular systems and if flow.coordinate_representation=="IC"


class TarflowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    architecture_name: Literal["tarflow"]

    num_blocks: PositiveInt
    layers_per_block: PositiveInt
    channels: PositiveInt
    patch_size: PositiveInt  # Typically 3 or 1; For coordinate_representation=="IC", only 3 is allowed


class FlowConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    architecture: CouplingConfig | TarflowConfig = Field(
        discriminator="architecture_name"
    )

    coordinate_representation: Literal[
        "IC", "cart"
    ]  # Only relevant for molecular systems
    transform_type: Literal["spline", "rnvp"]
    spline_num_bins: int  # Only used if transform_type=="spline"

    # Options needed for IC trafo (either for training and eval, if flow is in ICs, or only for eval):
    min_energy_structure_path: str | None

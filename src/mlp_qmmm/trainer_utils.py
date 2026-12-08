"""Compatibility facade; implementation lives in scoped modules."""
from mlp_qmmm.core.contracts import (
    STATIC_INPUTS,
    FLEX_INPUTS,
    MODELS,
    ENERGY_NAMES,
    EPS_ESP,
    target_key,
    prediction_key,
    region_key,
)
from mlp_qmmm.core.data import (
    infer_species,
    configure_species,
    _count,
    canonical_frame,
    to_tensor,
    FrameDataset,
    _pad_first,
    collate_static,
    collate_flex,
)
from mlp_qmmm.core.geometry import (
    move_batch,
    _scatter_sum,
    rotation_matrix,
    prepare_batch,
)
from mlp_qmmm.core.metrics import (
    make_loss,
    broadcast_mask,
    choose_mask,
    normalize_shapes,
    reduce_stats,
    unit_for,
)
from mlp_qmmm.core.artifacts import (
    _json_safe,
    atomic_bytes,
    write_json,
    write_yaml,
    save_torch,
    export_test_data,
)
from mlp_qmmm._training.config import (
    config_defaults,
    _merge,
    resolve_config,
    set_seed,
    split_indices,
    prepare_energy,
)
from mlp_qmmm._training.batching import (
    BudgetBatchSampler,
)
from mlp_qmmm._training.losses import (
    UncertaintyMTL,
    LossEngine,
    EpochMetrics,
)
from mlp_qmmm._training.optimization import (
    Scheduler,
    precision_settings,
    run_epoch,
)
from mlp_qmmm._training.reporting import (
    duration,
    Progress,
    CSVLog,
    export_script,
)
from mlp_qmmm._training.engine import (
    checkpoint,
    monitor_value,
    train,
    cli,
)

"""Compatibility facade; implementation lives in scoped modules."""
from mlp_qmmm.core.archive import (
    read_json,
    read_npz,
    unpack_saved,
)
from mlp_qmmm._evaluation.config import (
    DEFAULTS,
    merge,
    resolve_config,
)
from mlp_qmmm._evaluation.artifacts import (
    load_run,
)
from mlp_qmmm._evaluation.data import (
    raw_energy,
    get_frames,
    build_dataset,
)
from mlp_qmmm._evaluation.inference import (
    forward,
    physical,
    collect,
    clone_batch,
    diagnostics,
)
from mlp_qmmm._evaluation.reporting import (
    metrics,
    representations,
    csv_write,
    plots,
    learning_curves,
    safe_name,
)
from mlp_qmmm._evaluation.engine import (
    run,
    main,
)

if __name__ == "__main__":
    main()

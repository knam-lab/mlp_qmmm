from pathlib import Path
from glob import glob
from importlib import import_module
from importlib.metadata import entry_points
from concurrent.futures import ThreadPoolExecutor
from itertools import islice


def sources(items, workers):
    registry = {"numpyfolder": ".numpyfolder", "charmmmndo97": ".charmmmndo97"}
    for ep in entry_points(group="mlp_qmmm.adapters"):
        if ep.name in registry:
            raise ValueError("Duplicate adapter")
        registry[ep.name] = ep
    for src in items:
        name = src.get("adapter", "numpyfolder")
        name = {
            "numpy_folder": "numpyfolder",
            "numpy": "numpyfolder",
            "charmmmndo97mts": "charmmmndo97",
        }.get(name, name)
        entry = registry[name]
        reader = (
            import_module(entry, __package__).read
            if isinstance(entry, str)
            else entry.load()
        )
        path = Path(src["path"]).expanduser()
        paths = sorted(
            glob(
                str(
                    path / "*.npz" if path.is_dir() and name == "numpyfolder" else path
                ),
                recursive=True,
            )
        )
        if not paths:
            raise ValueError("No files for " + str(path))
        if name == "charmmmndo97":
            src = dict(
                src,
                energy_unit="eV",
                gradient_unit="eV/angstrom",
                coordinate_unit="angstrom",
                input_gradient_type="gradient",
            )
        if workers == 1 or name != "numpyfolder":
            for fp in paths:
                for i, frame in enumerate(reader(fp, src)):
                    yield src, fp, i, frame
        else:
            it = iter(paths)
            with ThreadPoolExecutor(workers) as pool:
                while chunk := list(islice(it, workers * 2)):
                    for fp, rec in zip(
                        chunk, pool.map(lambda f: next(reader(f, src)), chunk)
                    ):
                        yield src, fp, 0, rec
